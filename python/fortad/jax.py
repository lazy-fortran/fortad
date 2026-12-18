"""fortad operations as JAX functions with a custom VJP.

    import fortad, fortad.jax
    resid = fortad.jax.function(fortad.load("libresid.so").op("resid"))
    g = jax.grad(lambda u, p: resid(u, p).sum(), argnums=(0, 1))(u, p)

The operation runs on the host through ``jax.pure_callback``, also under
``jit``; ``vmap`` calls it once per batch element. Gradients come from the
operation's VJP. Forward mode (``jax.jvp``, ``jacfwd``) is not available
through a custom VJP. Arrays are float64, so ``jax_enable_x64`` must be on.
A gradient with respect to a fixed input is a JAX error. A fixed output,
such as an error estimate, comes back under ``jax.lax.stop_gradient``.

An operation from ``fortad op --target cuda`` runs on the GPU through its
XLA FFI handlers, without copies and on XLA's stream, also under ``jit``;
``vmap`` calls it once per batch element. Its library must be compiled with
``-DFORTAD_XLA_FFI -I<jax.ffi.include_dir()>``, and the arrays live on a
CUDA device.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np

from ._op import contiguous


def function(op, on_error="raise"):
    """``f(*inputs, **ints)`` computing ``op``, differentiable by ``jax.grad``.
    A failure raises inside the callback, which JAX reports as a runtime
    error carrying the message; ``on_error="nan"`` gives NaN instead."""
    if op.device == "cuda":
        return _cuda_function(op, on_error)

    @functools.lru_cache(maxsize=None)
    def bound(ints_items, shapes):
        ints = dict(ints_items)
        out_shapes = op.output_shapes(ints)
        single = len(out_shapes) == 1
        out_spec = tuple(jax.ShapeDtypeStruct(s, jnp.float64) for s in out_shapes)
        in_spec = tuple(jax.ShapeDtypeStruct(s, jnp.float64) for s in shapes)

        def host(values, declared):
            return [contiguous(np.reshape(np.asarray(v), s))
                    for v, s in zip(values, declared)]

        def host_value(*inputs):
            return tuple(op.value(host(inputs, shapes), ints, on_error=on_error))

        flags = op.differentiable()
        diff_spec = tuple(s for s, d in zip(in_spec, flags) if d)

        def merge(fixed, diff):
            fixed, diff = iter(fixed), iter(diff)
            return [next(diff) if d else next(fixed) for d in flags]

        def host_vjp(*args):
            inputs = host(args[:len(shapes)], shapes)
            cotangents = host(args[len(shapes):], out_shapes)
            adjoints = op.vjp(inputs, cotangents, ints, on_error=on_error)
            return tuple(a for a in adjoints if a is not None)

        # Fixed inputs are closed over, so JAX itself refuses a gradient
        # with respect to them instead of receiving a zero.
        def make(*fixed):
            @jax.custom_vjp
            def f(*diff):
                outputs = jax.pure_callback(host_value, out_spec, *merge(fixed, diff),
                                            vmap_method="sequential")
                return outputs[0] if single else outputs

            def forward(*diff):
                return f(*diff), diff

            def backward(diff, cotangent):
                cotangents = (cotangent,) if single else tuple(cotangent)
                return tuple(jax.pure_callback(host_vjp, diff_spec, *merge(fixed, diff),
                                               *cotangents, vmap_method="sequential"))

            f.defvjp(forward, backward)
            return f

        return make

    def call(*inputs, **ints):
        if not jax.config.jax_enable_x64:
            raise RuntimeError(f"{op.name}: fortad.jax needs float64; set "
                               "jax.config.update('jax_enable_x64', True)")
        inputs = [jnp.asarray(x, dtype=jnp.float64) for x in inputs]
        shapes = tuple(tuple(jnp.shape(x)) for x in inputs)
        resolved = op.bind([np.empty(s) for s in shapes], ints)
        flags = op.differentiable()
        make = bound(tuple(sorted(resolved.items())), shapes)
        f = make(*(x for x, d in zip(inputs, flags) if not d))
        outputs = f(*(x for x, d in zip(inputs, flags) if d))
        out_flags = op.differentiable_outputs()
        if all(out_flags):
            return outputs
        if len(out_flags) == 1:
            return jax.lax.stop_gradient(outputs)
        return tuple(o if d else jax.lax.stop_gradient(o)
                     for o, d in zip(outputs, out_flags))

    call.__name__ = op.name
    call.__doc__ = f"{op!r} for JAX."
    return call


_REGISTERED = {}


def _targets(op):
    """Names of the XLA FFI targets of a CUDA operation, registered once."""
    key = (id(op._dll), op.name)
    if key not in _REGISTERED:
        names = {}
        for kind in ("value", "jvp", "vjp"):
            try:
                handler = getattr(op._dll, f"{op.name}_{kind}_ffi")
            except AttributeError:
                raise NotImplementedError(
                    f"{op.name}: the library has no XLA FFI handlers; compile it with "
                    "-DFORTAD_XLA_FFI -I<jax.ffi.include_dir()>") from None
            names[kind] = f"fortad_{op.name}_{kind}_{id(op._dll):x}"
            jax.ffi.register_ffi_target(names[kind], jax.ffi.pycapsule(handler),
                                        platform="CUDA")
        _REGISTERED[key] = names
    return _REGISTERED[key]


def _cuda_function(op, on_error):
    targets = _targets(op)
    nan = np.int64(on_error == "nan")

    @functools.lru_cache(maxsize=None)
    def bound(ints_items, shapes):
        ints = dict(ints_items)
        attr = np.array([ints[n] for n in op.ints], dtype=np.int64)
        out_spec = [jax.ShapeDtypeStruct(s, jnp.float64) for s in op.output_shapes(ints)]
        in_spec = [jax.ShapeDtypeStruct(s, jnp.float64) for s in shapes]
        value = jax.ffi.ffi_call(targets["value"], out_spec, vmap_method="sequential")
        vjp = jax.ffi.ffi_call(targets["vjp"], in_spec, vmap_method="sequential")

        @jax.custom_vjp
        def f(*inputs):
            return tuple(value(*inputs, ints=attr, nan_on_error=nan))

        def f_fwd(*inputs):
            return f(*inputs), inputs

        def f_bwd(inputs, cotangents):
            return tuple(vjp(*inputs, *cotangents, ints=attr, nan_on_error=nan))

        f.defvjp(f_fwd, f_bwd)
        return f

    def call(*inputs, **ints):
        if len(inputs) != len(op.inputs):
            raise TypeError(f"{op.name} takes {len(op.inputs)} inputs, got {len(inputs)}")
        inputs = [jnp.asarray(x) for x in inputs]
        for x, a in zip(inputs, op.inputs):
            if x.dtype != jnp.float64:
                raise TypeError(f"{op.name}: {a.name} must be float64, got {x.dtype}")
        shapes = tuple(tuple(x.shape) for x in inputs)
        resolved = op.bind_shapes(shapes, ints)
        outputs = bound(tuple(sorted(resolved.items())), shapes)(*inputs)
        return outputs[0] if len(outputs) == 1 else outputs

    call.__name__ = op.name
    call.__doc__ = f"{op!r} for JAX on the GPU."
    return call
