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
Operations from ``fortad op --target cuda`` are refused: they need an XLA
FFI handler.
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
    if op.device != "cpu":
        # The entry points already take device pointers and a stream, which
        # is what an XLA FFI handler passes; that handler does not exist yet.
        raise NotImplementedError(f"{op.name} runs on {op.device}; JAX needs an XLA FFI "
                                  "handler for it, which fortad does not provide yet")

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
