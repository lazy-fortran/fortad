"""fortad operations as JAX functions with a custom VJP.

    import fortad, fortad.jax
    resid = fortad.jax.function(fortad.load("libresid.so").op("resid"))
    g = jax.grad(lambda u, p: resid(u, p).sum(), argnums=(0, 1))(u, p)

The operation runs on the host through ``jax.pure_callback``, also under
``jit``; ``vmap`` calls it once per batch element. Gradients come from the
operation's VJP. Forward mode (``jax.jvp``, ``jacfwd``) is not available
through a custom VJP. Arrays are float64, so ``jax_enable_x64`` must be on.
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

        def host_vjp(*args):
            inputs = host(args[:len(shapes)], shapes)
            cotangents = host(args[len(shapes):], out_shapes)
            return tuple(op.vjp(inputs, cotangents, ints, on_error=on_error))

        @jax.custom_vjp
        def f(*inputs):
            outputs = jax.pure_callback(host_value, out_spec, *inputs,
                                        vmap_method="sequential")
            return outputs[0] if single else outputs

        def forward(*inputs):
            return f(*inputs), inputs

        def backward(inputs, cotangent):
            cotangents = (cotangent,) if single else tuple(cotangent)
            return tuple(jax.pure_callback(host_vjp, in_spec, *inputs, *cotangents,
                                           vmap_method="sequential"))

        f.defvjp(forward, backward)
        return f

    def call(*inputs, **ints):
        if not jax.config.jax_enable_x64:
            raise RuntimeError(f"{op.name}: fortad.jax needs float64; set "
                               "jax.config.update('jax_enable_x64', True)")
        inputs = [jnp.asarray(x, dtype=jnp.float64) for x in inputs]
        shapes = tuple(tuple(jnp.shape(x)) for x in inputs)
        resolved = op.bind([np.empty(s) for s in shapes], ints)
        return bound(tuple(sorted(resolved.items())), shapes)(*inputs)

    call.__name__ = op.name
    call.__doc__ = f"{op!r} for JAX."
    return call
