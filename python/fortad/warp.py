"""fortad operations on NVIDIA Warp arrays, recorded on ``wp.Tape``.

    import fortad, fortad.warp
    resid = fortad.warp.function(fortad.load("libresid.so").op("resid"))
    with wp.Tape() as tape:
        r = resid(u, p)                   # u, p: wp.array, float64, CPU
        wp.launch(loss_kernel, ...)
    tape.backward(loss)                   # u.grad, p.grad from the VJP

Inputs are float64 arrays on the CPU device; a scalar input is an array of
shape (1,) or (), matching the Fortran scalar. Outputs are new Warp arrays
that require gradients when any input does, except a fixed output such as
an error estimate. Inside an active tape, or with
``tape=``, the call is recorded as one step whose backward adds the VJP to
the inputs' ``grad``.
"""
import numpy as np
import warp as wp

from ._op import DERIVATIVE_UNAVAILABLE, DerivativeUnavailable, contiguous


def _numpy(array, op, name):
    if not isinstance(array, wp.array):
        raise TypeError(f"{op.name}: {name} must be a wp.array")
    if not array.device.is_cpu:
        raise ValueError(f"{op.name}: {name} is on {array.device}; "
                         "fortad operations run on the CPU")
    if array.dtype != wp.float64:
        raise TypeError(f"{op.name}: {name} must be wp.float64")
    return array.numpy()


def _active_tape():
    # Warp keeps the tape of the enclosing `with wp.Tape()` here.
    return getattr(wp._src.context.runtime, "tape", None)


def function(op, on_error="raise"):
    """``f(*inputs, tape=None, **ints)`` computing ``op`` on Warp arrays. A
    failure raises before the call is recorded; ``on_error="nan"`` gives NaN."""

    def call(*inputs, tape=None, **ints):
        views = [_numpy(x, op, a.name) for x, a in zip(inputs, op.inputs)]
        # A Fortran scalar may come as a (1,) array.
        shaped = [v.reshape(()) if (not a.dims and v.size == 1) else v
                  for v, a in zip(views, op.inputs)]
        resolved = op.bind(shaped, ints)
        for x, a in zip(inputs, op.inputs):
            if a.name in op.fixed and x.requires_grad:
                raise DerivativeUnavailable(f"{op.name}: {a.name} is a fixed input and "
                                            "has no derivative", DERIVATIVE_UNAVAILABLE)
        requires = any(x.requires_grad for x in inputs)
        outputs = [wp.zeros(s if s else (1,), dtype=wp.float64, device="cpu",
                            requires_grad=requires and d)
                   for s, d in zip(op.output_shapes(resolved), op.differentiable_outputs())]
        out_views = [o.numpy().reshape(s) for o, s in
                     zip(outputs, op.output_shapes(resolved))]
        op.value(shaped, resolved, out=out_views, on_error=on_error)
        tape = tape or _active_tape()
        if requires and tape is not None:
            def backward():
                cotangents = [contiguous(o.grad.numpy().reshape(s)) if o.requires_grad
                              else np.zeros(s)
                              for o, s in zip(outputs, op.output_shapes(resolved))]
                adjoints = op.vjp(shaped, cotangents, resolved, on_error=on_error)
                for x, adjoint in zip(inputs, adjoints):
                    if adjoint is not None and x.requires_grad:
                        grad = x.grad.numpy()
                        grad += adjoint.reshape(grad.shape)
            # The tape records only arrays that carry a gradient; Warp's tape
            # refuses an empty one.
            tape.record_func(backward, [x for x in [*inputs, *outputs]
                                        if x.requires_grad and x.size > 0])
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    call.__name__ = op.name
    call.__doc__ = f"{op!r} for Warp."
    return call
