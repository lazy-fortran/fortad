"""fortad operations on NVIDIA Warp arrays, recorded on ``wp.Tape``.

    import fortad, fortad.warp
    resid = fortad.warp.function(fortad.load("libresid.so").op("resid"))
    with wp.Tape() as tape:
        r = resid(u, p)                   # u, p: wp.array, float64
        wp.launch(loss_kernel, ...)
    tape.backward(loss)                   # u.grad, p.grad from the VJP

Inputs are contiguous float64 arrays on the operation's device: the CPU for
a Fortran operation, one CUDA device for an operation from ``fortad op
--target cuda``. Arrays on another device are refused, not copied. A CUDA
operation reads and writes the arrays in place and queues its work on the
device's current Warp stream, so it is ordered with the Warp kernels around
it. A scalar input is an array of shape (1,) or (), matching the Fortran
scalar. Outputs are new Warp arrays on the same device that require
gradients when any input does, except a fixed output such as an error
estimate. Inside an active tape, or with ``tape=``, the call is recorded as
one step whose backward adds the VJP to the inputs' ``grad``.
"""
import numpy as np
import warp as wp

from ._op import DERIVATIVE_UNAVAILABLE, DerivativeUnavailable, contiguous, error_for


@wp.kernel
def _accumulate(total: wp.array(dtype=wp.float64), part: wp.array(dtype=wp.float64)):
    i = wp.tid()
    total[i] = total[i] + part[i]


def _check(array, op, name):
    if not isinstance(array, wp.array):
        raise TypeError(f"{op.name}: {name} must be a wp.array")
    if array.dtype != wp.float64:
        raise TypeError(f"{op.name}: {name} must be wp.float64")
    if not array.is_contiguous:
        raise ValueError(f"{op.name}: {name} must be contiguous; make a contiguous copy")
    wanted = "cpu" if op.device == "cpu" else "cuda"
    if (array.device.is_cpu and wanted != "cpu") or (array.device.is_cuda and wanted != "cuda"):
        raise ValueError(f"{op.name}: {name} is on {array.device}; the operation runs on "
                         f"the {wanted.upper() if wanted == 'cuda' else 'CPU'}")


def _active_tape():
    # Warp keeps the tape of the enclosing `with wp.Tape()` here.
    return getattr(wp._src.context.runtime, "tape", None)


def _shape(array, arg):
    # A Fortran scalar may come as a (1,) array.
    return () if (not arg.dims and array.size == 1) else tuple(array.shape)


def function(op, on_error="raise"):
    """``f(*inputs, tape=None, **ints)`` computing ``op`` on Warp arrays. A
    failure raises before the call is recorded; ``on_error="nan"`` gives NaN."""
    device_op = op.device == "cuda"

    def launch(kind, resolved, device, *groups, results=()):
        stream = wp.get_stream(device).cuda_stream
        status, message = op.launch(kind, resolved, *[[a.ptr for a in g] for g in groups],
                                    stream=stream)
        if status != 0:
            if on_error == "nan":
                for array in results:
                    array.fill_(float("nan"))
                return
            raise error_for(status, message or f"{op.name}: status {status}")

    def call(*inputs, tape=None, **ints):
        if len(inputs) != len(op.inputs):
            raise TypeError(f"{op.name} takes {len(op.inputs)} inputs, got {len(inputs)}")
        for x, a in zip(inputs, op.inputs):
            _check(x, op, a.name)
        device = inputs[0].device
        if any(x.device != device for x in inputs):
            raise ValueError(f"{op.name}: inputs are on different devices")
        resolved = op.bind_shapes([_shape(x, a) for x, a in zip(inputs, op.inputs)], ints)
        for x, a in zip(inputs, op.inputs):
            if a.name in op.fixed and x.requires_grad:
                raise DerivativeUnavailable(f"{op.name}: {a.name} is a fixed input and "
                                            "has no derivative", DERIVATIVE_UNAVAILABLE)
        requires = any(x.requires_grad for x in inputs)
        shapes = op.output_shapes(resolved)
        outputs = [wp.zeros(s if s else (1,), dtype=wp.float64, device=device,
                            requires_grad=requires and d)
                   for s, d in zip(shapes, op.differentiable_outputs())]
        if device_op:
            launch("value", resolved, device, inputs, outputs, results=outputs)
        else:
            views = [x.numpy().reshape(_shape(x, a)) for x, a in zip(inputs, op.inputs)]
            out_views = [o.numpy().reshape(s) for o, s in zip(outputs, shapes)]
            op.value(views, resolved, out=out_views, on_error=on_error)
        tape = tape or _active_tape()
        if requires and tape is not None:
            def backward():
                if device_op:
                    cotangents = [o.grad if o.requires_grad else
                                  wp.zeros(o.shape, dtype=wp.float64, device=device)
                                  for o in outputs]
                    adjoints = [wp.empty(x.shape, dtype=wp.float64, device=device)
                                for x in inputs]
                    launch("vjp", resolved, device, inputs, cotangents, adjoints,
                           results=adjoints)
                    for x, adjoint, a in zip(inputs, adjoints, op.inputs):
                        if x.requires_grad and a.name not in op.fixed and x.size > 0:
                            wp.launch(_accumulate, dim=x.size, inputs=[x.grad.flatten(),
                                      adjoint.flatten()], device=device)
                    return
                views = [x.numpy().reshape(_shape(x, a)) for x, a in zip(inputs, op.inputs)]
                cotangents = [contiguous(o.grad.numpy().reshape(s)) if o.requires_grad
                              else np.zeros(s) for o, s in zip(outputs, shapes)]
                adjoints = op.vjp(views, cotangents, resolved, on_error=on_error)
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
