"""fortad operations as PyTorch functions with autograd.

    import fortad, fortad.torch
    resid = fortad.torch.function(fortad.load("libresid.so").op("resid"))
    resid(u, p).sum().backward()

Inputs are float64 tensors on the operation's device: the CPU for a Fortran
operation, one CUDA device for an operation from ``fortad op --target
cuda``. Other dtypes, devices or non-contiguous tensors are refused rather
than converted, because a conversion would copy behind the caller's back. A
CUDA operation reads and writes the tensors in place and queues its work on
the current PyTorch stream of their device. Gradients come from the
operation's VJP. A fixed output, such as an error estimate, is marked
non-differentiable.
"""
import torch

from ._op import DERIVATIVE_UNAVAILABLE, DerivativeUnavailable, error_for


def _check(tensor, op, name):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{op.name}: {name} must be a tensor")
    if tensor.dtype != torch.float64:
        raise TypeError(f"{op.name}: {name} must be float64, got {tensor.dtype}")
    if tensor.device.type != op.device:
        where = "CPU" if op.device == "cpu" else "CUDA"
        raise ValueError(f"{op.name}: {name} is on {tensor.device}; the operation runs "
                         f"on the {where}")


def _numpy(tensor, op, name):
    _check(tensor, op, name)
    return tensor.detach().numpy()


def _device(tensor, op, name):
    _check(tensor, op, name)
    if not tensor.is_contiguous():
        raise ValueError(f"{op.name}: {name} must be contiguous; make a contiguous copy")
    return tensor.detach()


def _launch(op, kind, ints, device, *groups, on_error="raise", results=()):
    stream = torch.cuda.current_stream(device).cuda_stream
    status, message = op.launch(kind, ints, *[[t.data_ptr() for t in g] for g in groups],
                                stream=stream)
    if status != 0:
        if on_error == "nan":
            for t in results:
                t.fill_(float("nan"))
            return
        raise error_for(status, message or f"{op.name}: status {status}")


def _refuse_fixed(op, inputs):
    for x, a in zip(inputs, op.inputs):
        if a.name in op.fixed and x.requires_grad:
            raise DerivativeUnavailable(f"{op.name}: {a.name} is a fixed input and has "
                                        "no derivative", DERIVATIVE_UNAVAILABLE)


class _Apply(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, ints, on_error, *inputs):
        ctx.op, ctx.ints, ctx.on_error = op, ints, on_error
        ctx.save_for_backward(*inputs)
        if op.device == "cuda":
            device = inputs[0].device
            result = tuple(torch.empty(s, dtype=torch.float64, device=device)
                           for s in op.output_shapes(ints))
            _launch(op, "value", ints, device, [_device(x, op, a.name)
                    for x, a in zip(inputs, op.inputs)], result, on_error=on_error,
                    results=result)
        else:
            arrays = [_numpy(x, op, a.name) for x, a in zip(inputs, op.inputs)]
            outputs = op.value(arrays, ints, on_error=on_error)
            result = tuple(torch.from_numpy(o) for o in outputs)
        ctx.mark_non_differentiable(*(r for r, d in zip(result, op.differentiable_outputs())
                                      if not d))
        return result[0] if len(result) == 1 else result

    @staticmethod
    def backward(ctx, *cotangents):
        op, ints = ctx.op, ctx.ints
        if op.device == "cuda":
            inputs = [_device(x, op, a.name) for x, a in zip(ctx.saved_tensors, op.inputs)]
            device = inputs[0].device
            arrays = [_device(c.contiguous(), op, a.name + " cotangent")
                      for c, a in zip(cotangents, op.outputs)]
            adjoints = [torch.empty_like(x) for x in inputs]
            _launch(op, "vjp", ints, device, inputs, arrays, adjoints,
                    on_error=ctx.on_error, results=adjoints)
            adjoints = [None if a.name in op.fixed else x
                        for x, a in zip(adjoints, op.inputs)]
        else:
            inputs = [_numpy(x, op, a.name) for x, a in zip(ctx.saved_tensors, op.inputs)]
            arrays = [_numpy(c.contiguous(), op, a.name + " cotangent")
                      for c, a in zip(cotangents, op.outputs)]
            adjoints = [None if a is None else torch.from_numpy(a)
                        for a in op.vjp(inputs, arrays, ints, on_error=ctx.on_error)]
        return (None, None, None, *adjoints)


def function(op, on_error="raise"):
    """``f(*inputs, **ints)`` computing ``op``, differentiable by autograd.
    A failure raises the operation's error; ``on_error="nan"`` gives NaN."""

    def call(*inputs, **ints):
        if len(inputs) != len(op.inputs):
            raise TypeError(f"{op.name} takes {len(op.inputs)} inputs, got {len(inputs)}")
        for x, a in zip(inputs, op.inputs):
            _check(x, op, a.name)
        if op.device == "cuda" and any(x.device != inputs[0].device for x in inputs):
            raise ValueError(f"{op.name}: inputs are on different devices")
        resolved = op.bind_shapes([tuple(x.shape) for x in inputs], ints)
        _refuse_fixed(op, inputs)
        return _Apply.apply(op, resolved, on_error, *inputs)

    call.__name__ = op.name
    call.__doc__ = f"{op!r} for PyTorch."
    return call
