"""fortad operations as PyTorch functions with autograd.

    import fortad, fortad.torch
    resid = fortad.torch.function(fortad.load("libresid.so").op("resid"))
    resid(u, p).sum().backward()

Inputs are float64 CPU tensors. Other dtypes or devices are refused rather
than converted, because a conversion would copy behind the caller's back.
Gradients come from the operation's VJP. A fixed output, such as an error
estimate, is marked non-differentiable.
"""
import torch

from ._op import DERIVATIVE_UNAVAILABLE, DerivativeUnavailable


def _numpy(tensor, op, name):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{op.name}: {name} must be a tensor")
    if tensor.device.type != "cpu":
        raise ValueError(f"{op.name}: {name} is on {tensor.device}; "
                         "fortad operations run on the CPU")
    if tensor.dtype != torch.float64:
        raise TypeError(f"{op.name}: {name} must be float64, got {tensor.dtype}")
    return tensor.detach().numpy()


def _refuse_fixed(op, inputs):
    for x, a in zip(inputs, op.inputs):
        if a.name in op.fixed and x.requires_grad:
            raise DerivativeUnavailable(f"{op.name}: {a.name} is a fixed input and has "
                                        "no derivative", DERIVATIVE_UNAVAILABLE)


class _Apply(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, ints, on_error, *inputs):
        arrays = [_numpy(x, op, a.name) for x, a in zip(inputs, op.inputs)]
        outputs = op.value(arrays, ints, on_error=on_error)
        ctx.op, ctx.ints, ctx.on_error = op, ints, on_error
        ctx.save_for_backward(*inputs)
        result = tuple(torch.from_numpy(o) for o in outputs)
        ctx.mark_non_differentiable(*(r for r, d in zip(result, op.differentiable_outputs())
                                      if not d))
        return result[0] if len(result) == 1 else result

    @staticmethod
    def backward(ctx, *cotangents):
        op, ints = ctx.op, ctx.ints
        inputs = [_numpy(x, op, a.name) for x, a in zip(ctx.saved_tensors, op.inputs)]
        arrays = [_numpy(c.contiguous(), op, a.name + " cotangent")
                  for c, a in zip(cotangents, op.outputs)]
        adjoints = op.vjp(inputs, arrays, ints, on_error=ctx.on_error)
        return (None, None, None,
                *(None if a is None else torch.from_numpy(a) for a in adjoints))


def function(op, on_error="raise"):
    """``f(*inputs, **ints)`` computing ``op``, differentiable by autograd.
    A failure raises the operation's error; ``on_error="nan"`` gives NaN."""

    def call(*inputs, **ints):
        if len(inputs) != len(op.inputs):
            raise TypeError(f"{op.name} takes {len(op.inputs)} inputs, got {len(inputs)}")
        resolved = op.bind([_numpy(x, op, a.name) for x, a in zip(inputs, op.inputs)],
                           ints)
        _refuse_fixed(op, inputs)
        return _Apply.apply(op, resolved, on_error, *inputs)

    call.__name__ = op.name
    call.__doc__ = f"{op!r} for PyTorch."
    return call
