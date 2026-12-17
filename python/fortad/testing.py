"""Gradient checks every fortad operation should pass.

    from fortad.testing import check_operation
    check_operation(op, [u, p])

It checks, with random directions, that the JVP matches central finite
differences of the value, that the adjoint identity
<w, J v> = <J^T w, v> holds, and that no call modifies its arguments.
Fixed inputs keep their value: their tangent is zero. Fixed outputs get a
zero cotangent and are left out of the finite-difference check.
"""
import numpy as np


def check_operation(op, inputs, ints=None, *, step=1e-6, fd_rtol=1e-6,
                    adjoint_rtol=1e-12, seed=0):
    """Raise AssertionError with the failing check; return the measured errors."""
    rng = np.random.default_rng(seed)
    inputs = [np.array(x, dtype=np.float64) for x in inputs]
    saved = [x.copy() for x in inputs]
    tangents = [rng.standard_normal(x.shape) if d else np.zeros(x.shape)
                for x, d in zip(inputs, op.differentiable())]
    outputs, output_tangents = op.jvp(inputs, tangents, ints)
    cotangents = [rng.standard_normal(o.shape) if d else np.zeros(o.shape)
                  for o, d in zip(outputs, op.differentiable_outputs())]
    cotangents_saved = [c.copy() for c in cotangents]
    adjoints = op.vjp(inputs, cotangents, ints)

    for x, s, a in zip(inputs, saved, op.inputs):
        assert np.array_equal(x, s), f"{op.name}: input {a.name} was modified"
    for c, s, a in zip(cotangents, cotangents_saved, op.outputs):
        assert np.array_equal(c, s), f"{op.name}: cotangent of {a.name} was modified"

    values = op.value(inputs, ints)
    for o, v, a in zip(outputs, values, op.outputs):
        assert np.array_equal(o, v), f"{op.name}: jvp and value differ in {a.name}"

    lhs = sum(float(np.vdot(c, t)) for c, t in zip(cotangents, output_tangents))
    rhs = sum(float(np.vdot(a, t)) for a, t in zip(adjoints, tangents) if a is not None)
    adjoint_error = abs(lhs - rhs)/max(1.0, abs(lhs))
    assert adjoint_error <= adjoint_rtol, \
        f"{op.name}: adjoint identity off by {adjoint_error:.3e} ({lhs} vs {rhs})"

    scale = max(1.0, max(float(np.max(np.abs(x))) if x.size else 0.0 for x in inputs))
    h = step*scale
    plus = op.value([x + h*t for x, t in zip(inputs, tangents)], ints)
    minus = op.value([x - h*t for x, t in zip(inputs, tangents)], ints)
    fd_error = 0.0
    for p, m, t, a in zip(plus, minus, output_tangents, op.outputs):
        if a.name in op.fixed_outputs or t.size == 0:
            continue
        fd = (p - m)/(2*h)
        error = float(np.max(np.abs(fd - t))/max(1.0, float(np.max(np.abs(t)))))
        fd_error = max(fd_error, error)
        assert error <= fd_rtol, \
            f"{op.name}: JVP of {a.name} differs from finite differences by {error:.3e}"
    return {"adjoint": adjoint_error, "finite_difference": fd_error}
