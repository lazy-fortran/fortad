"""fortad operations from NumPy, JAX, PyTorch and Warp against closed forms.

resid: r(i) = p u(i)^2 - sin u(i)
field: b(i,j) = s a(i,j)^2, e = s^2, with a declared a(n, m)
"""
import numpy as np
import pytest

from fortad import DerivativeUnavailable, OperationError
from fortad.testing import check_operation

RTOL = 1e-13


def data(n=50, m=3):
    u = 0.5 + 1e-2*np.arange(1, n + 1)
    p = np.float64(1.3)
    # Python shape (m, n) is Fortran a(n, m).
    a = np.sin(0.1*np.arange(1, n + 1)[None, :] + np.arange(1, m + 1)[:, None])
    s = np.float64(0.8)
    return u, p, a, s


def resid_vjp(u, p, w):
    return w*(2*p*u - np.cos(u)), np.sum(w*u**2)


def test_description_and_numpy(library):
    resid, field = library.op("resid"), library.op("field")
    assert resid.version == "1" and resid.ints == ["n"]
    assert [a.name for a in field.outputs] == ["b", "e"]
    u, p, a, s = data()
    np.testing.assert_allclose(resid(u, p), p*u**2 - np.sin(u), rtol=RTOL)
    b, e = field(a, s)
    np.testing.assert_allclose(b, s*a**2, rtol=RTOL)
    assert e.shape == () and np.isclose(e, s*s, rtol=RTOL)
    w = np.cos(u)
    ub, pb = resid.vjp((u, p), (w,))
    want_u, want_p = resid_vjp(u, p, w)
    np.testing.assert_allclose(ub, want_u, rtol=RTOL)
    np.testing.assert_allclose(pb, want_p, rtol=1e-12)
    wb, we = np.cos(a), np.float64(-1.5)
    ab, sb = field.vjp((a, s), (wb, we))
    np.testing.assert_allclose(ab, 2*s*a*wb, rtol=RTOL)
    np.testing.assert_allclose(sb, np.sum(wb*a**2) + 2*s*we, rtol=1e-12)


def test_gradient_kit(library):
    u, p, a, s = data()
    for op, inputs in ((library.op("resid"), [u, p]), (library.op("field"), [a, s])):
        errors = check_operation(op, inputs)
        assert errors["adjoint"] < 1e-12 and errors["finite_difference"] < 1e-6


def test_gradient_kit_empty_output(library):
    # field with m = 0: the output b(n, 0) is empty.
    _, _, a, s = data(m=0)
    errors = check_operation(library.op("field"), [a, s])
    assert errors["adjoint"] < 1e-12 and errors["finite_difference"] < 1e-6


def test_refusals(library):
    resid = library.op("resid")
    u, p, _, _ = data()
    with pytest.raises(TypeError, match="float64"):
        resid(u.astype(np.float32), p)
    with pytest.raises(ValueError, match="C-contiguous"):
        resid(np.repeat(u, 2)[::2], p)
    with pytest.raises(ValueError, match="n is"):
        resid(u, p, n=len(u) + 1)
    with pytest.raises(TypeError, match="no integer argument"):
        resid(u, p, m=3)


def test_jax(library):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    jnp = jax.numpy
    import fortad.jax
    resid = fortad.jax.function(library.op("resid"))
    field = fortad.jax.function(library.op("field"))
    u, p, a, s = data()
    w = np.cos(u)
    loss = lambda u, p: jnp.sum(jnp.asarray(w)*resid(u, p))
    gu, gp = jax.jit(jax.grad(loss, argnums=(0, 1)))(u, p)
    want_u, want_p = resid_vjp(u, p, w)
    np.testing.assert_allclose(gu, want_u, rtol=RTOL)
    np.testing.assert_allclose(gp, want_p, rtol=1e-12)
    # vmap over a batch of p: one call per element.
    ps = jnp.array([0.5, 1.0, 1.5])
    gps = jax.vmap(jax.grad(loss, argnums=1), in_axes=(None, 0))(u, ps)
    np.testing.assert_allclose(gps, [np.sum(w*u**2)]*3, rtol=1e-12)
    wb = np.cos(a)

    def field_loss(a, s):
        b, e = field(a, s)
        return jnp.sum(jnp.asarray(wb)*b) - 1.5*e

    ga, gs = jax.grad(field_loss, argnums=(0, 1))(a, s)
    np.testing.assert_allclose(ga, 2*s*a*wb, rtol=RTOL)
    np.testing.assert_allclose(gs, np.sum(wb*a**2) - 3*s, rtol=1e-12)


def test_torch(library):
    torch = pytest.importorskip("torch")
    import fortad.torch
    resid = fortad.torch.function(library.op("resid"))
    field = fortad.torch.function(library.op("field"))
    u0, p0, a0, s0 = data()
    u = torch.tensor(u0, requires_grad=True)
    p = torch.tensor(p0, requires_grad=True)
    w = np.cos(u0)
    (torch.tensor(w)*resid(u, p)).sum().backward()
    want_u, want_p = resid_vjp(u0, p0, w)
    np.testing.assert_allclose(u.grad.numpy(), want_u, rtol=RTOL)
    np.testing.assert_allclose(p.grad.numpy(), want_p, rtol=1e-12)
    assert torch.autograd.gradcheck(
        field, (torch.tensor(a0[:, :5], requires_grad=True),
                torch.tensor(s0, requires_grad=True)))
    with pytest.raises(TypeError, match="float64"):
        resid(u.float(), p)


def test_warp(library):
    wp = pytest.importorskip("warp")
    wp.config.quiet = True
    import fortad.warp
    resid = fortad.warp.function(library.op("resid"))
    u0, p0, _, _ = data()
    w0 = np.cos(u0)

    @wp.kernel
    def weighted(r: wp.array(dtype=wp.float64), w: wp.array(dtype=wp.float64),
                 loss: wp.array(dtype=wp.float64)):
        i = wp.tid()
        wp.atomic_add(loss, 0, w[i]*r[i])

    u = wp.array(u0, dtype=wp.float64, device="cpu", requires_grad=True)
    p = wp.array([p0], dtype=wp.float64, device="cpu", requires_grad=True)
    w = wp.array(w0, dtype=wp.float64, device="cpu")
    loss = wp.zeros(1, dtype=wp.float64, device="cpu", requires_grad=True)
    with wp.Tape() as tape:
        r = resid(u, p)
        wp.launch(weighted, dim=len(u0), inputs=[r, w, loss], device="cpu")
    tape.backward(loss=loss)
    want_u, want_p = resid_vjp(u0, p0, w0)
    np.testing.assert_allclose(r.numpy(), p0*u0**2 - np.sin(u0), rtol=RTOL)
    np.testing.assert_allclose(u.grad.numpy(), want_u, rtol=RTOL)
    np.testing.assert_allclose(p.grad.numpy()[0], want_p, rtol=1e-12)
    with pytest.raises(TypeError, match="float64"):
        resid(wp.array(u0.astype(np.float32), device="cpu"), p)


def test_warp_empty_output(library):
    # field with m = 0: b(n, 0) is empty and the gradient of s comes from e.
    wp = pytest.importorskip("warp")
    wp.config.quiet = True
    import fortad.warp
    field = fortad.warp.function(library.op("field"))
    _, _, a0, s0 = data(m=0)
    a = wp.array(a0, dtype=wp.float64, device="cpu", requires_grad=True)
    s = wp.array([s0], dtype=wp.float64, device="cpu", requires_grad=True)
    with wp.Tape() as tape:
        b, e = field(a, s)
    tape.backward(grads={e: wp.array([1.0], dtype=wp.float64, device="cpu")})
    np.testing.assert_allclose(s.grad.numpy(), [2*s0], rtol=RTOL)


def test_status_error_reaches_python(library):
    # A wrong description makes the call fail before it reaches Fortran.
    with pytest.raises(AttributeError):
        library.op("missing")
    assert issubclass(OperationError, RuntimeError)


def poisson_reference(k, f):
    """Dense solve of -(k u')' = f and the gradient of w.u by the adjoint."""
    n = len(f)
    A = np.diag(k[:-1] + k[1:]) - np.diag(k[1:-1], 1) - np.diag(k[1:-1], -1)
    u = np.linalg.solve(A, f)
    return A, u


def poisson_gradient(k, f, w):
    A, u = poisson_reference(k, f)
    lam = np.linalg.solve(A.T, w)
    n = len(f)
    gk = np.zeros(n + 1)
    for j in range(n + 1):
        # k(j) enters diag(j - 1), diag(j) and the off-diagonals (j - 1, j).
        E = np.zeros((n, n))
        if j >= 1:
            E[j - 1, j - 1] += 1
        if j <= n - 1:
            E[j, j] += 1
        if 1 <= j <= n - 1:
            E[j - 1, j] -= 1
            E[j, j - 1] -= 1
        gk[j] = -lam @ E @ u
    return u, gk, lam


def poisson_data(n=40):
    k = 1.0 + 0.5*np.sin(np.linspace(0, 3, n + 1))
    f = np.cos(np.linspace(0, 2, n))
    w = np.linspace(-1, 1, n)
    return k, f, w


def test_solve_operation_numpy(library):
    poisson = library.op("poisson")
    k, f, w = poisson_data()
    u_ref, gk, gf = poisson_gradient(k, f, w)
    np.testing.assert_allclose(poisson(k, f), u_ref, rtol=1e-11)
    bk, bf = poisson.vjp((k, f), (w,))
    np.testing.assert_allclose(bk, gk, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(bf, gf, rtol=1e-10, atol=1e-12)
    errors = check_operation(poisson, [k, f])
    assert errors["adjoint"] < 1e-12 and errors["finite_difference"] < 1e-6


def test_solve_operation_frameworks(library):
    k0, f0, w0 = poisson_data()
    _, gk, gf = poisson_gradient(k0, f0, w0)
    op = library.op("poisson")
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import fortad.jax
    f_jax = fortad.jax.function(op)
    jk, jf = jax.jit(jax.grad(lambda k, f: jax.numpy.dot(w0, f_jax(k, f)),
                              argnums=(0, 1)))(k0, f0)
    np.testing.assert_allclose(jk, gk, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(jf, gf, rtol=1e-10, atol=1e-12)
    torch = pytest.importorskip("torch")
    import fortad.torch
    k = torch.tensor(k0, requires_grad=True)
    f = torch.tensor(f0, requires_grad=True)
    (torch.tensor(w0)*fortad.torch.function(op)(k, f)).sum().backward()
    np.testing.assert_allclose(k.grad.numpy(), gk, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(f.grad.numpy(), gf, rtol=1e-10, atol=1e-12)
    wp = pytest.importorskip("warp")
    import fortad.warp
    kw = wp.array(k0, dtype=wp.float64, device="cpu", requires_grad=True)
    fw = wp.array(f0, dtype=wp.float64, device="cpu", requires_grad=True)
    with wp.Tape() as tape:
        u = fortad.warp.function(op)(kw, fw)
    tape.backward(grads={u: wp.array(w0, dtype=wp.float64, device="cpu")})
    np.testing.assert_allclose(kw.grad.numpy(), gk, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(fw.grad.numpy(), gf, rtol=1e-10, atol=1e-12)


def test_status_raises_by_code_and_nan_on_request(library):
    import fortad
    checked = library.op("checked")
    assert checked.status == "info"
    good = np.array([0.25, 4.0, 9.0])
    bad = np.array([-1.0, 4.0, 9.0])
    np.testing.assert_allclose(checked(good), np.sqrt(good), rtol=RTOL)
    with pytest.raises(fortad.InvalidInput, match="checked: status 1") as error:
        checked(bad)
    assert error.value.code == fortad.INVALID_INPUT and isinstance(error.value, ValueError)
    with pytest.raises(fortad.InvalidInput):
        checked.vjp((bad,), (np.ones(3),))
    assert np.all(np.isnan(checked(bad, on_error="nan")))
    assert np.all(np.isnan(checked.vjp((bad,), (np.ones(3),), on_error="nan")[0]))


def test_status_in_frameworks(library):
    import fortad
    checked = library.op("checked")
    bad = np.array([-1.0, 4.0, 9.0])
    torch = pytest.importorskip("torch")
    import fortad.torch
    x = torch.tensor(bad, requires_grad=True)
    with pytest.raises(fortad.InvalidInput):
        fortad.torch.function(checked)(x)
    y = fortad.torch.function(checked, on_error="nan")(x)
    assert torch.isnan(y).all()
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import fortad.jax
    # JAX reports a callback exception as its own runtime error with the message.
    with pytest.raises(Exception, match="checked: status 1"):
        jax.block_until_ready(fortad.jax.function(checked)(bad))
    assert np.all(np.isnan(fortad.jax.function(checked, on_error="nan")(bad)))
    wp = pytest.importorskip("warp")
    import fortad.warp
    xw = wp.array(bad, dtype=wp.float64, device="cpu", requires_grad=True)
    with wp.Tape() as tape:
        with pytest.raises(fortad.InvalidInput):
            fortad.warp.function(checked)(xw)
    assert len(tape.launches) == 0


def test_fixed_input(library):
    scaled = library.op("scaled")
    assert scaled.fixed == {"c"} and scaled.differentiable() == [False, True]
    c, x = 1.0 + np.arange(5.0), np.linspace(0.5, 1.5, 5)
    errors = check_operation(scaled, [c, x])
    assert errors["adjoint"] < 1e-12 and errors["finite_difference"] < 1e-6
    _, (dy,) = scaled.jvp((c, x), (None, np.ones(5)))
    np.testing.assert_allclose(dy, 2*c*x, rtol=RTOL)
    with pytest.raises(DerivativeUnavailable, match="fixed"):
        scaled.jvp((c, x), (np.ones(5), np.ones(5)))
    cb, xb = scaled.vjp((c, x), (np.ones(5),))
    assert cb is None
    np.testing.assert_allclose(xb, 2*c*x, rtol=RTOL)


def test_fixed_input_frameworks(library):
    c0, x0 = 1.0 + np.arange(5.0), np.linspace(0.5, 1.5, 5)
    want = 2*c0*x0
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import fortad.jax
    f = fortad.jax.function(library.op("scaled"))
    grad = jax.jit(jax.grad(lambda c, x: f(c, x).sum(), argnums=1))(c0, x0)
    np.testing.assert_allclose(grad, want, rtol=RTOL)
    with pytest.raises(Exception):
        jax.grad(lambda c, x: f(c, x).sum(), argnums=0)(c0, x0)
    torch = pytest.importorskip("torch")
    import fortad.torch
    g = fortad.torch.function(library.op("scaled"))
    x = torch.tensor(x0, requires_grad=True)
    g(torch.tensor(c0), x).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), want, rtol=RTOL)
    with pytest.raises(DerivativeUnavailable):
        g(torch.tensor(c0, requires_grad=True), x)
    wp = pytest.importorskip("warp")
    wp.config.quiet = True
    import fortad.warp
    h = fortad.warp.function(library.op("scaled"))
    c = wp.array(c0, dtype=wp.float64, device="cpu")
    x = wp.array(x0, dtype=wp.float64, device="cpu", requires_grad=True)
    with wp.Tape() as tape:
        y = h(c, x)
    tape.backward(grads={y: wp.array(np.ones(5), dtype=wp.float64, device="cpu")})
    np.testing.assert_allclose(x.grad.numpy(), want, rtol=RTOL)
    with pytest.raises(DerivativeUnavailable):
        h(wp.array(c0, dtype=wp.float64, device="cpu", requires_grad=True), x)


def test_fixed_output(library):
    estimated = library.op("estimated")
    assert estimated.fixed_outputs == {"e"}
    assert estimated.differentiable_outputs() == [True, False]
    x = np.linspace(0.5, 1.5, 5)
    errors = check_operation(estimated, [x])
    assert errors["adjoint"] < 1e-12 and errors["finite_difference"] < 1e-6
    (y, e), (dy, de) = estimated.jvp((x,), (np.ones(5),))
    np.testing.assert_allclose(dy, 2*x, rtol=RTOL)
    assert de == 0
    (xb,) = estimated.vjp((x,), (np.ones(5), np.zeros(())))
    np.testing.assert_allclose(xb, 2*x, rtol=RTOL)
    with pytest.raises(DerivativeUnavailable, match="fixed output"):
        estimated.vjp((x,), (np.ones(5), np.ones(())))


def test_fixed_output_frameworks(library):
    x0 = np.linspace(0.5, 1.5, 5)
    want = 2*x0
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import fortad.jax
    f = fortad.jax.function(library.op("estimated"))

    def loss(x):
        y, e = f(x)
        return y.sum() + e

    np.testing.assert_allclose(jax.jit(jax.grad(loss))(x0), want, rtol=RTOL)
    torch = pytest.importorskip("torch")
    import fortad.torch
    g = fortad.torch.function(library.op("estimated"))
    x = torch.tensor(x0, requires_grad=True)
    y, e = g(x)
    assert y.requires_grad and not e.requires_grad
    (y.sum() + e).backward()
    np.testing.assert_allclose(x.grad.numpy(), want, rtol=RTOL)
    wp = pytest.importorskip("warp")
    wp.config.quiet = True
    import fortad.warp
    h = fortad.warp.function(library.op("estimated"))
    x = wp.array(x0, dtype=wp.float64, device="cpu", requires_grad=True)
    with wp.Tape() as tape:
        y, e = h(x)
    assert y.requires_grad and not e.requires_grad
    tape.backward(grads={y: wp.array(np.ones(5), dtype=wp.float64, device="cpu")})
    np.testing.assert_allclose(x.grad.numpy(), want, rtol=RTOL)
