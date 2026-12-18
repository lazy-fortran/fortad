"""CUDA operations from ``fortad op --target cuda`` on GPU arrays.

resid: r(i) = p u(i)^2 - sin u(i)
pair:  x(i) = exp(-s a(i)) b(i) + t, y(i) = sqrt(a(i)^2 + b(i)^2) / t
fortnum_five: fortnum's det2, det3, dawson_outer_value, erf and erfc per element

Oracles: the Fortran operation of the same source on the CPU, fortsym's
symbolic derivative of the element expression (when fortsym is importable),
and PyTorch's finite-difference gradcheck.
"""
import numpy as np
import pytest

import fortad

N = 5000


def resid_data(n=N):
    u = 0.5 + 1e-3*np.arange(1, n + 1)
    return u, np.float64(1.3), np.cos(0.7*np.arange(n)) + 0.25


def pair_data(n=N):
    k = np.arange(n)
    a, b = 0.2 + 1e-3*k, 1.0 - 5e-4*k
    return a, b, np.float64(0.7), np.float64(1.9), 0.5 + np.cos(0.05*k), np.sin(0.03*k) - 0.3


def close(got, want, scale, tol=1e-14):
    """Error relative to ``scale``, the sum of the magnitudes of the terms."""
    err = np.max(np.abs(np.asarray(got) - want)/np.maximum(scale, 1e-300))
    assert err < tol, err


def resid_scales(u, p, w):
    """Term magnitudes of r, u_b and the sum p_b."""
    return (np.abs(p*u**2) + np.abs(np.sin(u)),
            np.abs(w)*(np.abs(2*p*u) + np.abs(np.cos(u))),
            np.sum(np.abs(w*u**2)))


@pytest.fixture(scope="module")
def warp_cuda():
    wp = pytest.importorskip("warp")
    import fortad.warp  # noqa: F401
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("Warp sees no CUDA device")
    return wp


@pytest.fixture(scope="module")
def torch_cuda():
    torch = pytest.importorskip("torch")
    import fortad.torch  # noqa: F401
    if not torch.cuda.is_available():
        pytest.skip("PyTorch sees no CUDA device")
    return torch


def test_description(cuda_library):
    resid = cuda_library.op("resid")
    assert resid.device == "cuda" and resid.version == "1" and resid.ints == ["n"]
    assert resid.description.startswith("fortad.op.v2\nop resid\nversion 1\ndevice cuda\n")
    assert [a.name for a in cuda_library.op("pair").outputs] == ["x", "y"]
    u, p, _ = resid_data(10)
    with pytest.raises(TypeError, match="fortad.warp or fortad.torch"):
        resid(u, p)


def test_warp(cuda_library, library, warp_cuda):
    wp = warp_cuda
    device = "cuda:0"
    resid = fortad.warp.function(cuda_library.op("resid"))
    u, p, w = resid_data()
    # A stream of its own: the operation must run on the current Warp stream.
    with wp.ScopedStream(wp.Stream(device)):
        uw = wp.array(u, dtype=wp.float64, device=device, requires_grad=True)
        pw = wp.array([p], dtype=wp.float64, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            r = resid(uw, pw)
        assert r.device == wp.get_device(device)
        tape.backward(grads={r: wp.array(w, dtype=wp.float64, device=device)})
        r_got, ub_got, pb_got = r.numpy(), uw.grad.numpy(), pw.grad.numpy()[0]
    cpu = library.op("resid")
    ub, pb = cpu.vjp((u, p), (w,))
    rs, ubs, pbs = resid_scales(u, p, w)
    close(r_got, cpu(u, p), rs)
    close(ub_got, ub, ubs)
    close(pb_got, pb, pbs, tol=1e-13)


def test_warp_two_outputs(cuda_library, library, warp_cuda):
    wp = warp_cuda
    device = "cuda:0"
    pair = fortad.warp.function(cuda_library.op("pair"))
    a, b, s, t, wx, wy = pair_data()
    arrays = [wp.array(np.atleast_1d(v), dtype=wp.float64, device=device, requires_grad=True)
              for v in (a, b, s, t)]
    tape = wp.Tape()
    with tape:
        x, y = pair(*arrays)
    tape.backward(grads={x: wp.array(wx, dtype=wp.float64, device=device),
                         y: wp.array(wy, dtype=wp.float64, device=device)})
    cpu = library.op("pair")
    x_cpu, y_cpu = cpu(a, b, s, t)
    want = cpu.vjp((a, b, s, t), (wx, wy))
    np.testing.assert_allclose(x.numpy(), x_cpu, rtol=1e-14)
    np.testing.assert_allclose(y.numpy(), y_cpu, rtol=1e-14)
    for got, ref in zip(arrays, want):
        np.testing.assert_allclose(got.grad.numpy().reshape(np.shape(ref)), ref, rtol=1e-12,
                                   atol=1e-13*np.max(np.abs(ref)))


def test_torch(cuda_library, library, torch_cuda):
    torch = torch_cuda
    resid = fortad.torch.function(cuda_library.op("resid"))
    u, p, w = resid_data()
    ut = torch.tensor(u, device="cuda", requires_grad=True)
    pt = torch.tensor(p, device="cuda", requires_grad=True)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        r = resid(ut, pt)
        (torch.tensor(w, device="cuda")*r).sum().backward()
    torch.cuda.synchronize()
    assert r.device.type == "cuda" and ut.grad.device.type == "cuda"
    cpu = library.op("resid")
    ub, pb = cpu.vjp((u, p), (w,))
    rs, ubs, pbs = resid_scales(u, p, w)
    close(r.detach().cpu().numpy(), cpu(u, p), rs)
    close(ut.grad.cpu().numpy(), ub, ubs)
    close(pt.grad.item(), pb, pbs, tol=1e-13)


def test_torch_gradcheck(cuda_library, torch_cuda):
    torch = torch_cuda
    pair = fortad.torch.function(cuda_library.op("pair"))
    a, b, s, t, _, _ = pair_data(20)
    inputs = [torch.tensor(v, device="cuda", requires_grad=True) for v in (a, b, s, t)]
    assert torch.autograd.gradcheck(pair, inputs, eps=1e-6, atol=1e-8, rtol=1e-6)


def test_fortsym_oracle(cuda_library, warp_cuda):
    """VJP on the GPU against fortsym's exact partial derivatives."""
    wp = warp_cuda
    fortsym = pytest.importorskip("fortsym")
    sp = pytest.importorskip("fortsym.sympy")
    a_, b_, s_, t_ = sp.symbols("a b s t")
    x_ = sp.exp(-s_*a_)*b_ + t_
    y_ = sp.sqrt(a_**2 + b_**2)/t_
    names = {}
    for out, expr in (("x", x_), ("y", y_)):
        for v in (a_, b_, s_, t_):
            names[f"d{out}d{v}"] = sp.diff(expr, v)
    source = fortsym.emit_kernel("partials", [a_, b_, s_, t_], names, target="python")
    scope = {}
    exec(source, scope)
    a, b, s, t, wx, wy = pair_data()
    d = dict(zip(names, scope["partials"](a, b, s, t)))
    want = [wx*d[f"dxd{v}"] + wy*d[f"dyd{v}"] for v in "abst"]
    want = want[:2] + [np.sum(want[2]), np.sum(want[3])]

    device = "cuda:0"
    pair = fortad.warp.function(cuda_library.op("pair"))
    arrays = [wp.array(np.atleast_1d(v), dtype=wp.float64, device=device, requires_grad=True)
              for v in (a, b, s, t)]
    tape = wp.Tape()
    with tape:
        x, y = pair(*arrays)
    tape.backward(grads={x: wp.array(wx, dtype=wp.float64, device=device),
                         y: wp.array(wy, dtype=wp.float64, device=device)})
    for got, ref in zip(arrays, want):
        np.testing.assert_allclose(got.grad.numpy().reshape(np.shape(ref)), ref, rtol=1e-12,
                                   atol=1e-13*np.max(np.abs(ref)))


def test_fortnum_kernels(cuda_library, library, warp_cuda):
    """fortnum's five fortad kernels on the GPU: values and VJP against the
    CPU operation and against fortsym's exact partial derivatives."""
    wp = warp_cuda
    n = 4000
    rng = np.random.default_rng(3)
    names = ["a", "b", "c", "d", "f", "g", "h", "j", "k", "x"]
    inputs = [rng.uniform(-1.5, 1.5, n) for _ in names]
    weights = [rng.standard_normal(n) for _ in range(5)]
    device = "cuda:0"
    five = fortad.warp.function(cuda_library.op("fortnum_five"))
    arrays = [wp.array(v, dtype=wp.float64, device=device, requires_grad=True) for v in inputs]
    tape = wp.Tape()
    with tape:
        outs = five(*arrays)
    tape.backward(grads={o: wp.array(w, dtype=wp.float64, device=device)
                         for o, w in zip(outs, weights)})
    cpu = library.op("fortnum_five")
    want_values = cpu(*inputs)
    want_grads = cpu.vjp(inputs, weights)
    for got, want in zip(outs, want_values):
        np.testing.assert_allclose(got.numpy(), want, rtol=1e-14, atol=1e-15)
    for got, want in zip(arrays, want_grads):
        np.testing.assert_allclose(got.grad.numpy(), want, rtol=1e-13, atol=1e-14)

    fortsym = pytest.importorskip("fortsym")
    sp = pytest.importorskip("fortsym.sympy")
    s = dict(zip(names, sp.symbols(" ".join(names))))
    exprs = [s["a"]*s["d"] - s["c"]*s["b"],
             s["a"]*(s["f"]*s["k"] - s["j"]*s["g"]) - s["d"]*(s["b"]*s["k"] - s["j"]*s["c"])
             + s["h"]*(s["b"]*s["g"] - s["f"]*s["c"]),
             sp.sin(s["f"]) + s["f"]**2, sp.erf(s["x"]), sp.erfc(s["x"])]
    partials = {f"d{o}d{v}": sp.diff(e, s[v]) for o, e in enumerate(exprs) for v in names}
    scope = {}
    exec(fortsym.emit_kernel("partials", [s[v] for v in names], partials, target="python"),
         scope)
    d = dict(zip(partials, scope["partials"](*inputs)))
    for got, v in zip(arrays, names):
        want = sum(w*np.broadcast_to(d[f"d{o}d{v}"], (n,)) for o, w in enumerate(weights))
        np.testing.assert_allclose(got.grad.numpy(), want, rtol=1e-12, atol=1e-13)


def test_refusals(cuda_library, torch_cuda):
    torch = torch_cuda
    resid = fortad.torch.function(cuda_library.op("resid"))
    u, p, _ = resid_data(10)
    with pytest.raises(ValueError, match="runs on the CUDA"):
        resid(torch.tensor(u), torch.tensor(p))
    strided = torch.tensor(np.repeat(u, 2), device="cuda")[::2]
    with pytest.raises(ValueError, match="contiguous"):
        resid(strided, torch.tensor(p, device="cuda"))


@pytest.fixture(scope="module")
def jax_cuda():
    jax = pytest.importorskip("jax")
    import fortad.jax  # noqa: F401
    jax.config.update("jax_enable_x64", True)
    try:
        jax.devices("cuda")
    except RuntimeError:
        pytest.skip("JAX sees no CUDA device")
    return jax


def test_jax(cuda_library, library, jax_cuda):
    """Value and gradient through the XLA FFI handlers, under jit and vmap."""
    jax = jax_cuda
    jnp = jax.numpy
    resid = fortad.jax.function(cuda_library.op("resid"))
    u, p, w = resid_data()
    cpu = library.op("resid")
    ub, pb = cpu.vjp((u, p), (w,))
    rs, ubs, pbs = resid_scales(u, p, w)

    gpu = jax.devices("cuda")[0]
    ud, pd, wd = (jax.device_put(jnp.asarray(v), gpu) for v in (u, p, w))
    loss = jax.jit(lambda u, p: jnp.sum(wd*resid(u, p)))
    r = jax.jit(resid)(ud, pd)
    assert r.devices() == {gpu}
    close(np.asarray(r), cpu(u, p), rs)
    gu, gp = jax.jit(jax.grad(loss, argnums=(0, 1)))(ud, pd)
    close(np.asarray(gu), ub, ubs)
    close(float(gp), pb, pbs, tol=1e-13)

    # vmap over a batch of p, one call per element.
    ps = jnp.array([0.5, 1.3, 2.0])
    batch = jax.vmap(lambda p: resid(ud, p))(jax.device_put(ps, gpu))
    for row, q in zip(np.asarray(batch), np.asarray(ps)):
        close(row, cpu(u, np.float64(q)), resid_scales(u, q, w)[0])

    pair = fortad.jax.function(cuda_library.op("pair"))
    a, b, s, t, wx, wy = pair_data()
    def pair_loss(*v):
        x, y = pair(*v)
        return jnp.sum(wx*x + wy*y)
    grads = jax.jit(jax.grad(pair_loss, argnums=(0, 1, 2, 3)))(*(jnp.asarray(v) for v in (a, b, s, t)))
    want = library.op("pair").vjp((a, b, s, t), (wx, wy))
    for got, ref in zip(grads, want):
        np.testing.assert_allclose(np.asarray(got).reshape(np.shape(ref)), ref, rtol=1e-12,
                                   atol=1e-13*np.max(np.abs(ref)))


def test_jax_errors(cuda_library, jax_cuda):
    """A failing call raises with the operation's message, or gives NaN."""
    jax = jax_cuda
    jnp = jax.numpy
    op = cuda_library.op("resid")
    u = jnp.ones(4)
    # The handler sees the extent from `ints`; a negative one is invalid input.
    bad = fortad.jax._targets(op)["value"]
    call = jax.ffi.ffi_call(bad, jax.ShapeDtypeStruct((4,), jnp.float64))
    with pytest.raises(Exception, match="n is negative"):
        call(u, jnp.float64(1.0), ints=np.array([-1], np.int64),
             nan_on_error=np.int64(0)).block_until_ready()
    out = call(u, jnp.float64(1.0), ints=np.array([-1], np.int64), nan_on_error=np.int64(1))
    assert np.all(np.isnan(np.asarray(out)))


def test_repeatable(cuda_library, torch_cuda):
    """The adjoint of a scalar input is the same bit pattern on every call."""
    torch = torch_cuda
    resid = fortad.torch.function(cuda_library.op("resid"))
    u, p, w = resid_data(300000)
    wt = torch.tensor(w, device="cuda")
    grads = []
    for _ in range(3):
        pt = torch.tensor(p, device="cuda", requires_grad=True)
        (wt*resid(torch.tensor(u, device="cuda"), pt)).sum().backward()
        grads.append(pt.grad.item())
    assert grads[0] == grads[1] == grads[2]
