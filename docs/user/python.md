---
title: Call from Python
---

`fortad op` turns a Fortran subroutine into an operation that JAX, PyTorch
and NVIDIA Warp can call and differentiate. The gradient a framework sees is
fortad's reverse derivative, so no framework records or differentiates the
Fortran code itself.

## Build the operation

```fortran
subroutine resid(n, u, p, r)
    implicit none
    integer, intent(in) :: n
    real(8), intent(in) :: u(n), p
    real(8), intent(out) :: r(n)
    integer :: i
    do i = 1, n
        r(i) = p*u(i)**2 - sin(u(i))
    end do
end subroutine resid
```

```console
$ fortad op resid.f90 --op-version 1 --output resid_op.f90
$ gfortran -shared -fPIC -O2 resid_op.f90 -o libresid.so
```

`resid_op.f90` is standard Fortran. It holds the subroutine, its tangent, one
adjoint per output and four C entry points. The library links nothing from
fortad.

The subroutine's arguments may be integer scalars with `intent(in)`, and
`real(8)` scalars and explicit-shape arrays with `intent(in)` or
`intent(out)`. Other arguments are refused by name.

## Use it

```python
import fortad
resid = fortad.load("libresid.so").op("resid")
```

| Framework | Wrap | Gradient through |
| --- | --- | --- |
| NumPy | `resid(u, p)`, `resid.jvp(...)`, `resid.vjp(...)` | explicit calls |
| JAX | `fortad.jax.function(resid)` | `jax.grad`, also under `jit` and `vmap` |
| PyTorch | `fortad.torch.function(resid)` | `backward()`, `gradcheck` |
| Warp | `fortad.warp.function(resid)` | `wp.Tape`: the call is one recorded step |

```python
# JAX (jax_enable_x64 must be on)
f = fortad.jax.function(resid)
gu, gp = jax.grad(lambda u, p: jnp.sum(w*f(u, p)), argnums=(0, 1))(u, p)

# PyTorch
f = fortad.torch.function(resid)
(w*f(u, p)).sum().backward()

# Warp
f = fortad.warp.function(resid)
with wp.Tape() as tape:
    r = f(u, p)
    wp.launch(loss_kernel, dim=n, inputs=[r, w, loss])
tape.backward(loss=loss)
```

The three wrappers give the same values and gradients. Each is a few dozen
lines over the same entry points.

## Conventions

- **Arrays** are float64 and C-contiguous. A Fortran array `a(n, m)` is a
  Python array of shape `(m, n)`: the same memory with the axes read in
  reverse order, so nothing is copied. Other dtypes, non-contiguous arrays and
  GPU arrays are refused, not converted.
- **Integer arguments** that are an extent of an input come from its shape.
  Others are keywords: `f(x, k=3)`.
- **Inputs are never modified.** Every call overwrites its outputs and keeps no
  state between calls.
- **Several outputs:** the reverse derivative sums the contributions of all
  outputs, one adjoint sweep per output.
- **Errors:** a nonzero status raises `fortad.OperationError` with the
  operation's message.
- **Not supported:** forward mode in JAX (`jax.jvp`, `jacfwd`) through the
  custom VJP; GPU arrays; `intent(inout)` arguments.

## Check an operation

```python
from fortad.testing import check_operation
check_operation(resid, [u, p])
```

It checks the forward derivative against central finite differences, the
adjoint identity \( \langle w, J v \rangle = \langle J^\top w, v \rangle \),
that value and forward derivative agree, and that no argument is modified.

## Entry points

For a hand-written operation in Fortran or C, the C interface is:

```c
int resid_value(const int64_t ints[], void *const inputs[],
                void *const outputs[], char *message, size_t capacity);
int resid_jvp(const int64_t ints[], void *const inputs[],
              void *const input_tangents[], void *const outputs[],
              void *const output_tangents[], char *message, size_t capacity);
int resid_vjp(const int64_t ints[], void *const inputs[],
              void *const output_cotangents[], void *const input_cotangents[],
              char *message, size_t capacity);
int resid_describe(char *buffer, size_t capacity, size_t *required);
```

Arguments follow declaration order within each class. `resid_describe`
returns the description the Python package reads:

```text
fortad.op.v1
op resid
version 1
int n
in u real64 n
in p real64
out r real64 n
end
```
