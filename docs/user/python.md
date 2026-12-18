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

A call to a solver or library routine that fortad should not differentiate
gets a rule, as in the other products, with one intent per argument. Its tangent and adjoint come from the
equations, for example one more solve forward and one transposed solve in
reverse, not from the solver's iterations:

```console
$ fortad op poisson.f90 --output poisson_op.f90 --call-rule \
    'tridiag_solve:in,in,in,in,in,out:call tridiag_solve_tangent($1, $2, $3, $4, $6, $2d, $3d, $4d, $5d, $6d)|call tridiag_solve_adjoint($1, $2, $3, $4, $6, $6b, $2b, $3b, $4b, $5b)'
$ gfortran -shared -fPIC -O2 tridiag.f90 poisson_op.f90 -o libpoisson.so
```

The rule applies also when the routine is defined in the same file.

Python loads the library into a process that already holds the system's GCC
runtime. Code reachable from the operation must therefore not pass an
internal procedure as an argument: GCC 14 and later compile that into a heap
trampoline, which needs `libgcc_s` version `GCC_14.0.0`, and loading then
fails with "version `GCC_14.0.0' not found" on systems with an older runtime.
Pass a module procedure and its data explicitly. `nm -D` on the library shows
no `__gcc_nested_func_ptr_created` when none is left.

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
  arrays on another device than the operation's are refused, not converted.
- **Integer arguments** that are an extent of an input come from its shape.
  Others are keywords: `f(x, k=3)`.
- **Inputs are never modified.** Every call overwrites its outputs and keeps no
  state between calls.
- **Several outputs:** the reverse derivative sums the contributions of all
  outputs, one adjoint sweep per output.
- **Errors:** an optional last argument `integer, intent(out)` is the
  operation's status, Go style: 0 on success, otherwise a fortad code, set
  only on failure. A nonzero status raises the matching exception, a subclass
  of `fortad.OperationError`. With `on_error="nan"` the call returns NaN
  instead, for optimisers that try bad steps.
- **Fixed inputs** have no derivative, for example a boundary from which
  the operation builds a mesh. Their tangent is zero, `vjp` returns None for
  them, `check_operation` keeps them constant, and a gradient with respect to
  one is an error in all three frameworks.
- **Not supported:** forward mode in JAX (`jax.jvp`, `jacfwd`) through the
  custom VJP; `intent(inout)` arguments.

## Arrays on the GPU

A pointwise subroutine also becomes a CUDA operation, whose arrays stay on
the GPU:

```console
$ fortad op resid.f90 --target cuda --op-version 1 --output resid_op.cu
$ nvcc -O2 -shared -Xcompiler -fPIC resid_op.cu -o libresid_cuda.so
```

Pointwise means one loop `do i = 1, n` over assignments, where every array
argument has extent `n` and is used only as `u(i)`, and every real scalar
input is the same for all elements. Local scalars are allowed if each
iteration sets them before reading them. Anything else is refused with its
line and reason: a neighbour `u(i+1)`, a branch, a call, a reduction into a
scalar output, the index `i` as a value, or a status argument.

fortad differentiates the loop body as a scalar procedure. fortgen writes
value, tangent and adjoint as CUDA device functions, and one kernel each
runs them over the elements. The adjoint of a scalar input is a sum over
elements, taken per block and then over the blocks in a fixed order, so
repeated calls return the same bits.

```python
cuda = fortad.load("libresid_cuda.so").op("resid")   # cuda.device == "cuda"

f = fortad.warp.function(cuda)          # wp.array on "cuda:0"
f = fortad.torch.function(cuda)         # torch tensors on "cuda"
```

The wrappers pass the arrays' device addresses and the current stream of
the framework, so the operation runs in order with the framework's own
kernels and nothing is copied to the host. A CPU array is refused, and so
is a NumPy call of the operation.

For JAX the source also holds XLA FFI handlers, compiled in with
`FORTAD_XLA_FFI` and the headers that come with JAX:

```console
$ nvcc -O2 -std=c++17 -shared -Xcompiler -fPIC -DFORTAD_XLA_FFI \
    -I"$(python -c 'import jax.ffi; print(jax.ffi.include_dir())')" \
    resid_op.cu -o libresid_cuda.so
```

```python
f = fortad.jax.function(cuda)           # jax arrays on a CUDA device
g = jax.jit(jax.grad(lambda u, p: jnp.sum(w*f(u, p)), argnums=(0, 1)))
```

XLA calls the handlers on its own stream, also under `jit`, and `vmap`
calls the operation once per batch element. A failure raises the
operation's message, and `on_error="nan"` gives NaN instead.

## Status codes

| Code | Meaning | Python |
| --- | --- | --- |
| 0 | success | |
| 1 | invalid input | `fortad.InvalidInput`, also a `ValueError` |
| 2 | not converged | `fortad.NotConverged` |
| 3 | singular | `fortad.Singular` |
| 4 | derivative unavailable | `fortad.DerivativeUnavailable` |
| 5 | internal | `fortad.OperationError` |

A failed value is never differentiated: PyTorch and Warp raise before the
call is recorded, and JAX reports the exception as its runtime error with the
operation's message. Code 4 means the value exists but its derivative does
not, for example at a kink. A derivative is never returned as a silent zero.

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

An operation with a status argument also lists `status <name>`. The entry
points then return its code and write a message.

A hand-written operation marks an input without derivative with
`fixed <name>` after its `in` line. Its tangent and cotangent slots stay in
the argument lists: the JVP returns code 4 when the tangent is nonzero, and
the VJP writes zeros into the cotangent slot, which fortad never returns.

A CUDA operation's entry points take the `cudaStream_t` before the message
buffer, every real pointer is device memory, and the call only queues its
work on that stream:

```c
int resid_value(const int64_t ints[], void *inputs[], void *outputs[],
                void *stream, char *message, size_t capacity);
```

Its description starts with `fortad.op.v2` and has the line `device cuda`
after `version`. The status reports a negative extent (1) and a failed
launch or allocation (5).

An output without derivative, such as an error estimate, is marked the same
way after its `out` line. Its slots also stay: the JVP need not write the
output tangent, which the bindings set to zero, and a nonzero output
cotangent raises `DerivativeUnavailable` before the VJP runs. JAX returns
the output under `stop_gradient`, PyTorch marks it non-differentiable, and
Warp creates it without a gradient.
