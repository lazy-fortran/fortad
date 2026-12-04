---
title: Derivative products
---

For \(y = F(x)\) with Jacobian \(J = \partial F / \partial x\), fortad emits
routines for these products. The caller owns storage, loops and solvers.

| Need | Product | Command | Cost |
| --- | --- | --- | --- |
| directional derivative | \(J v\) | `fortad jvp` | one forward sweep |
| gradient of a scalar | \(J^T \bar y\), \(\bar y = 1\) | `fortad vjp` | one reverse sweep |
| both | JVP and VJP | `fortad all` | two generated modules |
| several directions | \(J V\) | `fortad jvp --directions k` | one primal sweep for all columns |
| Hessian action | \(H v\) | `fortad hvp` | one product per direction |
| sparse Jacobian or Hessian | compressed products | coloring and recovery | one product per color |

Few inputs and many outputs favor forward mode. Few outputs and many inputs
favor reverse mode. For large input and output spaces use matrix-free
\(Jv\) and \(u^T J\) products or sparse compression, and measure the whole
workload when both modes are viable.

## Gradient

```console
$ fortad vjp rosenbrock.f90
```

```fortran
f_b = 1.0d0
call rosenbrock_vjp(x, f, f_b, x_b)   ! x_b = gradient of f
```

A seed other than one scales the result and gives the general VJP.
`--no-primal` drops the work needed only for the value of `f`. The complete
run is on the [getting started](index.html) page.

## Hessian-vector product

```console
$ fortad hvp rosenbrock.f90
```

fortad first emits the VJP and then differentiates that code in forward mode
(forward-over-reverse). Seed the tangent `x_d` with \(v\) and `f_b` with one.
The tangent of the adjoint, `x_b_d`, is \(H v\):

```fortran
{!build/doc-media/rosenbrock_hvp.f90!}
```

The check against the analytic Hessian,

```fortran
{!tutorial/check_rosenbrock_hvp.f90!}
```

prints

```text
{!build/doc-media/check_rosenbrock_hvp.txt!}
```

The routine takes one direction. A dense Hessian needs one call per unit
direction and a sparse Hessian one call per color. A batch loop that the VJP
marks parallel stays parallel in the HVP.

## Several directions and linear uncertainty propagation

Vector forward mode carries \(k\) directions through one primal sweep. Name the
direction-count dummy:

```console
$ fortad jvp model.f90 x --directions k
```

The direction index comes first: for `x(n)` the seed is `x_d(k, n)`.

For an input covariance \(\Sigma_x = L L^T\), first-order propagation gives

\[ \Sigma_y = J \Sigma_x J^T = (J L)(J L)^T , \]

and one vector JVP with the columns of \(L\) as directions returns \(J L\):

```fortran
do j = 1, k
    x_d(j, :) = l(:, j)
end do
call model_jvp(k, n, x, x_d, y1, y1_d, y2, y2_d)
jl(1, :) = y1_d
jl(2, :) = y2_d
cov_y = matmul(jl, transpose(jl))
```

This linearizes at one point. It misses skewness, threshold crossings and
curvature across a wide input distribution, and it returns zero at a
stationary point. The construction is executed by
[`test_products_oracle.f90`](https://github.com/lazy-fortran/fortad/blob/main/test/test_products_oracle.f90).

## Gauss-Newton

For a residual \(r(x)\), a JVP \(w = J v\) followed by a VJP with seed \(w\)
gives \(J^T J v\). A Krylov solver uses this as the action of \(J^T J\)
without forming a matrix.

## Sparse Jacobians and Hessians

`sparsity_t` holds the structural pattern by columns. A pattern that misses a
nonzero loses that entry, so take it from `fad_static_pattern` or supply a
conservative one. Columns that share no row use one forward direction:

```fortran
use fortad, only: sparsity_t, colour_columns, seed_matrix, recover_entries

call colour_columns(pattern, colour, n_colours, stat)
call seed_matrix(pattern, colour, n_colours, seeds)          ! seeds(colour, column)
call model_jvp(n_colours, n, x, seeds, y, compressed)        ! compressed(colour, row)
call recover_entries(pattern, colour, compressed, values)    ! order of pattern%rows
```

For a symmetric Hessian use star coloring and one HVP per color:

```fortran
call star_colour_columns(pattern, colour, n_colours, stat)
call seed_matrix(pattern, colour, n_colours, seeds)
do c = 1, n_colours
    call objective_hvp(x, seeds(c, :), f, f_d, 1.0d0, x_b, compressed(c, :))
end do
call recover_symmetric(pattern, colour, compressed, values, stat)
```

The HVP argument list follows the primal procedure, so read the generated
interface before writing the call. For a ten-column symmetric arrowhead,
star coloring needs two colors where column coloring needs ten
([`test_sparse_oracle.f90`](https://github.com/lazy-fortran/fortad/blob/main/test/test_sparse_oracle.f90)).

## Checkpointing

`revolve_schedule` returns the binomial checkpoint schedule of Griewank and
Walther (Revolve) for a time loop that the caller owns:

```fortran
use fortad, only: revolve_schedule, revolve_t, &
                  REV_ADVANCE, REV_TAKESHOT, REV_RESTORE, REV_TURN

call revolve_schedule(n_steps, n_slots, schedule, stat)
do i = 1, schedule%n_actions
    select case (schedule%actions(i)%kind)
    case (REV_ADVANCE)
        ! run the primal from step %from to step %to
    case (REV_TAKESHOT)
        ! save the state of step %from in slot %slot
    case (REV_RESTORE)
        ! restore slot %slot
    case (REV_TURN)
        ! apply the adjoint of step %from
    end select
end do
```

\(s\) slots and \(r\) repetitions cover \(\binom{s+r}{s}\) steps, so 10 slots
cover 3003 steps with 5 repetitions.

## Taylor mode

`fad_taylor` rewrites a straight-line scalar kernel into Taylor coefficient
arithmetic of any order \(d\) chosen at run time, at \(O(d^2)\) per operation.
The coefficients are

\[ a_k = \frac{1}{k!} \left. \frac{d^k}{dt^k} f(x + t v) \right|_{t=0} , \]

and `tay_derivative(a, k)` returns \(k!\, a_k\). Arrays, loops and branches
are refused in this mode.

## Product names in other tools

| ADOL-C driver | fortad |
| --- | --- |
| `jac_vec` | `fad_jvp` |
| `vec_jac` | `fad_vjp` |
| `hess_vec` | `fad_hvp` |
| `jacobian` | repeated or vector `fad_jvp`, sparse recovery |
| `hessian` | repeated `fad_hvp`, symmetric sparse recovery |
