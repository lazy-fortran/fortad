---
title: Fortran library
---

The library takes Fortran source text and returns Fortran source text. The
command line is a thin layer over it and emits the same code.

```toml
[dependencies]
fortad = { git = "https://github.com/lazy-fortran/fortad.git" }
```

## Example

This program writes the tangent, adjoint and Hessian-vector routines of the
[getting started](index.html) page, then compiles and runs the checks:

```fortran
{!example/rosenbrock_doc.f90!}
```

Each call returns a [[fad_result_t]]. On success `ok` is true and `code` holds
the generated module. Otherwise `message` names the refused construct and,
where known, its line.

## Entry points

| Function | Product | Default generated name |
| --- | --- | --- |
| [[fad_jvp]] | forward mode, JVP, vector mode with `n_directions` | `<procedure>_jvp` |
| [[fad_vjp]] | reverse mode, VJP | `<procedure>_vjp` |
| [[fad_hvp]] | forward over reverse, HVP | `fad_hvp` |
| [[fad_taylor]] | Taylor coefficients of a straight-line scalar kernel | `<procedure>_taylor` |
| [[fad_roundtrip]] | parse and re-emit without differentiation | |

Common optional arguments:

- `module_name` wraps the routine in a module, which gives the caller a
  compiler-checked interface. If it differs from the routine name only in
  case, the module is named `<module_name>_module`.
- `from` selects the procedure of a multi-procedure source. The others stay
  available for inlining.
- `with_primal = .false.` drops work needed only for the primal value.
- Absent and blank optional strings both select the default.

The argument list of a generated routine follows the primal and the mode.
Read `code` before writing the call.

## Derivative rules

A call to a procedure whose body is not in the source needs a rule. Rules are
process-wide state: clear and register them before a transformation, not
concurrently with one.

```fortran
call fad_clear_rules()
! scalar partials over the arguments $1, $2, ...
call fad_add_rule("eos_pressure", ["deos_drho($1, $2)", "deos_dtemp($1, $2)"], stat)
! statement templates for a subroutine call
call fad_add_call_rule("solve", 3, tangent, adjoint, stat)
```

In statement templates `$k` is the k-th actual argument, `$kd` its tangent and
`$kb` its adjoint. fortad substitutes the text without checking it, so a rule
needs its own derivative test. `fad_register_blas_lapack_rules` adds an
opt-in rule for LAPACK `dgesv` that reuses the LU factorization. The caller
then links BLAS and LAPACK.

Rules also cover converged nonlinear roots, fixed points (two-phase method of
Christianson), FFT, quadrature, interpolation and `erf`. The
[design records](https://github.com/lazy-fortran/fortad/tree/main/design)
`blas-lapack-rules.md`, `implicit-root-rules.md`, `fixed-point-rules.md` and
`library-rules.md` give the templates and their tests.

## Sparse recovery, checkpointing and Taylor arithmetic

The coloring routines (`colour_columns`, `star_colour_columns`, `seed_matrix`,
`recover_entries`, `recover_symmetric`), the Revolve schedule
(`revolve_schedule`) and the Taylor arithmetic (`tay_*`) are used as shown on
[Derivative products](products.html). Their arguments are in the
[API reference](../../module/fortad.html).
