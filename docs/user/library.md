---
title: Fortran library
---

The library takes Fortran source text and returns Fortran source text. The
command line is a thin layer over it and emits the same code.

```toml
[dependencies]
fortad = { git = "https://github.com/lazy-fortran/fortad.git" }
```

The library reads each source in a forked child process, so it needs Linux or
macOS. The external names `get_byte` and `put_error_byte` belong to it.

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
! statement templates for a subroutine call, one intent per argument
call fad_add_call_rule("solve", tangent=tangent, adjoint=adjoint, &
    intents="in,in,in,in,in,in,out,inout", stat=stat)
```

In statement templates `$k` is the k-th actual argument, `$kd` its tangent and
`$kb` its adjoint. fortad substitutes the text without checking it, so a rule
needs its own derivative test.

`intents` gives `in`, `out` or `inout` per actual argument, as the dummies of
the routine's interface do. The older form passes only the argument count,
`fad_add_call_rule("solve", 8, tangent, adjoint, stat)`, and is refused for a
call inside a loop. With intents, the adjoint statements follow this contract:

| Intent | `$kb` before the adjoint statements | `$kb` after them |
| --- | --- | --- |
| `in` | adjoint of the input so far | the rule has added its part |
| `out` | adjoint of the output | fortad sets it to zero |
| `inout` | adjoint of the output | the rule leaves the adjoint of the input |

`$k` in an adjoint statement is the value of the actual after the call.
Integer arguments carry no adjoint, and an integer `out` or `inout` actual
such as a status is passed through unchanged, so a rule routine that sets it
on failure sets the caller's variable. When the source shows the routine, as
a module procedure, fortad refuses intents that differ from its dummies.

Inside a loop, the reverse sweep does not run the call again. Per iteration
it stores what the call overwrites, on entry to the iteration and after the
call, and each actual whose value the adjoint statements read and the loop
also writes. An actual that another statement of the loop also writes is
stored just before the call as well. Each store costs the trip count times
the size of the variable. Such a loop runs its reverse iterations backwards
and serially. An array element can be an actual of any intent: fortad passes
it through a scalar copy.

`fad_register_blas_lapack_rules` adds an opt-in rule for LAPACK `dgesv` that
reuses the LU factorization. The caller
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
