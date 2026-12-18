---
title: Command line
---

## Forms

```console
$ fortad kernel.f90                  # JVP, writes kernel_jvp.f90
$ fortad kernel.f90 --mode reverse   # VJP, writes kernel_vjp.f90
$ fortad jvp kernel.f90              # JVP, writes kernel_jvp.f90
$ fortad vjp kernel.f90              # VJP, writes kernel_vjp.f90
$ fortad hvp kernel.f90              # HVP, writes kernel_hvp.f90
$ fortad all kernel.f90              # JVP and VJP, two files
$ fortad check kernel.f90            # parse and re-emit, no derivative
$ fortad vjp kernel.f90 x,y          # explicit inputs, writes to standard output
$ fortad op kernel.f90 --output kernel_op.f90   # operation for Python frameworks
```

```text
fortad FILE [NAMES] [OPTIONS]
fortad jvp|vjp|hvp FILE [NAMES] [OPTIONS]
fortad jvp|vjp|hvp NAMES [OPTIONS] FILE
fortad all FILE [NAMES]
fortad check [--proc NAME] [--output PATH] FILE
fortad op FILE [--proc NAME] [--op-version V] [--output PATH] [--target cpu|cuda] [--rule SPEC]... [--call-rule SPEC]...
fortad --indep NAMES [OPTIONS] FILE
fortad [PRODUCT] --head 'NAME(arg1 arg2)' [OPTIONS] FILE
```

JVP is the Jacobian-vector product (forward mode), VJP the vector-Jacobian
product (reverse mode) and HVP the Hessian-vector product
(forward-over-reverse). `op` writes the subroutine with its JVP, VJP and C
entry points for JAX, PyTorch and Warp, see [Call from Python](python.html).
With `--target cuda` it writes CUDA source for a pointwise subroutine
instead, whose arrays stay on the GPU.

## Inferred names

Without `NAMES`, fortad takes the first procedure (or `--proc NAME`) and
infers:

| Item | Rule |
| --- | --- |
| inputs | dummies that are not `intent(out)` |
| reverse output | the function result or the sole `intent(out)` dummy |
| generated procedure | `<procedure>_<product>` |
| wrapper module | `<stem>_<product>_mod` |
| output file | `<stem>_<product>.f90` beside the input |

`--verbose` prints these decisions. Explicit names, `--proc`, `--dep`,
`--name`, `--module` and `--output` override them.

- `--output selected_vjp.f90` selects the procedure `selected` in a
  multi-procedure file when it exists. `--proc` always wins.
- A legacy subroutine without `INTENT` gets its output from a write-before-read
  analysis when exactly one dummy qualifies.
- When the reverse output is ambiguous, fortad writes nothing and lists the
  candidates with the `--dep NAME` override to use.
- For derived-type dummies, fortad selects the concrete `REAL` components that
  are read, such as `grid%x`, and never a whole derived object.

## Options

| Option | Scope | Meaning |
| --- | --- | --- |
| `-i`, `--indep a,b` | flag and bare forms | independent variables |
| `-m`, `--mode MODE` | flag and bare forms | `forward`, `reverse` or `hessian` |
| `--dep name` | reverse | dependent variable |
| `--directions name` | forward | direction-count dummy, selects vector mode |
| `--name name` | derivative modes | generated procedure name |
| `--module name` | derivative modes | wrapper module name |
| `--proc name` | all | procedure in a multi-procedure file |
| `--head 'NAME(a b)'`, `-head` | all | procedure and active arguments |
| `--no-primal` | forward, reverse | omit work needed only for the primal value |
| `--verbose` | inferred forms | print the inferred names |
| `--roundtrip` | standalone | same as `check` |
| `--rule spec` | derivative modes | scalar rule `NAME:partial;partial` |
| `--call-rule spec` | derivative modes | statement rule `NAME:intents:tangent;...\|adjoint;...`, intents as `in,in,out` or an argument count |
| `-o`, `--output path` | all | output file |
| `--version`, `-h`, `--help` | standalone | version or help |

- Values are separate arguments: `--mode reverse`, not `--mode=reverse`.
- Quote rule specifications, because `$`, `;` and `|` are shell syntax.
- A call inside a loop needs the intent form of `--call-rule`, for example
  `'solve:in,in,in,in,in,in,out,inout:call solve_tangent(...)|call solve_adjoint(...)'`.
- One input file. Two existing paths are rejected as ambiguous.
- `all` rejects `--output`, `--name` and `--module`.
- `check` re-emits one procedure. It does not show that a compiler accepts the
  file or that fortad can differentiate it.

Rules are explained in [Fortran library](library.html#derivative-rules).

## Tapenade compatibility

| Tapenade command | Result |
| --- | --- |
| `fortad -p -O out -o kernel source.f` | `out/kernel_p.f90` (parse only) |
| `fortad -d -root kernel -O out -o kernel source.f` | `out/kernel_d.f90` (forward) |
| `fortad -b -root kernel -O out -o kernel source.f` | `out/kernel_b.f90` (reverse) |
| `fortad -d -vector -o kernel source.f` | forward vector mode, direction count `nd` |

- `-multi` is the same as `-vector`. Both are forward mode only.
- `-root` may be omitted when `-o STEM` names a procedure.
- `-context`, `-fixinterface` and `-standalonediff` are accepted and have no
  effect, because fortad always uses the whole file, emits module interfaces
  and writes standalone source.
- `-ext FILE` is accepted but not read. Register the operation with `--rule`
  or `--call-rule`.
- Fixed form is selected by the suffix `.f`, `.for`, `.ftn` or `.f77`. The
  output is free form.
