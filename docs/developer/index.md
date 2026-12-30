---
title: Developer guide
---

## Build and test

```console
$ git clone https://github.com/lazy-fortran/fortad.git
$ cd fortad
$ fo check      # build, then run the test suite
$ fo            # also lint and format checks
$ fo doc        # this site, into build/doc
```

[fo](https://github.com/lazy-fortran/fo) drives fpm. `fpm.toml` pins
[fortfront](https://github.com/lazy-fortran/fortfront) (parser and semantic
analysis) and [fortgen](https://github.com/lazy-fortran/fortgen) (code
generation conventions) to fixed revisions.

Most tests in `test/` generate derivative code, compile it with `gfortran`,
run it and compare against an analytic derivative, a finite-difference step
sweep or an adjoint identity \(\langle \bar y, J v \rangle = \langle J^T \bar y, v \rangle\).

## Pipeline

```mermaid
flowchart LR
    src[Fortran source] --> ff[fortfront tree]
    ff --> lower[fortad_lower]
    lower --> ir[fortad_ir]
    ir --> fwd[fortad_forward]
    ir --> rev[fortad_reverse]
    ir --> tay[fortad_taylor_gen]
    fwd --> opt[fortad_opt, cse, dce]
    rev --> opt
    tay --> opt
    opt --> emit[fortad_emit]
    emit --> out[Fortran source]
```

| Module | Role |
| --- | --- |
| `fortad` | public API |
| `fortad_lower`, `fortad_lower_*` | fortfront tree to fortad IR, with the refusals |
| `fortad_child`, `fortad_wire`, `fortad_source`, `fortad_syntax` | front end in a child process |
| `fortad_ir` | differentiation IR |
| `fortad_inline` | inlining of same-file callees |
| `fortad_forward` | tangent (JVP) procedure |
| `fortad_reverse`, `fortad_reverse_loop`, `fortad_affine` | adjoint (VJP) procedure, reduction and affine loops |
| `fortad_taylor_gen`, `fortad_taylor` | Taylor transformation and arithmetic |
| `fortad_rules`, `fortad_registry`, `fortad_linalg_rules` | intrinsic and user derivative rules |
| `fortad_opt`, `fortad_cse`, `fortad_dce` | optimization of generated statements |
| `fortad_emit` | IR to Fortran |
| `fortad_sparse`, `fortad_pattern`, `fortad_revolve` | coloring, static patterns, checkpoint schedules |
| `fortad_directive` | OpenMP and OpenACC loop directives |

The [IR decision record](https://github.com/lazy-fortran/fortad/blob/main/design/ir.md)
explains the separate IR behind fortfront's tree.

## Documentation

`fo doc` runs the example program `example/rosenbrock_doc.f90` in
`build/doc-media`. It writes the generated routines, the outputs of the checks
and the figure that the user guide includes. Pages are in `docs/`, the API
reference comes from the doc comments in `src/`.

## Contributing

- [CONTRIBUTING.md](https://github.com/lazy-fortran/fortad/blob/main/CONTRIBUTING.md):
  issues, tests, dependency changes
- [design/](https://github.com/lazy-fortran/fortad/tree/main/design): design
  records with the boundary of each extension and its test
- [PROVENANCE.md](https://github.com/lazy-fortran/fortad/blob/main/PROVENANCE.md):
  the publication behind each algorithm
- [LEGAL.md](https://github.com/lazy-fortran/fortad/blob/main/LEGAL.md): use of
  third-party material
- [fortad-bench](https://github.com/lazy-fortran/fortad-bench): benchmarks
  and comparisons with other AD tools. `bench/` and `scripts/` here hold the
  small in-repository benchmarks.
