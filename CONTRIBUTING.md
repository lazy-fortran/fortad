# Contributing

Use the [issue tracker](https://github.com/lazy-fortran/fortad/issues) for defects
and proposed extensions. A report should include the input procedure, the command,
the compiler version, and the expected derivative or diagnostic.

Build and run the native test suite with `fo check`. Procedures on a call
cycle carry `recursive`, because gfortran does not make them recursive by
default. CI runs the tests with `-fcheck=recursion`, and so can you:
`FORTAD_CLI=<built fortad> fpm test --flag "-g -fcheck=recursion"`. A plain `fo` also runs lint
and formatting checks. Dependencies are pinned in `fpm.toml`; a dependency change
must be checked with the transformation and generated-code oracles.

Add regression coverage in `test/` for a change in accepted input or emitted
code. Check generated derivatives against an analytical result, a finite-difference
step sweep, or another independent oracle. Agreement with another automatic
differentiation tool is supporting evidence.

Keep expensive benchmarks and external toolchains in
[fortad-bench](https://github.com/lazy-fortran/fortad-bench). Record workload,
compiler, flags, engine versions and correctness checks for performance claims.
Read [LEGAL.md](LEGAL.md) and update [PROVENANCE.md](PROVENANCE.md) before adapting
third-party material.

## Errors and derivatives

- Code that a solve or an operation can reach never calls `stop` or
  `error stop`. A failure travels back as a status, Go style: the last dummy
  argument is the status, the caller checks it right after the call and
  returns at once, so the first failure is the one reported.
- Operations called from C or Python report the fortad codes: 0 success,
  1 invalid input, 2 not converged, 3 singular, 4 derivative unavailable,
  5 internal.
- A failed value is never differentiated. Where the value exists but its
  derivative does not, for example at a kink, the code is 4. A derivative is
  never returned as a silent zero or NaN.
- Error estimates and residual norms are outputs, not statuses.
- `fortad op` maps a trailing `integer, intent(out)` dummy of the operation
  to these codes. Generated derivatives keep every store to such a status,
  and rule routines write it only on failure, so a failure stays set.
- Routines named in a call rule take plain arguments, add into the adjoint
  outputs rather than overwriting them, and take the same status argument.
