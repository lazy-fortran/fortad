# Changelog

## Unreleased
- The new FortFront reads and checks the source, in a child process. Invalid
  Fortran is refused with its message and line.
- Procedures with the prefix `pure` give `pure` derivatives, and `intent` of the
  caller stays.
- Generic names, defined operators and generic bindings are resolved by the
  rules of the language. Equal names in two modules are kept apart.
- `fortad op --target cuda` writes a pointwise operation as CUDA: value,
  JVP and VJP kernels from fortad's derivatives through fortgen's CUDA
  emitter, with entry points that take device pointers and a CUDA stream
  (`fortad.op.v2`, `device cuda`). `fortad.warp` and `fortad.torch` call them
  on GPU arrays without copies, and `fortad.jax` through the XLA FFI handlers
  that the source defines with `FORTAD_XLA_FFI`.
- The straight-line subset of fortad's IR lowers to fortgen's kernel IR
  (`fortad_kernel_lower`); everything else is refused by name. Equal
  subexpressions share one node, also across statements, and values that a
  later assignment replaces are dropped, so no temporary is repeated or unused.

## 0.2.0 (2026-11-14)
- Pin the parser and source-generation dependencies so a single checkout builds
  without sibling repositories.
- Guard declaration lookups before indexing and allow recursive lowering of
  nested call arguments in runtime-checked builds.
- Add citation metadata and contributor guidance; keep capability and verification
  limits in the user documentation.

## 0.1.0

Initial source-transformation interface, including forward and reverse products,
Hessian-vector products, sparse recovery, and bounded higher-order propagation.
See [supported Fortran and limits](docs/user/support.md) for the implemented subset.
