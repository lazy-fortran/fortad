---
title: Supported Fortran
---

fortad differentiates a defined subset of Fortran. Outside it, fortad refuses:
the command prints a diagnostic that names the construct, and the library
returns `ok = .false.` with the same `message`. It never emits a guessed
derivative.

## Capabilities

| Capability | Scope |
| --- | --- |
| scalar JVP and VJP | expressions, intrinsics, branches, supported calls |
| array JVP | whole arrays, subscripts, loops, several directions |
| array VJP | reductions, element writes, nested loops, loops in loop bodies, affine and taped nonlinear recurrences, branches and rule calls in loop bodies |
| `SPREAD` | JVP and dimension-wise reverse reduction |
| derivative only | `--no-primal` in forward and reverse mode |
| Hessian-vector product | one direction, forward over reverse |
| sparse Jacobian | static conservative patterns, column coloring, recovery |
| sparse Hessian | star coloring, symmetric recovery, one HVP per color |
| higher derivatives | univariate Taylor mode for straight-line scalar kernels |
| long time integrations | Revolve checkpoint schedules for a caller-owned loop |
| procedure calls | same-file callees inlined, others through registered rules |
| elemental procedures | generated JVP and VJP stay elemental |
| procedure dummies | same-file scalar `REAL(8)` function actuals and one fixed procedure-pointer target |
| fixed form | `.f`, `.for`, `.ftn`, `.f77` input, free-form output |
| derived types | concrete scalar, nested, inherited and array components |
| polymorphism | dispatch with exactly one provable concrete target, fixed `SELECT TYPE` arms |
| complex values | real-coordinate JVP of `conjg`, `real`, `aimag`, `cmplx`, `abs`, `*`, `/`; VJP of a real objective through `real(z)` |
| array sections | contiguous rank-one and rank-two ranges, literal unique constant vector subscripts |
| allocatables | local and dummy allocate, deallocate and `move_alloc` in forward mode, literal-extent component lifetimes in both modes |
| GPU directives | OpenMP target and OpenACC on fused positive reductions, `parallel do` reductions carried through JVP and HVP |

Forward vector mode puts the direction index first: a seed for `x(n)` has
shape `(n_directions, n)`.

A branch in a reverse-mode loop takes the same arm in the reverse iteration.
Its condition is evaluated again when it reads only the loop index, values
recomputed in the iteration and values nothing overwrites later, such as
`intent(in)` arrays. Otherwise the forward loop stores one outcome per
iteration. Integer state carried across iterations, such as the entry counter
of a sparse matrix assembly, is replayed from its value on loop entry, or
stored per iteration when the loop also carries a nonlinear recurrence or a
call. A loop with stored outcomes, integer state, calls or loops in its body
runs serially, and any other loop gets the same OpenMP directive as without
branches.

A call inside a reverse-mode loop needs a rule with one intent per argument,
see [Fortran library](library.html#derivative-rules). Its reverse stores what
the call overwrites per iteration, at a cost of the trip count times the size
of each stored variable. A loop in the body of another loop, such as the
assembly in a time step, is reversed whole once per outer iteration.

Integer and logical arguments the procedure writes, such as a status code,
are outputs of the generated VJP and keep their final value. One that is only
assigned or passed to calls keeps its name throughout, so a rule routine that
sets it in the reverse sweep sets the caller's variable. Without `--dep`, the
dependent is the sole real `intent(out)` argument.

## Refused

- vector reverse mode
- Taylor mode with arrays, loops or branches
- active `COMMON`, mutable module variables and `SAVE` state
- pointer and target aliasing, overlapping actual arguments, noncontiguous or
  computed sections, duplicate or dynamic vector subscripts
- active assumed-size dummies such as `x(*)` or `x(0:*)`
- whole derived objects as active variables, and polymorphic ownership
  outside one fixed concrete path
- invalid Fortran, with the message and line of the front end, and defined
  assignment
- active I/O, and opaque calls without a rule
- in reverse mode: a call inside a loop whose rule gives an argument count
  instead of intents, a loop inside a branch inside a loop, a loop in another
  loop's body that needs per-iteration storage (a taped recurrence, a stored
  branch outcome or a call), a variable that two statements of a loop with a
  call overwrite, per-iteration stores of arrays of rank above one, and stored
  values in a nest whose inner bounds depend on an outer index

Registered statement rules may put impure calls into the generated code.

## Design records

Each extension has a record with its exact boundary and the test that checks
it, in [`design/`](https://github.com/lazy-fortran/fortad/tree/main/design):

| Topic | Record |
| --- | --- |
| scope and target programs | [product-scope.md](https://github.com/lazy-fortran/fortad/blob/main/design/product-scope.md) |
| calls, optional and elemental procedures | [procedure-interfaces.md](https://github.com/lazy-fortran/fortad/blob/main/design/procedure-interfaces.md) |
| derived components | [derived-components.md](https://github.com/lazy-fortran/fortad/blob/main/design/derived-components.md) |
| abstract types and deferred bindings | [abstract-hierarchy.md](https://github.com/lazy-fortran/fortad/blob/main/design/abstract-hierarchy.md) |
| polymorphic ownership | [polymorphic-ownership.md](https://github.com/lazy-fortran/fortad/blob/main/design/polymorphic-ownership.md) |
| complex values | [complex-values.md](https://github.com/lazy-fortran/fortad/blob/main/design/complex-values.md) |
| allocation lifetime | [allocation-lifetime.md](https://github.com/lazy-fortran/fortad/blob/main/design/allocation-lifetime.md) |
| aliasing and sections | [aliasing.md](https://github.com/lazy-fortran/fortad/blob/main/design/aliasing.md) |
| assumed rank | [assumed-rank-select-rank.md](https://github.com/lazy-fortran/fortad/blob/main/design/assumed-rank-select-rank.md) |
| fixed form | [source-forms.md](https://github.com/lazy-fortran/fortad/blob/main/design/source-forms.md) |
| GPU directives | [gpu.md](https://github.com/lazy-fortran/fortad/blob/main/design/gpu.md) |
