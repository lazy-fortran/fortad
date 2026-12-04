---
title: Performance
---

Measurements live in
[fortad-bench](https://github.com/lazy-fortran/fortad-bench) with compiler,
hardware, flags, raw output and a correctness check for each run. Speed-up of
fortad-generated code over Enzyme (an LLVM-based AD tool) on the recorded
workloads:

| Workload | fortad / Enzyme speed-up |
| --- | --- |
| `dot_sin`, one forward direction | 1.08 |
| `dot_sin`, sixteen forward directions, per direction | about 10 |
| fused reverse reduction | 1.7 to 1.8 |
| element-write stencil | 2.1 to 2.2 |
| taped nonlinear recurrence | 0.97 (Enzyme faster) |

An earlier comparison on the VMEC++ equilibrium code found hand-written
Fortran derivatives 1.5 to 1.9 times slower than C++ with Enzyme. These
numbers hold for these workloads and toolchains only. Measure your own.
