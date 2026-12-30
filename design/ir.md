# IR decision

## Decision

fortad lowers the tree of [FortFront](https://github.com/lazy-fortran/fortfront)
into an IR of its own. It never changes the tree.

## Boundary with FortFront

FortFront reads one program per process into global arrays, resolves every
name, checks the rules of the language and stops at the first mistake. A user
of fortad differentiates many sources in one process and wants a refusal
instead of a stop. `lower_source` therefore forks a child, which reads and
lowers the source and sends back either the IR or a message.

| Module | Role |
| --- | --- |
| `fortad_child`, `fortad_wire` | the child process, and the IR as text |
| `fortad_source` | source text and message for FortFront |
| `fortad_syntax` | questions about the tree |
| `fortad_lower_*` | tree to IR, with the refusals |

FortFront's `get_byte` and `put_error_byte` are external procedures that
fortad defines. A program that uses fortad cannot define them again.

An invalid program is refused with FortFront's message and line, behind
`parse failed:`. The operating system must provide `fork`, so native Windows is
not supported.

Two procedures of a source can have the same name, in two modules for example.
The IR calls the second one `value__2`, and the output has the name from the
source again.

## Reasons for a separate IR

Differentiation needs derivative storage, inlining, data-flow reversal and safe
insertion of statements. None of them belongs to a parser.

## Consequence for fortad

The front end parses and gives the meaning. fortad owns the IR, its passes and
the emission of Fortran.
The lowering boundary copies the frontend's typed and resolved facts into
arena-indexed fortad records. The derivative pipeline can then rename values,
reorder statements, add tangent or adjoint statements, and refuse unsupported
control flow without mutating the source AST.
