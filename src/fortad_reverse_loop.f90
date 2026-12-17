module fortad_reverse_loop
    !! Reverse mode over reduction loops.
    !!
    !! The loop shape this handles is the one real gradient workloads are made
    !! of: a loop whose body computes per-iteration temporaries and accumulates
    !! them linearly into one or more running totals.
    !!
    !!     do i = lo, hi
    !!         t = g(a(i), b(i))
    !!         s = s + t
    !!     end do
    !!
    !! Two facts make this case both correct and fast without any tape.
    !!
    !! First, the adjoint of a linear accumulation does not need the
    !! accumulator's value. `s = s + e` contributes `e_b += s_b` and leaves
    !! `s_b` unchanged, so `s_b` is loop-invariant and nothing about `s` has to
    !! be saved.
    !!
    !! Second, every per-iteration temporary depends only on loop-invariant
    !! values and on arrays indexed by the loop variable, so the reverse sweep
    !! recomputes it instead of storing it. Recomputation costs flops; a tape
    !! costs memory bandwidth, and on current hardware bandwidth is the scarcer
    !! resource.
    !!
    !! The consequence worth stating: because `s_b` is loop-invariant and the
    !! per-iteration work is independent, **the emitted reverse loop carries no
    !! loop-carried dependence and is parallelisable**, which a taped adjoint of
    !! the same loop is not.
    !!
    !! A nonlinear loop-carried recurrence is taped per iteration instead.
    !!
    !! A branch in the body is reversed by taking the same arm in the reverse
    !! iteration. Its condition is evaluated again when everything it reads is
    !! recomputed or unchanged there, and its outcome is taped otherwise.
    !! Integer state carried across iterations, such as an entry counter, has
    !! no adjoint and is replayed from its value on entry to the loop.
    use fortad_registry, only: call_rule_has_intents
    use fortad_ir, only: fad_proc_t, fad_base_name, &
        FAD_ASSIGN, FAD_DO, FAD_END_DO, FAD_IF, FAD_ELSE, &
        FAD_END_IF, FAD_VAR, FAD_INDEX, FAD_BINOP, FAD_CONST, &
        FAD_UNOP, FAD_CALL_STMT
    implicit none
    private

    integer, parameter, public :: LOOP_OK = 0
    integer, parameter, public :: LOOP_NOT_A_LOOP = 1
    integer, parameter, public :: LOOP_UNSUPPORTED = 2

    integer, parameter :: EVENT_NONE = 0, EVENT_READ = 1, EVENT_DEFINED = 2, &
        EVENT_PARTIAL = 3

    public :: loop_shape_t, analyse_loop, split_accumulation, target_base, &
        branch_bounds, stmt_reads, is_passive_type, matching_end_do, &
        reads_name

    type :: loop_shape_t
        !! What `analyse_loop` found.
        integer :: status = LOOP_NOT_A_LOOP
        character(len=:), allocatable :: message
        !> Statement indices of the `do` and its matching `end do`.
        integer :: first = 0, last = 0
        !> Names accumulated into linearly, and the temporaries recomputed.
        character(len=64), allocatable :: accumulators(:)
        integer :: n_accumulators = 0
        character(len=64), allocatable :: temporaries(:)
        integer :: n_temporaries = 0
        !> Array-element targets, `c(i)`, written once per iteration.
        character(len=64), allocatable :: elements(:)
        integer :: n_elements = 0
        !> Loop-carried variables whose value must be stored per iteration.
        character(len=64), allocatable :: carried(:)
        integer :: n_carried = 0
        !> Carried variables the body is **linear** in. Their adjoint
        !> coefficient does not depend on their value, so nothing about them
        !> needs storing or recomputing.
        character(len=64), allocatable :: linear(:)
        integer :: n_linear = 0
        !> Statement indices of every `do` in the nest, outermost first.
        integer :: header_stmt(8) = 0
        integer :: n_headers = 0
        !> Integer or logical variables carried across iterations, such as an
        !> entry counter. They have no adjoint, but the reverse sweep needs
        !> their value at every statement that reads them.
        character(len=64), allocatable :: passive(:)
        integer :: n_passive = 0
        !> Number of `if` constructs in the body.
        integer :: n_branches = 0
        !> Statements of the innermost body of the perfect nest. Every `do`
        !> in it is a child loop with its own reversal.
        integer :: body_first = 0, body_last = 0
        integer, allocatable :: child_first(:)
        integer :: n_children = 0
        !> Calls with an intent rule in the body.
        integer :: n_calls = 0
    end type loop_shape_t

contains

    subroutine analyse_loop(p, first, shape, active)
        !! Classify the loop starting at statement `first`.
        type(fad_proc_t), intent(in) :: p
        integer, intent(in) :: first
        type(loop_shape_t), intent(out) :: shape
        logical, intent(in), optional :: active(:)
        character(len=:), allocatable :: target
        integer :: i, depth, if_depth, di, if_line, inner_last
        logical :: is_accum

        shape%status = LOOP_NOT_A_LOOP
        if (first < 1 .or. first > p%n_stmts) return
        if (p%stmts(first)%kind /= FAD_DO) return

        shape%first = first
        depth = 0
        shape%last = 0
        do i = first, p%n_stmts
            select case (p%stmts(i)%kind)
            case (FAD_DO)
                depth = depth + 1
            case (FAD_END_DO)
                depth = depth - 1
                if (depth == 0) then
                    shape%last = i
                    exit
                end if
            end select
        end do
        if (shape%last == 0) then
            shape%status = LOOP_UNSUPPORTED
            shape%message = "unterminated do loop"
            return
        end if

        ! Sized from the body, not from a constant. A body cannot have more
        ! distinct assignment targets than it has statements, so this cannot
        ! overflow - and overflowing was silent: a degree-eleven Bezier edge
        ! area has fifty-four temporaries, the thirty-fifth onwards were
        ! dropped from the shape, and the derivative came out referring to
        ! variables it never declared.
        block
            integer :: room
            room = max(16, shape%last - shape%first)
            allocate (shape%accumulators(room), shape%temporaries(room))
            allocate (shape%elements(room), shape%carried(room), &
                shape%linear(room), shape%passive(room), shape%child_first(room))
        end block
        shape%n_headers = 1
        shape%header_stmt(1) = first
        shape%linear = ""
        shape%n_linear = 0
        shape%accumulators = ""
        shape%temporaries = ""
        shape%elements = ""
        shape%carried = ""
        shape%n_accumulators = 0
        shape%n_temporaries = 0
        shape%n_elements = 0
        shape%n_carried = 0
        shape%passive = ""
        shape%n_passive = 0
        shape%n_branches = 0
        if_depth = 0
        if_line = 0
        shape%n_children = 0
        shape%n_calls = 0

        ! A `do` that spans the whole body of the level above is the next
        ! level of a perfect nest, which inverts as one flat body.
        inner_last = shape%last
        do while (shape%header_stmt(shape%n_headers) + 1 < inner_last - 1)
            i = shape%header_stmt(shape%n_headers) + 1
            if (p%stmts(i)%kind /= FAD_DO) exit
            if (matching_end_do(p, i) /= inner_last - 1) exit
            if (shape%n_headers >= size(shape%header_stmt)) then
                shape%status = LOOP_UNSUPPORTED
                shape%message = "reverse mode: loop nest is deeper than "// &
                    "fortad supports"
                return
            end if
            shape%n_headers = shape%n_headers + 1
            shape%header_stmt(shape%n_headers) = i
            inner_last = inner_last - 1
        end do
        shape%body_first = shape%header_stmt(shape%n_headers) + 1
        shape%body_last = inner_last - 1

        i = shape%body_first - 1
        do
            i = i + 1
            if (i > shape%body_last) exit
            select case (p%stmts(i)%kind)
            case (FAD_ASSIGN)
                target = p%stmts(i)%target
                if (index(target, "(") == 0) then
                    di = p%decl_index(target)
                    if (di > 0) then
                        if (is_passive_type(p%decls(di)%type_name) .and. &
                            is_loop_carried(p, shape%first, shape%last, i, &
                            target)) then
                            call add_name(shape%passive, shape%n_passive, target)
                            cycle
                        end if
                    end if
                end if
                if (index(target, "(") > 0) then
                    ! `c(i) = expr` writes a distinct element per iteration, so
                    ! the value is still there after the loop and the adjoint is
                    ! a scatter into `c_b(i)`. Nothing needs saving. What is not
                    ! allowed is reading the same array back within the loop,
                    ! which would make the write order matter.
                    if (reads_name(p, p%stmts(i)%value, target_base(target))) then
                        shape%status = LOOP_UNSUPPORTED
                        shape%message = "reverse mode: '"//target_base(target)// &
                            "' is both read and written in the same loop; that "// &
                            "needs per-iteration storage"
                        return
                    end if
                    call add_name(shape%elements, shape%n_elements, target)
                    cycle
                end if
                ! A variable is an accumulator only when every write to it is
                ! one. A single other write, in any arm of a branch, makes it
                ! a recurrence.
                is_accum = is_linear_accumulation(p, shape%first, i, target) &
                    .and. .not. overwritten(p, shape, target)
                if (is_accum) then
                    call add_name(shape%accumulators, shape%n_accumulators, target)
                else
                    if (is_loop_carried(p, shape%first, shape%last, i, target)) then
                        ! Loop-carried: the reverse sweep needs this variable's
                        ! value at each iteration, and unlike a per-iteration
                        ! temporary it cannot be recomputed from loop-invariant
                        ! data. It is taped.
                        call add_name(shape%carried, shape%n_carried, target)
                        cycle
                    end if
                    ! A temporary written more than once is not ambiguous: the
                    ! emitter gives each write its own version, exactly as it
                    ! does outside a loop. It is recorded once here.
                    if (.not. is_known(shape%temporaries, shape%n_temporaries, &
                        target)) then
                        call add_name(shape%temporaries, shape%n_temporaries, target)
                    end if
                end if
            case (FAD_DO)
                ! Any other loop in the body is a child: it is reversed as a
                ! whole, and its own statements are its own business.
                if (if_depth > 0) then
                    shape%status = LOOP_UNSUPPORTED
                    shape%message = "reverse mode: a loop inside the branch "// &
                        "at line "//itoa(if_line)//" inside a loop is not "// &
                        "supported"
                    return
                end if
                shape%n_children = shape%n_children + 1
                shape%child_first(shape%n_children) = i
                i = matching_end_do(p, i)
            case (FAD_IF)
                if_depth = if_depth + 1
                if (if_depth == 1) if_line = p%stmts(i)%line
                shape%n_branches = shape%n_branches + 1
            case (FAD_END_IF)
                if_depth = if_depth - 1
            case (FAD_ELSE)
                continue
            case (FAD_CALL_STMT)
                ! Inside a loop the reverse sweep must know which actuals the
                ! call overwrites, so the rule has to state its intents.
                if (.not. call_rule_has_intents(p%stmts(i)%target)) then
                    shape%status = LOOP_UNSUPPORTED
                    shape%message = "reverse mode: the call to '"// &
                        p%stmts(i)%target//"' at line "//itoa(p%stmts(i)%line)// &
                        " lies inside a loop, so its call rule needs one "// &
                        "intent per argument, NAME:in,out,inout,...: in "// &
                        "place of the argument count"
                    return
                end if
                shape%n_calls = shape%n_calls + 1
            case default
                shape%status = LOOP_UNSUPPORTED
                shape%message = "reverse mode: unsupported statement inside "// &
                    "a loop (line "//itoa(p%stmts(i)%line)//")"
                return
            end select
        end do

        ! A carried variable the whole body is linear in needs no tape: every
        ! partial with respect to it is built from loop-invariant values, so the
        ! adjoint coefficient is the same whatever the variable held. This is
        ! what lets a linear recurrence collapse to a constant-coefficient
        ! update instead of a taped backward sweep.
        do i = 1, shape%n_carried
            if (.not. present(active)) exit
            if (body_linear_in(p, shape, trim(shape%carried(i)), active)) then
                call add_name(shape%linear, shape%n_linear, trim(shape%carried(i)))
            end if
        end do

        if (shape%n_carried > 0 .and. shape%n_headers > 1) then
            shape%status = LOOP_UNSUPPORTED
            shape%message = "reverse mode: a loop-carried recurrence inside a "// &
                "nest would need one tape per level; not supported yet"
            return
        end if

        if ((shape%n_carried > 0 .or. shape%n_calls > 0) .and. &
            any(p%stmts(shape%header_stmt(1:shape%n_headers))%step /= 0)) then
            shape%status = LOOP_UNSUPPORTED
            shape%message = "reverse mode: a loop with a recurrence or a call "// &
                "must have unit stride, so that the reverse loop visits the "// &
                "iterations backwards (line "//itoa(p%stmts(first)%line)//")"
            return
        end if

        ! A reverse loop that runs backwards stores integer state per
        ! iteration under a single-level index.
        if (shape%n_calls > 0 .and. shape%n_passive > 0 .and. &
            shape%n_headers > 1) then
            shape%status = LOOP_UNSUPPORTED
            shape%message = "reverse mode: integer state carried across the "// &
                "iterations of a loop nest with calls (line "// &
                itoa(p%stmts(first)%line)//") is not supported"
            return
        end if

        if (shape%n_accumulators == 0 .and. shape%n_elements == 0 .and. &
            shape%n_carried == 0 .and. shape%n_passive == 0 .and. &
            shape%n_calls == 0 .and. shape%n_children == 0) then
            shape%status = LOOP_UNSUPPORTED
            shape%message = "reverse mode: this loop accumulates nothing, "// &
                "writes no array element, and carries nothing across "// &
                "iterations, so its results do not leave the body"
            return
        end if

        shape%status = LOOP_OK
    end subroutine analyse_loop

    logical function body_linear_in(p, shape, name, active) result(yes)
        !! Whether every statement in the loop body is linear in `name`, with
        !! every coefficient built purely from inactive values.
        !!
        !! Linearity alone is not enough to drop the tape. `u = u*exp(a(i))` is
        !! linear in `u`, but the partial with respect to `a(i)` is `u*exp(a(i))`
        !! and needs `u` as it stood in that iteration. Only when the multiplying
        !! factor is inactive - a constant, a loop-invariant inactive scalar like
        !! a step size - does no partial anywhere reference the carried value,
        !! and only then is the tape genuinely dead. Getting this wrong produces
        !! a gradient that is quietly wrong rather than a compile error, so the
        !! test is on the strict side.
        !!
        !! Linear here means each occurrence of `name`, or of anything derived
        !! from it, appears only in additions, subtractions, negations, and
        !! products or quotients whose *other* operand does not depend on
        !! `name`. Under that condition every partial derivative with respect to
        !! `name` is built from values independent of `name`, so the reverse
        !! sweep never needs its value.
        !!
        !! Conservative by construction: a call, a power, or a product of two
        !! dependent operands makes the answer no. Being wrong in that direction
        !! costs a tape; being wrong in the other direction costs a wrong
        !! gradient.
        type(fad_proc_t), intent(in) :: p
        type(loop_shape_t), intent(in) :: shape
        character(len=*), intent(in) :: name
        logical, intent(in) :: active(:)
        character(len=64) :: tainted(64)
        integer :: n_tainted, i, k
        logical :: changed
        character(len=:), allocatable :: lhs

        n_tainted = 1
        tainted(1) = name

        ! Everything in the body derived from `name`.
        changed = .true.
        do while (changed)
            changed = .false.
            do k = shape%first + 1, shape%last - 1
                if (p%stmts(k)%kind /= FAD_ASSIGN) cycle
                lhs = target_base(p%stmts(k)%target)
                if (is_known(tainted, n_tainted, lhs)) cycle
                do i = 1, n_tainted
                    if (reads_name(p, p%stmts(k)%value, trim(tainted(i)))) then
                        call add_name(tainted, n_tainted, lhs)
                        changed = .true.
                        exit
                    end if
                end do
            end do
        end do

        yes = .true.
        do k = shape%first + 1, shape%last - 1
            if (p%stmts(k)%kind /= FAD_ASSIGN) cycle
            if (.not. expr_linear(p, p%stmts(k)%value, tainted, n_tainted, &
                active)) then
                yes = .false.
                return
            end if
        end do
    end function body_linear_in

    recursive logical function expr_linear(p, idx, tainted, n_tainted, active) &
            result(yes)
        !! Whether an expression is linear in the tainted set.
        type(fad_proc_t), intent(in) :: p
        integer, intent(in) :: idx, n_tainted
        character(len=64), intent(in) :: tainted(:)
        logical, intent(in) :: active(:)
        logical :: l_dep, r_dep

        yes = .true.
        if (idx <= 0 .or. idx > p%n_exprs) return
        if (.not. depends(p, idx, tainted, n_tainted)) return

        select case (p%exprs(idx)%kind)
        case (FAD_VAR, FAD_INDEX)
            return
        case (FAD_UNOP)
            yes = expr_linear(p, p%exprs(idx)%args(1), tainted, n_tainted, active)
        case (FAD_BINOP)
            l_dep = depends(p, p%exprs(idx)%args(1), tainted, n_tainted)
            r_dep = depends(p, p%exprs(idx)%args(2), tainted, n_tainted)
            select case (trim(p%exprs(idx)%text))
            case ("+", "-")
                yes = expr_linear(p, p%exprs(idx)%args(1), tainted, n_tainted, active) &
                    .and. expr_linear(p, p%exprs(idx)%args(2), tainted, n_tainted, active)
            case ("*")
                ! A product is linear only if one side is independent.
                if (l_dep .and. r_dep) then
                    yes = .false.
                else if (l_dep) then
                    yes = expr_linear(p, p%exprs(idx)%args(1), tainted, &
                        n_tainted, active) .and. &
                        .not. reads_active(p, p%exprs(idx)%args(2), active)
                else
                    yes = expr_linear(p, p%exprs(idx)%args(2), tainted, &
                        n_tainted, active) .and. &
                        .not. reads_active(p, p%exprs(idx)%args(1), active)
                end if
            case ("/")
                ! Dividing by something dependent is not linear.
                if (r_dep) then
                    yes = .false.
                else
                    yes = expr_linear(p, p%exprs(idx)%args(1), tainted, &
                        n_tainted, active) .and. &
                        .not. reads_active(p, p%exprs(idx)%args(2), active)
                end if
            case default
                yes = .false.
            end select
        case default
            yes = .false.
        end select
    end function expr_linear

    recursive logical function reads_active(p, idx, active) result(yes)
        !! Whether an expression reads any active variable.
        !!
        !! An adjoint coefficient built only from inactive values is the same
        !! in every iteration as far as differentiation is concerned, so it can
        !! be rebuilt in the reverse sweep from data that is still live.
        type(fad_proc_t), intent(in) :: p
        integer, intent(in) :: idx
        logical, intent(in) :: active(:)
        integer :: i, di

        yes = .false.
        if (idx <= 0 .or. idx > p%n_exprs) return
        select case (p%exprs(idx)%kind)
        case (FAD_VAR, FAD_INDEX)
            block
                character(len=:), allocatable :: base
                integer :: par
                base = trim(p%exprs(idx)%text)
                par = index(base, "(")
                if (par > 0) base = base(:par - 1)
                di = p%decl_index(base)
                if (di > 0) then
                    if (di <= size(active)) yes = active(di)
                else
                    ! An unresolvable name is treated as active: dropping the
                    ! tape on a guess is the one failure mode that is silent.
                    yes = .true.
                end if
            end block
            if (yes) return
        end select
        if (allocated(p%exprs(idx)%args)) then
            do i = 1, size(p%exprs(idx)%args)
                if (reads_active(p, p%exprs(idx)%args(i), active)) then
                    yes = .true.
                    return
                end if
            end do
        end if
    end function reads_active

    recursive logical function depends(p, idx, tainted, n_tainted) result(yes)
        !! Whether an expression reads anything in the tainted set.
        type(fad_proc_t), intent(in) :: p
        integer, intent(in) :: idx, n_tainted
        character(len=64), intent(in) :: tainted(:)
        integer :: i

        yes = .false.
        if (idx <= 0 .or. idx > p%n_exprs) return
        do i = 1, n_tainted
            if (reads_name(p, idx, trim(tainted(i)))) then
                yes = .true.
                return
            end if
        end do
    end function depends

    logical function is_loop_carried(p, first, last, stmt, target) result(yes)
        !! Whether a variable assigned at `stmt` carries a value across
        !! iterations.
        !!
        !! The test is on the **first** event in the body that involves the
        !! variable. If that is a read, the value read came from the previous
        !! iteration and the variable is carried. If it is an assignment whose
        !! own right-hand side does not read it, the variable starts fresh each
        !! iteration and is not carried, however many times it is read after
        !! that.
        !!
        !! Reading the variable it assigns, `u = f(u)`, is the obvious carried
        !! case, but only when nothing earlier in the body assigned it:
        !!
        !!     value = sin(x)          ! starts fresh
        !!     value = value + w       ! reads this iteration's value
        !!
        !! is not a recurrence. Treating it as one taped a variable that needed
        !! no tape and then refused the loop outright.
        !!
        !! The other case is the variable being **read earlier in the body than
        !! it is assigned** - which means the read sees the previous iteration's
        !! value:
        !!
        !!     do i = 1, n
        !!         a = g(h)          ! reads last iteration's h
        !!         h = f(a)          ! assigns this iteration's h
        !!     end do
        !!
        !! Missing the second case is not a refusal, it is a wrong gradient:
        !! the reverse sweep would recompute `h` from loop-invariant data and
        !! silently use the wrong iteration's value. Found on the LSTM kernel
        !! from the Enzyme benchmark suite, where `hidden` has exactly this
        !! shape.
        !!
        !! Inside a branch a write is conditional: a variable assigned in only
        !! one arm keeps the previous iteration's value whenever the other arm
        !! runs, so a later read makes it carried. A variable assigned in both
        !! arms is defined after the branch whichever arm ran.
        type(fad_proc_t), intent(in) :: p
        integer, intent(in) :: first, last, stmt
        character(len=*), intent(in) :: target
        integer :: k, event

        associate (unused => stmt)
        end associate
        call first_event(p, first + 1, last - 1, target, event, k)
        select case (event)
        case (EVENT_READ)
            yes = .true.
        case (EVENT_PARTIAL)
            ! Defined in some iterations only: what survives the loop is the
            ! last value any iteration wrote.
            yes = .false.
            do k = last + 1, p%n_stmts
                if (stmt_reads(p, k, target)) then
                    yes = .true.
                    return
                end if
            end do
        case default
            yes = .false.
        end select
    end function is_loop_carried

    recursive subroutine first_event(p, lo, hi, name, event, next)
        !! The first thing statements `lo:hi` do to `name`.
        !!
        !! `EVENT_READ` when a read may see a value from before `lo`,
        !! `EVENT_DEFINED` when every path writes it before any read,
        !! `EVENT_PARTIAL` when some paths write it and none reads it first,
        !! `EVENT_NONE` when no statement touches it. `next` is the statement
        !! after the range or after the matching `end if`.
        type(fad_proc_t), intent(in) :: p
        integer, intent(in) :: lo, hi
        character(len=*), intent(in) :: name
        integer, intent(out) :: event, next
        integer :: k, else_at, end_at, e_then, e_else, ignored

        event = EVENT_NONE
        k = lo
        do while (k <= hi)
            select case (p%stmts(k)%kind)
            case (FAD_ASSIGN)
                if (stmt_reads(p, k, name)) then
                    event = EVENT_READ
                    exit
                end if
                if (base_name(p%stmts(k)%target) == name .and. &
                    index(p%stmts(k)%target, "(") == 0) then
                    event = EVENT_DEFINED
                    exit
                end if
                k = k + 1
            case (FAD_DO)
                if (stmt_reads(p, k, name)) then
                    event = EVENT_READ
                    exit
                end if
                end_at = matching_end_do(p, k)
                call first_event(p, k + 1, end_at - 1, name, e_then, ignored)
                if (k == lo .and. end_at == hi) then
                    ! The next level of a perfect nest runs the whole body.
                    event = e_then
                    k = end_at + 1
                    exit
                end if
                ! A child loop may run no iteration at all.
                if (e_then == EVENT_READ) then
                    event = EVENT_READ
                    exit
                end if
                if (e_then /= EVENT_NONE) event = EVENT_PARTIAL
                k = end_at + 1
            case (FAD_IF)
                if (stmt_reads(p, k, name)) then
                    event = EVENT_READ
                    exit
                end if
                call branch_bounds(p, k, else_at, end_at)
                if (else_at > 0) then
                    call first_event(p, k + 1, else_at - 1, name, e_then, ignored)
                    call first_event(p, else_at + 1, end_at - 1, name, e_else, &
                        ignored)
                else
                    call first_event(p, k + 1, end_at - 1, name, e_then, ignored)
                    e_else = EVENT_NONE
                end if
                if (e_then == EVENT_READ .or. e_else == EVENT_READ) then
                    event = EVENT_READ
                    exit
                end if
                if (e_then == EVENT_DEFINED .and. e_else == EVENT_DEFINED) then
                    event = EVENT_DEFINED
                    exit
                end if
                if (e_then /= EVENT_NONE .or. e_else /= EVENT_NONE) then
                    event = EVENT_PARTIAL
                end if
                k = end_at + 1
            case default
                k = k + 1
            end select
        end do
        next = k
    end subroutine first_event

    subroutine branch_bounds(p, at, else_at, end_at)
        !! The `else` and `end if` matching the `if` at statement `at`.
        type(fad_proc_t), intent(in) :: p
        integer, intent(in) :: at
        integer, intent(out) :: else_at, end_at
        integer :: k, depth

        else_at = 0
        end_at = at
        depth = 0
        do k = at, p%n_stmts
            select case (p%stmts(k)%kind)
            case (FAD_IF)
                depth = depth + 1
            case (FAD_ELSE)
                if (depth == 1) else_at = k
            case (FAD_END_IF)
                depth = depth - 1
                if (depth == 0) then
                    end_at = k
                    return
                end if
            end select
        end do
    end subroutine branch_bounds

    logical function stmt_reads(p, k, name) result(yes)
        !! Whether statement `k` reads `name`: in its value or condition, in
        !! a subscript of its target, in loop bounds or in call arguments.
        type(fad_proc_t), intent(in) :: p
        integer, intent(in) :: k
        character(len=*), intent(in) :: name
        integer :: j, par

        yes = .false.
        associate (s => p%stmts(k))
            select case (s%kind)
            case (FAD_ASSIGN, FAD_IF)
                yes = reads_name(p, s%value, name)
                if (yes .or. s%kind == FAD_IF) return
                if (.not. allocated(s%target)) return
                par = index(s%target, "(")
                if (par > 0) yes = mentions_name(s%target(par:), name)
            case (FAD_DO)
                yes = reads_name(p, s%lo, name) .or. reads_name(p, s%hi, name)
                if (s%step > 0) yes = yes .or. reads_name(p, s%step, name)
            case default
                if (allocated(s%call_args)) then
                    do j = 1, size(s%call_args)
                        if (reads_name(p, s%call_args(j), name)) yes = .true.
                    end do
                end if
                if (allocated(s%allocation_args)) then
                    do j = 1, size(s%allocation_args)
                        if (reads_name(p, s%allocation_args(j), name)) yes = .true.
                    end do
                end if
            end select
        end associate
    end function stmt_reads

    logical function mentions_name(text, name) result(yes)
        !! Whether `name` occurs in `text` as a whole identifier.
        character(len=*), intent(in) :: text, name
        integer :: pos, from, after

        yes = .false.
        from = 1
        do
            pos = index(text(from:), name)
            if (pos == 0) return
            pos = from + pos - 1
            after = pos + len(name)
            if (.not. ident_char_at(text, pos - 1) .and. &
                .not. ident_char_at(text, after)) then
                if (pos == 1) then
                    yes = .true.
                    return
                end if
                if (text(pos - 1:pos - 1) /= "%") then
                    yes = .true.
                    return
                end if
            end if
            from = pos + 1
        end do
    end function mentions_name

    logical function ident_char_at(text, pos) result(yes)
        character(len=*), intent(in) :: text
        integer, intent(in) :: pos

        yes = .false.
        if (pos < 1 .or. pos > len(text)) return
        yes = verify(text(pos:pos), &
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") == 0
    end function ident_char_at

    logical function is_passive_type(type_name) result(yes)
        !! Integer and logical values carry no derivative.
        character(len=*), intent(in) :: type_name
        character(len=:), allocatable :: t

        t = adjustl(type_name)
        yes = .false.
        if (len(t) >= 7) yes = t(1:7) == "integer" .or. t(1:7) == "INTEGER" &
            .or. t(1:7) == "logical" .or. t(1:7) == "LOGICAL"
    end function is_passive_type

    logical function overwritten(p, shape, name) result(yes)
        !! Whether the loop body assigns `name` other than by a linear
        !! accumulation.
        type(fad_proc_t), intent(in) :: p
        type(loop_shape_t), intent(in) :: shape
        character(len=*), intent(in) :: name
        integer :: k

        yes = .false.
        do k = shape%first + 1, shape%last - 1
            if (p%stmts(k)%kind /= FAD_ASSIGN) cycle
            if (p%stmts(k)%target /= name) cycle
            if (.not. is_linear_accumulation(p, shape%first, k, name)) then
                yes = .true.
                return
            end if
        end do
    end function overwritten

    integer function matching_end_do(p, at) result(end_at)
        !! The `end do` matching the `do` at statement `at`.
        type(fad_proc_t), intent(in) :: p
        integer, intent(in) :: at
        integer :: k, depth

        end_at = at
        depth = 0
        do k = at, p%n_stmts
            select case (p%stmts(k)%kind)
            case (FAD_DO)
                depth = depth + 1
            case (FAD_END_DO)
                depth = depth - 1
                if (depth == 0) then
                    end_at = k
                    return
                end if
            end select
        end do
    end function matching_end_do

    function itoa(n) result(text)
        integer, intent(in) :: n
        character(len=:), allocatable :: text
        character(len=16) :: buf

        write (buf, '(i0)') n
        text = trim(buf)
    end function itoa

    function base_name(target) result(base)
        !! An assignment target without its subscript.
        character(len=*), intent(in) :: target
        character(len=:), allocatable :: base
        integer :: pos

        pos = index(target, "(")
        if (pos > 0) then
            base = trim(target(1:pos - 1))
        else
            base = trim(target)
        end if
    end function base_name

    logical function is_linear_accumulation(p, first, stmt, target) result(yes)
        !! True when the statement adds to `target` a sum of terms that do not
        !! depend on `target` **at all**, directly or through any temporary
        !! computed earlier in the same iteration.
        !!
        !! The transitive part is not a refinement, it is the whole test. In
        !!
        !!     k1 = f(state)
        !!     state = state + dt*k1
        !!
        !! the added term never mentions `state`, so a syntactic check calls
        !! this a linear accumulation and concludes the accumulator's adjoint is
        !! loop-invariant. It is not: the term depends on `state` through `k1`,
        !! the recurrence is nonlinear, and the reverse sweep must run backwards
        !! over a tape. Getting this wrong produced a gradient that was exactly
        !! reversed on the RK4 kernel from the Enzyme benchmark suite - not a
        !! crash, not a refusal, just the wrong answer.
        type(fad_proc_t), intent(in) :: p
        integer, intent(in) :: first, stmt
        character(len=*), intent(in) :: target
        integer :: terms(64), signs(64), n, i
        logical :: split_ok

        call split_accumulation(p, p%stmts(stmt)%value, target, terms, signs, n, &
            split_ok)
        yes = .false.
        if (.not. split_ok) return
        do i = 1, n
            if (depends_on(p, first, stmt, terms(i), target)) return
        end do
        yes = .true.
    end function is_linear_accumulation

    logical function depends_on(p, first, stmt, expr, target) result(yes)
        !! Whether `expr` reads `target`, or any name assigned earlier in this
        !! loop body that transitively depends on `target`.
        type(fad_proc_t), intent(in) :: p
        integer, intent(in) :: first, stmt, expr
        character(len=*), intent(in) :: target
        character(len=64) :: tainted(64)
        integer :: n_tainted, k, i
        logical :: changed
        character(len=:), allocatable :: lhs

        n_tainted = 1
        tainted(1) = target

        ! Grow the tainted set to a fixed point over the statements that run
        ! before this one in the same iteration.
        changed = .true.
        do while (changed)
            changed = .false.
            do k = first + 1, stmt - 1
                if (p%stmts(k)%kind /= FAD_ASSIGN) cycle
                lhs = target_base(p%stmts(k)%target)
                if (is_known(tainted, n_tainted, lhs)) cycle
                do i = 1, n_tainted
                    if (reads_name(p, p%stmts(k)%value, trim(tainted(i)))) then
                        call add_name(tainted, n_tainted, lhs)
                        changed = .true.
                        exit
                    end if
                end do
            end do
        end do

        yes = .false.
        do i = 1, n_tainted
            if (reads_name(p, expr, trim(tainted(i)))) then
                yes = .true.
                return
            end if
        end do
    end function depends_on

    subroutine split_accumulation(p, root, target, terms, signs, n, ok)
        !! Walk the `+`/`-` spine of an accumulation.
        !!
        !! Returns the terms added to `target` with their signs, and whether the
        !! statement really is a linear accumulation: `target` must appear
        !! exactly once, as a bare variable, with a positive sign, and nowhere
        !! inside any term.
        type(fad_proc_t), intent(in) :: p
        integer, intent(in) :: root
        character(len=*), intent(in) :: target
        integer, intent(out) :: terms(:), signs(:), n
        logical, intent(out) :: ok
        integer :: n_found, i

        n = 0
        n_found = 0
        ok = .false.
        if (root <= 0 .or. root > p%n_exprs) return
        call walk_spine(p, root, target, 1, terms, signs, n, n_found)
        if (n_found /= 1) return
        if (n == 0) return
        do i = 1, n
            if (reads_name(p, terms(i), target)) return
        end do
        ok = .true.
    end subroutine split_accumulation

    recursive subroutine walk_spine(p, idx, target, sign, terms, signs, n, n_found)
        !! Collect additive terms, tracking the sign each inherits.
        type(fad_proc_t), intent(in) :: p
        integer, intent(in) :: idx, sign
        character(len=*), intent(in) :: target
        integer, intent(inout) :: terms(:), signs(:), n, n_found

        if (idx <= 0 .or. idx > p%n_exprs) return

        if (p%exprs(idx)%kind == FAD_BINOP) then
            select case (trim(p%exprs(idx)%text))
            case ("+")
                call walk_spine(p, p%exprs(idx)%args(1), target, sign, terms, &
                    signs, n, n_found)
                call walk_spine(p, p%exprs(idx)%args(2), target, sign, terms, &
                    signs, n, n_found)
                return
            case ("-")
                call walk_spine(p, p%exprs(idx)%args(1), target, sign, terms, &
                    signs, n, n_found)
                call walk_spine(p, p%exprs(idx)%args(2), target, -sign, terms, &
                    signs, n, n_found)
                return
            end select
        end if

        if (p%exprs(idx)%kind == FAD_VAR) then
            if (p%exprs(idx)%text == target) then
                ! The accumulator itself must enter with a positive sign;
                ! `v = -v + e` is not an accumulation.
                if (sign > 0) n_found = n_found + 1
                return
            end if
        end if

        if (n >= size(terms)) return
        n = n + 1
        terms(n) = idx
        signs(n) = sign
    end subroutine walk_spine

    function target_base(target) result(base)
        !! The array name of an element target, without its subscript.
        character(len=*), intent(in) :: target
        character(len=:), allocatable :: base
        base = fad_base_name(target)
    end function target_base

    recursive logical function reads_name(p, idx, name) result(yes)
        !! True when the expression reads `name`.
        type(fad_proc_t), intent(in) :: p
        integer, intent(in) :: idx
        character(len=*), intent(in) :: name
        integer :: i

        yes = .false.
        if (idx <= 0 .or. idx > p%n_exprs) return
        select case (p%exprs(idx)%kind)
        case (FAD_VAR, FAD_INDEX)
            if (p%exprs(idx)%text == name) then
                yes = .true.
                return
            end if
        end select
        do i = 1, size(p%exprs(idx)%args)
            if (reads_name(p, p%exprs(idx)%args(i), name)) then
                yes = .true.
                return
            end if
        end do
    end function reads_name

    subroutine add_name(names, n, name)
        !! Append a name if it is not already present.
        character(len=64), intent(inout) :: names(:)
        integer, intent(inout) :: n
        character(len=*), intent(in) :: name

        if (is_known(names, n, name)) return
        ! The caller sizes these from the body, which bounds the number of
        ! distinct names, so there is always room. Refusing silently is what
        ! this used to do and it produced a derivative that did not compile.
        if (n >= size(names)) error stop "fortad: loop shape array overflow"
        n = n + 1
        names(n) = name
    end subroutine add_name

    logical function is_known(names, n, name) result(yes)
        !! Membership test.
        character(len=64), intent(in) :: names(:)
        integer, intent(in) :: n
        character(len=*), intent(in) :: name
        integer :: i

        yes = .false.
        do i = 1, n
            if (trim(names(i)) == name) then
                yes = .true.
                return
            end if
        end do
    end function is_known

end module fortad_reverse_loop
