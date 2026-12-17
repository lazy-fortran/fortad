module fortad_registry
    !! User-supplied derivative rules.
    !!
    !! fortad knows the derivatives of the Fortran intrinsics. A call to any
    !! other procedure whose body is not in the source needs a rule. A rule can
    !! also replace differentiation through an algorithm, such as the
    !! iterations of a linear solve, by the derivative of the operation.
    !!
    !! A rule states the partial derivative with respect to each argument, as
    !! Fortran text over the placeholders `$1`, `$2`, ... Reverse mode reads the
    !! same rule transposed, so one entry serves both modes.
    !!
    !!     call fad_add_rule("eos_pressure", ["deos_drho($1, $2)", &
    !!                                        "deos_dtemp($1, $2)"])
    !!
    !! The registry substitutes text and does not check the mathematics, so
    !! each rule needs its own derivative test.
    implicit none
    private

    public :: fad_add_rule, fad_clear_rules, registry_has, registry_n_args, &
              registry_partial
    public :: fad_add_call_rule, call_rule_has, call_rule_lines, &
              call_rule_substitute, MAX_RULE_LINES, call_rule_n_args, &
              call_rule_has_intents, call_rule_intent, parse_intents, &
              call_rule_reads_arg

    integer, parameter :: MAX_RULES = 256
    integer, parameter :: MAX_ARGS = 8
    integer, parameter :: NAME_LEN = 64
    integer, parameter :: EXPR_LEN = 512

    type :: rule_t
        character(len=NAME_LEN) :: name = ""
        integer :: n_args = 0
        character(len=EXPR_LEN) :: partials(MAX_ARGS) = ""
    end type rule_t

    integer, parameter :: MAX_RULE_LINES = 8
    !> Actual arguments of a call rule. A sparse solve with a status already
    !> takes eight.
    integer, parameter :: MAX_CALL_ARGS = 16

    type :: call_rule_t
        !! A rule for a subroutine call, given as Fortran statement templates.
        !!
        !! This is how a derivative gets to be the derivative of an *operation*
        !! rather than of the loop that implements it. Differentiating a linear
        !! solve through its iterations is asymptotically worse than one
        !! application of the implicit function theorem, and no analysis fortad
        !! could do would find the better form on its own.
        character(len=NAME_LEN) :: name = ""
        integer :: n_args = 0
        !> `in`, `out` or `inout` per actual argument, like the dummies of an
        !> interface. Blank for a rule registered with a count only.
        character(len=5) :: intents(MAX_CALL_ARGS) = ""
        integer :: n_tangent = 0, n_adjoint = 0
        character(len=EXPR_LEN) :: tangent(MAX_RULE_LINES) = ""
        character(len=EXPR_LEN) :: adjoint(MAX_RULE_LINES) = ""
    end type call_rule_t

    type(rule_t), save :: rules(MAX_RULES)
    integer, save :: n_rules = 0
    type(call_rule_t), save :: call_rules(MAX_RULES)
    integer, save :: n_call_rules = 0

contains

    subroutine fad_add_rule(name, partials, stat)
        !! Register the partial derivatives of `name`.
        !!
        !! `partials(i)` is the derivative with respect to argument `i`, written
        !! as Fortran over `$1`, `$2`, ... A later registration of the same name
        !! replaces the earlier one, so a project can override a default.
        character(len=*), intent(in) :: name
        character(len=*), intent(in) :: partials(:)
        !> 0 on success; nonzero when the rule cannot be stored.
        integer, intent(out), optional :: stat
        integer :: i, slot

        if (present(stat)) stat = 0
        if (size(partials) > MAX_ARGS) then
            if (present(stat)) stat = 1
            return
        end if
        if (len_trim(name) > NAME_LEN) then
            if (present(stat)) stat = 2
            return
        end if
        do i = 1, size(partials)
            if (len_trim(partials(i)) > EXPR_LEN) then
                if (present(stat)) stat = 3
                return
            end if
        end do

        slot = find(name)
        if (slot == 0) then
            if (n_rules >= MAX_RULES) then
                if (present(stat)) stat = 4
                return
            end if
            n_rules = n_rules + 1
            slot = n_rules
        end if

        rules(slot)%name = lower(trim(name))
        rules(slot)%n_args = size(partials)
        rules(slot)%partials = ""
        do i = 1, size(partials)
            rules(slot)%partials(i) = trim(partials(i))
        end do
    end subroutine fad_add_rule

    subroutine fad_add_call_rule(name, n_args, tangent, adjoint, stat, intents)
        !! Register statement templates for a subroutine call.
        !!
        !! Templates are Fortran statements over three placeholder families:
        !!
        !!   `$k`   the k-th actual argument, as written at the call site
        !!   `$kd`  its tangent variable
        !!   `$kb`  its adjoint variable
        !!
        !! For a linear solve `call linsolve(A, b, x)` the tangent rule is
        !! `A x_d = b_d - A_d x` and the adjoint is a transposed solve followed
        !! by a rank-one update - neither of which fortad could derive.
        !!
        !! fortad substitutes text and emits it. It does not parse, check, or
        !! simplify these templates: correctness here is the registrant's.
        !!
        !! `intents`, such as `"in,in,out,inout"`, gives one intent per actual
        !! argument and replaces the count. A call inside a loop needs it.
        !! Then fortad zeroes the adjoint `$kb` of an `out` argument after the
        !! adjoint statements, and an `inout` adjoint receives the adjoint of
        !! the output and must leave that of the input in the same variable.
        !!
        !! `stat` is 1 for too many template lines, 2 for a full registry, 3
        !! for an intent list that is malformed or disagrees with `n_args`,
        !! and 4 when neither is given.
        character(len=*), intent(in) :: name
        integer, intent(in), optional :: n_args
        character(len=*), intent(in) :: tangent(:)
        character(len=*), intent(in) :: adjoint(:)
        integer, intent(out), optional :: stat
        character(len=*), intent(in), optional :: intents
        character(len=5) :: parsed(MAX_CALL_ARGS)
        integer :: i, slot, count
        logical :: ok

        if (present(stat)) stat = 0
        if (size(tangent) > MAX_RULE_LINES .or. size(adjoint) > MAX_RULE_LINES) then
            if (present(stat)) stat = 1
            return
        end if
        parsed = ""
        if (present(intents)) then
            call parse_intents(intents, parsed, count, ok)
            if (.not. ok) then
                if (present(stat)) stat = 3
                return
            end if
            if (present(n_args)) then
                if (n_args /= count) then
                    if (present(stat)) stat = 3
                    return
                end if
            end if
        else if (present(n_args)) then
            count = n_args
        else
            if (present(stat)) stat = 4
            return
        end if

        slot = find_call(name)
        if (slot == 0) then
            if (n_call_rules >= MAX_RULES) then
                if (present(stat)) stat = 2
                return
            end if
            n_call_rules = n_call_rules + 1
            slot = n_call_rules
        end if

        call_rules(slot)%name = lower(trim(name))
        call_rules(slot)%n_args = count
        call_rules(slot)%intents = parsed
        call_rules(slot)%n_tangent = size(tangent)
        call_rules(slot)%n_adjoint = size(adjoint)
        call_rules(slot)%tangent = ""
        call_rules(slot)%adjoint = ""
        do i = 1, size(tangent)
            call_rules(slot)%tangent(i) = trim(tangent(i))
        end do
        do i = 1, size(adjoint)
            call_rules(slot)%adjoint(i) = trim(adjoint(i))
        end do
    end subroutine fad_add_call_rule

    logical function call_rule_has(name) result(yes)
        !! True when a statement rule is registered for `name`.
        character(len=*), intent(in) :: name

        yes = find_call(name) > 0
    end function call_rule_has

    integer function call_rule_lines(name, which) result(n)
        !! Number of template lines: `which` is "tangent" or "adjoint".
        character(len=*), intent(in) :: name, which
        integer :: slot

        n = 0
        slot = find_call(name)
        if (slot == 0) return
        if (which == "tangent") then
            n = call_rules(slot)%n_tangent
        else
            n = call_rules(slot)%n_adjoint
        end if
    end function call_rule_lines

    function call_rule_substitute(name, which, line, args, tangents, adjoints) &
        result(text)
        !! One template line with its placeholders filled in.
        character(len=*), intent(in) :: name, which
        integer, intent(in) :: line
        character(len=*), intent(in) :: args(:), tangents(:), adjoints(:)
        character(len=:), allocatable :: text
        integer :: slot, i

        text = ""
        slot = find_call(name)
        if (slot == 0) return
        if (which == "tangent") then
            if (line < 1 .or. line > call_rules(slot)%n_tangent) return
            text = trim(call_rules(slot)%tangent(line))
        else
            if (line < 1 .or. line > call_rules(slot)%n_adjoint) return
            text = trim(call_rules(slot)%adjoint(line))
        end if

        ! Highest index first so `$1` never matches the start of `$10`, and the
        ! two-character forms before the bare one for the same reason.
        do i = min(size(args), MAX_CALL_ARGS), 1, -1
            text = replace_all(text, "$"//itoa(i)//"d", trim(tangents(i)))
            text = replace_all(text, "$"//itoa(i)//"b", trim(adjoints(i)))
            text = replace_all(text, "$"//itoa(i), trim(args(i)))
        end do
    end function call_rule_substitute

    subroutine parse_intents(text, intents, count, ok)
        !! Split `in,out,inout` into one intent per argument.
        character(len=*), intent(in) :: text
        character(len=5), intent(out) :: intents(:)
        integer, intent(out) :: count
        logical, intent(out) :: ok
        character(len=:), allocatable :: item
        integer :: from, at

        intents = ""
        count = 0
        ok = .false.
        from = 1
        do
            at = index(text(from:), ",")
            if (at == 0) then
                item = lower(trim(adjustl(text(from:))))
            else
                item = lower(trim(adjustl(text(from:from + at - 2))))
            end if
            if (item /= "in" .and. item /= "out" .and. item /= "inout") return
            if (count >= size(intents)) return
            count = count + 1
            intents(count) = item
            if (at == 0) exit
            from = from + at
        end do
        ok = .true.
    end subroutine parse_intents

    integer function call_rule_n_args(name) result(n)
        !! Number of actual arguments a call rule expects, or 0.
        character(len=*), intent(in) :: name
        integer :: slot

        n = 0
        slot = find_call(name)
        if (slot > 0) n = call_rules(slot)%n_args
    end function call_rule_n_args

    logical function call_rule_has_intents(name) result(yes)
        !! Whether the call rule for `name` states an intent per argument.
        character(len=*), intent(in) :: name
        integer :: slot

        yes = .false.
        slot = find_call(name)
        if (slot == 0) return
        yes = len_trim(call_rules(slot)%intents(1)) > 0
    end function call_rule_has_intents

    function call_rule_intent(name, k) result(intent)
        !! `in`, `out`, `inout`, or blank without an intent list.
        character(len=*), intent(in) :: name
        integer, intent(in) :: k
        character(len=:), allocatable :: intent
        integer :: slot

        intent = ""
        slot = find_call(name)
        if (slot == 0 .or. k < 1 .or. k > MAX_CALL_ARGS) return
        intent = trim(call_rules(slot)%intents(k))
    end function call_rule_intent

    logical function call_rule_reads_arg(name, k) result(yes)
        !! Whether the adjoint statements read the value of actual `k`, as
        !! `$k` without a `d` or `b` suffix.
        character(len=*), intent(in) :: name
        integer, intent(in) :: k
        character(len=:), allocatable :: line, key
        integer :: slot, i, pos, from, after

        yes = .false.
        slot = find_call(name)
        if (slot == 0) return
        key = "$"//itoa(k)
        do i = 1, call_rules(slot)%n_adjoint
            line = trim(call_rules(slot)%adjoint(i))
            from = 1
            do
                pos = index(line(from:), key)
                if (pos == 0) exit
                after = from + pos - 1 + len(key)
                if (after > len(line)) then
                    yes = .true.
                    return
                end if
                if (index("0123456789db", line(after:after)) == 0) then
                    yes = .true.
                    return
                end if
                from = after
            end do
        end do
    end function call_rule_reads_arg

    integer function find_call(name) result(slot)
        !! Index of the statement rule for `name`, or 0.
        character(len=*), intent(in) :: name
        integer :: i
        character(len=:), allocatable :: key

        key = lower(trim(name))
        slot = 0
        do i = 1, n_call_rules
            if (trim(call_rules(i)%name) == key) then
                slot = i
                return
            end if
        end do
    end function find_call

    subroutine fad_clear_rules()
        !! Forget every registered rule.
        n_rules = 0
        n_call_rules = 0
    end subroutine fad_clear_rules

    logical function registry_has(name) result(yes)
        !! True when a rule is registered for `name`.
        character(len=*), intent(in) :: name

        yes = find(name) > 0
    end function registry_has

    integer function registry_n_args(name) result(n)
        !! Argument count the registered rule expects, or 0.
        character(len=*), intent(in) :: name
        integer :: slot

        n = 0
        slot = find(name)
        if (slot > 0) n = rules(slot)%n_args
    end function registry_n_args

    function registry_partial(name, which, arg_texts) result(text)
        !! The partial with respect to argument `which`, with `$1`, `$2`, ...
        !! replaced by the caller's actual argument text.
        character(len=*), intent(in) :: name
        integer, intent(in) :: which
        character(len=*), intent(in) :: arg_texts(:)
        character(len=:), allocatable :: text
        integer :: slot, i

        text = ""
        slot = find(name)
        if (slot == 0) return
        if (which < 1 .or. which > rules(slot)%n_args) return

        text = trim(rules(slot)%partials(which))
        ! Substitute from the highest index down, so `$1` does not match the
        ! first character of `$10`.
        do i = min(size(arg_texts), MAX_ARGS), 1, -1
            text = replace_all(text, "$"//itoa(i), "("//trim(arg_texts(i))//")")
        end do
    end function registry_partial

    integer function find(name) result(slot)
        !! Index of the rule for `name`, or 0.
        character(len=*), intent(in) :: name
        integer :: i
        character(len=:), allocatable :: key

        key = lower(trim(name))
        slot = 0
        do i = 1, n_rules
            if (trim(rules(i)%name) == key) then
                slot = i
                return
            end if
        end do
    end function find

    function replace_all(text, needle, replacement) result(out)
        !! Replace every occurrence of `needle`.
        character(len=*), intent(in) :: text, needle, replacement
        character(len=:), allocatable :: out
        integer :: pos, start

        out = ""
        start = 1
        do
            pos = index(text(start:), needle)
            if (pos == 0) exit
            out = out//text(start:start + pos - 2)//replacement
            start = start + pos - 1 + len(needle)
        end do
        out = out//text(start:)
    end function replace_all

    pure function lower(s) result(out)
        !! ASCII lowercase.
        character(len=*), intent(in) :: s
        character(len=len(s)) :: out
        integer :: i, c

        do i = 1, len(s)
            c = iachar(s(i:i))
            if (c >= iachar('A') .and. c <= iachar('Z')) then
                out(i:i) = achar(c + 32)
            else
                out(i:i) = s(i:i)
            end if
        end do
    end function lower

    function itoa(n) result(s)
        !! Integer to trimmed decimal text.
        integer, intent(in) :: n
        character(len=:), allocatable :: s
        character(len=16) :: buf

        write (buf, '(i0)') n
        s = trim(buf)
    end function itoa

end module fortad_registry
