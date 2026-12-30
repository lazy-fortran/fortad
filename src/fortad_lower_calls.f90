module fortad_lower_calls
    !! What a call calls: the specific of a generic name, the procedure behind a
    !! binding, and the target of a procedure pointer. A call whose target can
    !! change while the program runs is refused, but for the choice between two
    !! targets in the arms of one IF.
    use fortad_registry, only: call_rule_has
    use fortad_syntax, only: refuse, line_of, text_of_token, text_of_tokens, &
        name_of_symbol, procedure_name, child, children, base_of, symbol_named, is_global, &
        is_polymorphic, itoa, same_name, parent, is_inside, &
        procedure_around, is_real8, unit_of
    use fortran_tokens, only: token
    use rule_numbers, only: r_allocate_stmt, r_block, r_call_stmt, &
        r_deallocate_stmt, r_do_construct, r_else_stmt, r_execution_part, &
        r_if_construct, r_if_stmt, r_if_then_stmt, r_nullify_stmt, &
        r_pointer_assignment_stmt, r_select_type_construct
    use symbols, only: a_assumed, intent_in, s_binding, s_function, s_generic, &
        s_subroutine, s_type, scope, symbol, symbols_used, types
    use tree, only: child_of_kind, e_call, e_element, e_intrinsic, e_literal, &
        e_member, e_name, e_named, e_part, e_unary, node, nodes
    implicit none
    private

    public :: called_name, passed_procedure, is_procedure_pointer, tagged_pointer, &
        binding_t, find_binding, is_bound_call, flow_t, flow_of_if, flow_of_call, &
        check_pointer_assignment, check_associated_guard, check_direct_calls, &
        first_global, dummy_of

    type :: binding_t
        !! A call through an object.
        integer :: procedure = 0                      !! symbol of the implementation
        integer :: receiver = 0                       !! node of the object
        integer :: pass = 0                           !! the dummy that gets it, 0: none
        logical :: has_named_pass = .false.
        integer :: runtime_type = 0                   !! symbol, if the object is CLASS
        character(len=:), allocatable :: name         !! for messages
    end type binding_t

    type :: flow_t
        !! A procedure pointer that both arms of one IF set.
        integer :: pointer = 0                        !! symbol, 0: no such flow
        integer :: construct = 0
        integer :: target(2) = 0                      !! symbols of the procedures
    end type flow_t

contains

    logical function is_procedure_pointer(s) result(yes)
        integer, intent(in) :: s

        yes = .false.
        if (s > 0) yes = symbol(s)%is_procedure .and. symbol(s)%is_pointer
    end function is_procedure_pointer

    function called_name(n) result(name)
        !! Of a call that does not go through an object.
        integer, intent(in) :: n
        character(len=:), allocatable :: name
        integer :: s, target

        s = node(n)%symbol
        name = text_of_token(node(node(n)%child)%token)
        if (node(n)%kind /= e_call .or. s <= 0) return
        if (is_procedure_pointer(s)) then
            target = target_before(s, n)
            if (target == 0) call refuse("unsupported procedure-pointer callback "// &
                "call '"//name//"' at line "//itoa(line_of(n))//": target flow "// &
                "is unresolved; require one preceding unconditional same-scope "// &
                "direct assignment")
            s = target
        end if
        if (symbol(s)%kind == s_function .or. symbol(s)%kind == s_subroutine) &
            name = procedure_name(s)
    end function called_name

    ! Procedure pointers

    logical function sets_pointer(n, p) result(yes)
        !! Whether this statement is p => ... or nullify (p).
        integer, intent(in) :: n, p

        yes = .false.
        if (node(n)%kind /= r_pointer_assignment_stmt .and. &
            node(n)%kind /= r_nullify_stmt) return
        yes = node(base_of(node(n)%child))%symbol == p
    end function sets_pointer

    integer function target_of(n) result(s)
        !! The procedure that p => ... names, 0 if it is none of this file.
        integer, intent(in) :: n

        s = 0
        if (node(n)%kind /= r_pointer_assignment_stmt) return
        if (node(child(n, 2))%kind /= e_name) return
        s = node(child(n, 2))%symbol
        if (s <= 0) return
        if (symbol(s)%kind /= s_function .and. symbol(s)%kind /= s_subroutine) s = 0
    end function target_of

    logical function is_null(n) result(yes)
        !! Whether p => null().
        integer, intent(in) :: n

        yes = .false.
        if (node(n)%kind /= r_pointer_assignment_stmt) return
        if (node(child(n, 2))%kind == e_intrinsic) &
            yes = same_name(text_of_token(node(node(child(n, 2))%child)%token), "null")
    end function is_null

    logical function is_unconditional(n) result(yes)
        integer, intent(in) :: n

        yes = node(parent(n))%kind == r_execution_part
    end function is_unconditional

    integer function setting_before(p, n) result(at)
        !! The unconditional assignment that decides what p is at node n.
        integer, intent(in) :: p, n
        integer :: i, unit

        at = 0
        unit = procedure_around(n)
        do i = 1, nodes
            if (node(i)%kind /= r_pointer_assignment_stmt .and. &
                node(i)%kind /= r_nullify_stmt) cycle
            if (.not. sets_pointer(i, p)) cycle
            if (procedure_around(i) /= unit) cycle
            if (.not. is_unconditional(i)) then
                at = 0
                return
            end if
            if (node(i)%token < node(n)%token) at = i
        end do
    end function setting_before

    integer function target_before(p, n) result(s)
        integer, intent(in) :: p, n
        integer :: at

        s = 0
        at = setting_before(p, n)
        if (at > 0) s = target_of(at)
    end function target_before

    integer function settings_of(p, unit) result(count)
        integer, intent(in) :: p, unit
        integer :: i

        count = 0
        do i = 1, nodes
            if (.not. sets_pointer(i, p)) cycle
            if (procedure_around(i) == unit) count = count + 1
        end do
    end function settings_of

    logical function is_passed(p, unit) result(yes)
        !! Whether p is an argument of a call. The call then says what is wrong.
        integer, intent(in) :: p, unit
        integer :: i, at

        yes = .false.
        do i = 1, nodes
            if (node(i)%kind /= e_name .or. node(i)%symbol /= p) cycle
            if (procedure_around(i) /= unit) cycle
            at = parent(i)
            if (node(at)%kind == e_named) at = parent(at)
            if (node(at)%kind /= e_call) cycle
            yes = node(at)%child /= i
            if (yes) return
        end do
    end function is_passed

    subroutine check_pointer_assignment(n)
        !! A resolved assignment leaves nothing behind in the IR.
        integer, intent(in) :: n
        integer :: p
        character(len=:), allocatable :: start

        p = node(base_of(node(n)%child))%symbol
        if (node(n)%kind == r_nullify_stmt) call refuse("unsupported NULLIFY at "// &
            "line "//itoa(line_of(n))//": callback target flow is not tracked")
        if (.not. is_procedure_pointer(p)) call refuse("unsupported pointer "// &
            "association at line "//itoa(line_of(n))//": storage identity is not "// &
            "tracked")
        if (target_of(n) > 0 .and. is_unconditional(n)) return
        if (is_passed(p, procedure_around(n))) return
        start = "unsupported procedure-pointer callback assignment at line "// &
            itoa(line_of(n))
        if (is_null(n)) call refuse(start// &
            ": NULL() callback targets are not differentiated")
        call refuse(start//": target flow is unresolved")
    end subroutine check_pointer_assignment

    logical function tagged_pointer(n) result(yes)
        !! Whether this calls a pointer that an IF has set.
        integer, intent(in) :: n
        type(flow_t) :: flow

        flow = flow_of_call(n)
        yes = flow%pointer > 0
    end function tagged_pointer

    function flow_of_call(n) result(flow)
        integer, intent(in) :: n
        type(flow_t) :: flow
        integer :: i

        if (node(n)%kind /= e_call) return
        if (.not. is_procedure_pointer(node(n)%symbol)) return
        do i = 1, nodes
            if (.not. sets_pointer(i, node(n)%symbol)) cycle
            if (procedure_around(i) /= procedure_around(n)) cycle
            if (is_unconditional(i)) cycle
            flow = flow_of_if(outer_if(i))
            return
        end do
    end function flow_of_call

    integer function outer_if(n) result(construct)
        !! The outermost IF around a node, 0 if a loop or another construct is
        !! outside of it.
        integer, intent(in) :: n
        integer :: at

        construct = 0
        at = parent(n)
        do while (at > 0)
            if (node(at)%kind == r_execution_part) return
            if (node(at)%kind /= r_block) construct = at
            at = parent(at)
        end do
    end function outer_if

    function flow_of_if(n) result(flow)
        !! The pointer that both arms of this IF set. Refuses what is only nearly
        !! this form.
        integer, intent(in) :: n
        type(flow_t) :: flow
        integer :: i, p, unit, arm, blocks(2), parts
        integer, allocatable :: list(:)

        p = 0
        if (n == 0) return
        unit = procedure_around(n)
        do i = 1, nodes
            if (node(i)%kind /= r_pointer_assignment_stmt .and. &
                node(i)%kind /= r_nullify_stmt) cycle
            if (.not. is_inside(i, n)) cycle
            p = node(base_of(node(i)%child))%symbol
            if (is_procedure_pointer(p)) exit
            p = 0
        end do
        if (p == 0) return
        if (is_passed(p, unit)) return

        if (node(n)%kind == r_do_construct) &
            call refuse_flow(n, "loops are not supported")
        if (node(n)%kind /= r_if_construct .and. node(n)%kind /= r_if_stmt) &
            call refuse_flow(n, "target flow is unresolved")
        blocks = 0
        parts = 0
        if (node(n)%kind == r_if_construct) then
            list = children(n)
            do i = 1, size(list)
                if (node(list(i))%kind == r_block) then
                    parts = parts + 1
                    if (parts <= 2) blocks(parts) = list(i)
                end if
            end do
        end if
        do i = 1, nodes
            if (.not. sets_pointer(i, p)) cycle
            if (procedure_around(i) /= unit) cycle
            if (is_inside(i, n) .and. .not. any(blocks == parent(i)) .and. &
                parts > 0) &
                call refuse_flow(n, "nested branches are not supported")
        end do
        if (parts /= 2 .or. child_of_kind(n, r_else_stmt) == 0) call refuse_flow(n, &
            "both direct IF arms are required; target flow is unresolved")
        do arm = 1, 2
            if (count_settings(p, blocks(arm)) == 0) call refuse_flow(n, &
                "both direct IF arms are required; target flow is unresolved")
        end do
        do i = 1, nodes
            if (.not. sets_pointer(i, p)) cycle
            if (procedure_around(i) /= unit) cycle
            if (node(i)%kind == r_nullify_stmt) &
                call refuse_flow(n, "NULLIFY is not supported")
        end do
        if (settings_of(p, unit) /= 2) call refuse_flow(n, &
            "reassignment or a missing arm is unresolved")
        do arm = 1, 2
            do i = 1, nodes
                if (.not. sets_pointer(i, p)) cycle
                if (parent(i) /= blocks(arm)) cycle
                if (is_null(i)) call refuse_flow(n, "NULL() targets are not supported")
                if (is_generic_target(i)) &
                    call refuse_flow(n, "generic targets are not supported")
                flow%target(arm) = target_of(i)
            end do
        end do
        do arm = 1, 2
            if (flow%target(arm) == 0) call refuse_flow(n, "target flow is unresolved")
            if (size(children(blocks(arm))) /= 1) call refuse_flow(n, &
                trim(merge("THEN", "ELSE", arm == 1))// &
                " arm must contain one direct pointer assignment")
        end do
        if (.not. (is_plain_real8(flow%target(1)) .and. &
            is_plain_real8(flow%target(2)))) call refuse_flow(n, &
            "target signatures are incompatible; callback targets require scalar "// &
            "REAL(8) functions")
        flow%pointer = p
        flow%construct = n
    end function flow_of_if

    integer function count_settings(p, block) result(count)
        integer, intent(in) :: p, block
        integer :: i

        count = 0
        do i = 1, nodes
            if (.not. sets_pointer(i, p)) cycle
            if (parent(i) == block) count = count + 1
        end do
    end function count_settings

    logical function is_generic_target(n) result(yes)
        !! A generic name may be the name of one of its procedures too.
        integer, intent(in) :: n
        integer :: s

        yes = .false.
        if (node(n)%kind /= r_pointer_assignment_stmt) return
        if (node(child(n, 2))%kind /= e_name) return
        s = node(child(n, 2))%symbol
        if (s > 0) yes = symbol(s)%kind == s_generic
    end function is_generic_target

    subroutine refuse_flow(n, reason)
        integer, intent(in) :: n
        character(len=*), intent(in) :: reason

        call refuse("unsupported branch-merged procedure-pointer callback flow at "// &
            "line "//itoa(line_of(n))//": "//reason)
    end subroutine refuse_flow

    logical function is_plain_real8(s) result(yes)
        !! A subroutine or a function of scalar REAL(8) alone.
        integer, intent(in) :: s
        integer :: i, d

        yes = .false.
        if (symbol(s)%kind == s_function) then
            if (.not. is_real8(symbol(s)%type, symbol(s)%rank)) return
        end if
        do i = 1, symbol(s)%arguments
            d = dummy_of(s, i)
            if (d == 0) return
            if (.not. is_real8(symbol(d)%type, symbol(d)%rank)) return
            if (symbol(d)%is_optional .or. symbol(d)%is_value) return
        end do
        yes = .true.
    end function is_plain_real8

    integer function dummy_of(s, number) result(d)
        !! The dummy argument with this number of a procedure.
        integer, intent(in) :: s, number

        do d = 1, symbols_used
            if (symbol(d)%scope == symbol(s)%inner .and. &
                symbol(d)%argument == number) return
        end do
        d = 0
    end function dummy_of

    ! Procedures as arguments

    subroutine passed_procedure(n, formal, target)
        !! The dummy procedure of a call and what it stands for.
        integer, intent(in) :: n
        character(len=:), allocatable, intent(out) :: formal, target
        integer :: s, i, d, actual, count, value, p
        character(len=:), allocatable :: reason

        formal = ""
        target = ""
        if (node(n)%kind /= e_call) return
        s = node(n)%symbol
        if (is_procedure_pointer(s)) s = target_before(s, n)
        if (s <= 0) return
        if (unit_of(s) == 0) return
        if (call_rule_has(name_of_symbol(s))) return
        count = 0
        do i = 1, symbol(s)%arguments
            d = dummy_of(s, i)
            if (d == 0) cycle
            if (.not. symbol(d)%is_procedure) cycle
            if (first_global(unit_of(s)) > 0) call refuse_passed(n, &
                "callee reads active global mutable state")
            count = count + 1
            if (count > 1) call refuse_passed(n, &
                "more than one procedure callback is outside this bounded slice")
            formal = name_of_symbol(d)
            actual = actual_for(n, d)
            if (actual == 0) then
                if (.not. has_guard(unit_of(s), d)) call refuse_passed(n, &
                    "omitted optional callback requires one present(callback) "// &
                    "guard without an ELSE branch")
                cycle
            end if
            if (node(actual)%kind /= e_name) call refuse_passed(n, &
                "callback actual is not a resolved same-file function")
            value = node(actual)%symbol
            if (is_procedure_pointer(value)) then
                p = value
                value = passed_target(n, p)
            end if
            if (unit_of(value) == 0) call refuse_passed(n, &
                "procedure-pointer callback target is unresolved or dynamic")
            if (.not. is_scalar_function(value)) call refuse_passed(n, &
                "callback target signature must be exactly scalar REAL(8) "// &
                "function(REAL(8), intent(in))")
            reason = state_of(value)
            if (len(reason) > 0) call refuse_passed(n, reason)
            target = procedure_name(value)
        end do
    end subroutine passed_procedure

    integer function passed_target(n, p) result(s)
        !! What a pointer is that is passed on.
        integer, intent(in) :: n, p
        integer :: i, unit

        s = 0
        unit = procedure_around(n)
        if (settings_of(p, unit) > 1) call refuse_passed(n, &
            "procedure-pointer callback target is reassigned")
        do i = 1, nodes
            if (.not. sets_pointer(i, p)) cycle
            if (procedure_around(i) /= unit) cycle
            if (.not. is_unconditional(i)) call refuse_passed(n, &
                "procedure-pointer callback target depends on a branch or loop")
            if (is_null(i)) call refuse_passed(n, &
                "NULL() procedure-pointer callback targets are not differentiated")
            if (is_generic_target(i)) call refuse_passed(n, &
                "procedure-pointer callback target is generic or ambiguous")
            s = target_of(i)
            if (s == 0) call refuse_passed(n, &
                "procedure-pointer callback target is aliased or unresolved")
        end do
        if (s == 0) call refuse_passed(n, &
            "procedure-pointer callback target is unresolved or dynamic")
    end function passed_target

    integer function actual_for(n, d) result(actual)
        !! The argument of a call for this dummy, 0 if it is left out.
        integer, intent(in) :: n, d
        integer :: number

        number = 0
        actual = child(n, 2)
        do while (actual > 0)
            number = number + 1
            if (node(actual)%kind == e_named) then
                if (token(node(actual)%token)%value == symbol(d)%name) then
                    actual = node(actual)%child
                    return
                end if
            else if (number == symbol(d)%argument) then
                return
            end if
            actual = node(actual)%next
        end do
    end function actual_for

    logical function is_scalar_function(s) result(yes)
        integer, intent(in) :: s

        yes = symbol(s)%kind == s_function .and. symbol(s)%arguments == 1
        if (yes) yes = is_plain_real8(s)
        if (yes) yes = symbol(dummy_of(s, 1))%intent == intent_in
    end function is_scalar_function

    logical function has_guard(unit, d) result(yes)
        !! Whether all calls of the dummy stand in one IF (present(d)) without an
        !! ELSE. The inliner can then leave this IF out.
        integer, intent(in) :: unit, d
        integer :: i, guard, condition

        yes = .false.
        guard = 0
        do i = 1, nodes
            if (node(i)%kind /= e_name .or. node(i)%symbol /= d) cycle
            if (.not. is_inside(i, unit)) cycle
            condition = parent(i)
            if (node(condition)%kind /= e_intrinsic) cycle
            if (.not. same_name(text_of_token(node(node(condition)%child)%token), &
                "present")) cycle
            if (guard > 0) return
            if (node(parent(condition))%kind == r_if_then_stmt) then
                guard = parent(parent(condition))
                if (size(children(guard)) /= 3) return
            else if (node(parent(condition))%kind == r_if_stmt) then
                guard = parent(condition)
            else
                return
            end if
        end do
        if (guard == 0) return
        do i = 1, nodes
            if (node(i)%kind /= e_name .or. node(i)%symbol /= d) cycle
            if (.not. is_inside(i, unit)) cycle
            if (.not. is_inside(i, guard)) return
            if (node(parent(i))%kind == e_call) yes = .true.
        end do
    end function has_guard

    function state_of(s) result(reason)
        !! What keeps a callback target from being copied into the caller.
        integer, intent(in) :: s
        character(len=:), allocatable :: reason
        integer :: unit, i

        reason = ""
        unit = unit_of(s)
        if (first_global(unit) > 0) then
            reason = "callback target reads active global mutable state"
            return
        end if
        do i = 1, nodes
            select case (node(i)%kind)
            case (r_allocate_stmt, r_deallocate_stmt, r_pointer_assignment_stmt)
                if (.not. is_inside(i, unit)) cycle
                reason = "callback target changes ownership or pointer association"
                return
            end select
        end do
    end function state_of

    integer function first_global(unit) result(n)
        !! The first name in a procedure of a variable that outlives the call.
        integer, intent(in) :: unit

        do n = 1, nodes
            if (node(n)%kind /= e_name) cycle
            if (.not. is_global(node(n)%symbol)) cycle
            if (is_inside(n, unit)) return
        end do
        n = 0
    end function first_global

    subroutine refuse_passed(n, reason)
        integer, intent(in) :: n
        character(len=*), intent(in) :: reason

        call refuse("unsupported passed-procedure callback at line "// &
            itoa(line_of(n))//": "//reason)
    end subroutine refuse_passed

    subroutine check_associated_guard(n)
        !! IF (associated(p)) with a pointer that has one known target.
        integer, intent(in) :: n
        integer :: p, unit, at, s
        character(len=:), allocatable :: reason

        unit = procedure_around(n)
        p = node(child(n, 2))%symbol
        if (size(children(n)) /= 2) call refuse_guard(n, &
            "ASSOCIATED guard requires exactly one argument")
        if (is_global(p)) call refuse_guard(n, &
            "procedure pointer refers to global mutable state")
        if (settings_of(p, unit) > 1) call refuse_guard(n, &
            "procedure pointer is reassigned")
        do at = 1, nodes
            if (.not. sets_pointer(at, p)) cycle
            if (procedure_around(at) /= unit) cycle
            if (.not. is_unconditional(at)) call refuse_guard(n, &
                "procedure-pointer state depends on control flow")
            if (is_null(at)) call refuse_guard(n, &
                "NULL() procedure-pointer targets are not differentiated")
        end do
        s = target_before(p, n)
        if (s == 0) call refuse_guard(n, "procedure-pointer target is unresolved")
        if (.not. is_scalar_function(s)) call refuse_guard(n, &
            "target must be a scalar REAL(8) function with one REAL(8), "// &
            "INTENT(IN) argument")
        reason = state_of(s)
        if (len(reason) > 0) call refuse_guard(n, reason)
    end subroutine check_associated_guard

    subroutine refuse_guard(n, reason)
        integer, intent(in) :: n
        character(len=*), intent(in) :: reason

        call refuse("unsupported procedure-pointer ASSOCIATED guard at line "// &
            itoa(line_of(n))//": "//reason)
    end subroutine refuse_guard

    ! Calls through an object

    logical function is_bound_call(n) result(yes)
        integer, intent(in) :: n

        yes = .false.
        if (node(n)%kind /= e_call) return
        yes = node(node(n)%child)%kind == e_member
    end function is_bound_call

    function find_binding(n) result(b)
        !! The implementation of object%name(...) if there is only one.
        integer, intent(in) :: n
        type(binding_t) :: b
        integer :: member, base, s, t, bound

        member = node(n)%child
        b%receiver = node(member)%child
        b%name = text_of_token(node(child(member, 2))%token)
        s = node(n)%symbol
        if (s <= 0) call refuse_bound(b, "no type-bound binding")
        if (symbol(s)%kind /= s_binding) call refuse_bound(b, &
            "procedure components are unsupported")
        if (node(member)%symbol > 0) then
            if (symbol(node(member)%symbol)%kind == s_generic) &
                call check_generic(n, b)
        end if

        t = 0
        base = node(b%receiver)%symbol
        select case (node(b%receiver)%kind)
        case (e_name)
            if (symbol(base)%rank /= 0) &
                call refuse_bound(b, "array receivers are unsupported")
            if (symbol(base)%is_allocatable) &
                call refuse_bound(b, "allocatable receivers are unsupported")
            t = symbol(base)%type
        case (e_element)
            call check_element(b)
            t = node(b%receiver)%type
        case (e_member)
            b%name = text_of_tokens(node(base_of(n))%token, &
                node(child(member, 2))%token + 1)
            call check_component_receiver(n, b)
            t = node(b%receiver)%type
        case (e_part)
            call refuse_bound(b, "array sections are unsupported")
        case default
            call refuse_bound(b, "only a simple concrete receiver is supported")
        end select

        bound = s
        if (is_polymorphic(t)) then
            if (symbol(s)%is_deferred .or. is_overridden(s, types(t)%symbol)) &
                b%runtime_type = only_runtime_type(b, types(t)%symbol)
            if (b%runtime_type > 0) &
                bound = binding_in(b%runtime_type, symbol(s)%name)
        end if
        if (symbol(bound)%is_deferred) &
            call refuse_bound(b, "deferred bindings are unsupported")
        b%procedure = implementation(bound)
        if (b%procedure == 0) call refuse_bound(b, "the binding implementation is "// &
            "not a same-file procedure")
        if (symbol(bound)%has_no_pass) return
        b%pass = 1
        b%has_named_pass = symbol(bound)%pass /= 0
        if (b%has_named_pass) b%pass = symbol(symbol_named(symbol(bound)%pass, &
            symbol(b%procedure)%inner))%argument
    end function find_binding

    subroutine check_generic(n, b)
        !! Generic bindings are followed in the arms of a SELECT TYPE alone.
        integer, intent(in) :: n
        type(binding_t), intent(in) :: b
        integer :: actual

        if (is_polymorphic(node(b%receiver)%type)) call refuse_bound(b, &
            "generic or ambiguous dispatch targets are unsupported")
        if (guard_around(n) == 0) &
            call refuse_bound(b, "generic bindings are unsupported")
        if (node(b%receiver)%kind /= e_name) return
        actual = child(n, 2)
        if (actual > 0) then
            if (node(actual)%kind == e_named) actual = node(actual)%child
            if (is_real8(node(actual)%type, node(actual)%rank)) return
        end if
        call refuse("unsupported SELECT TYPE type-bound generic at line "// &
            itoa(line_of(n))//": generic actual must be scalar REAL(8) with no "// &
            "conversion")
    end subroutine check_generic

    integer function guard_around(n) result(guard)
        !! The block of a SELECT TYPE around a node, 0 if there is none.
        integer, intent(in) :: n

        guard = n
        do while (guard > 0)
            if (node(guard)%kind == r_block) then
                if (node(parent(guard))%kind == r_select_type_construct) return
            end if
            guard = parent(guard)
        end do
    end function guard_around

    subroutine check_element(b)
        !! One fixed element of a one-dimensional array.
        type(binding_t), intent(in) :: b
        integer :: base, s

        base = node(b%receiver)%child
        if (node(base)%kind /= e_name) call refuse_bound(b, &
            "array elements of components and computed bases are unsupported")
        if (size(children(b%receiver)) /= 2) call refuse_bound(b, &
            "only one-dimensional array receivers are supported")
        if (.not. is_whole_number(child(b%receiver, 2))) &
            call refuse("dynamic receiver indices are unsupported")
        s = node(base)%symbol
        if (symbol(s)%is_pointer) call refuse_bound(b, &
            "pointer receiver storage identity is not tracked")
        if (symbol(s)%is_target) call refuse_bound(b, &
            "TARGET alias receiver storage identity is not tracked")
        if (symbol(s)%is_allocatable .and. is_polymorphic(symbol(s)%type)) &
            call refuse_bound(b, &
            "ownership-changing polymorphic receivers are unsupported")
        if (.not. symbol(s)%is_allocatable .and. symbol(s)%shape == a_assumed .and. &
            .not. is_polymorphic(symbol(s)%type)) &
            call refuse_bound(b, "array receiver shape is not fixed")
    end subroutine check_element

    logical function is_whole_number(n) result(yes)
        integer, intent(in) :: n

        yes = node(n)%kind == e_literal
        if (node(n)%kind == e_unary) yes = node(node(n)%child)%kind == e_literal
    end function is_whole_number

    subroutine check_component_receiver(n, b)
        !! A component of the object of a SELECT TYPE arm, called in a statement
        !! that is the whole arm.
        integer, intent(in) :: n
        type(binding_t), intent(in) :: b
        integer :: arm, base, at

        if (node(parent(n))%kind /= r_call_stmt) call refuse_bound(b, &
            "polymorphic component receiver ownership or dynamic type is unsupported")
        arm = guard_around(n)
        if (arm == 0) call refuse_bound(b, &
            "only a simple concrete receiver is supported")
        base = node(base_of(b%receiver))%symbol
        if (is_global(base)) call refuse_bound(b, &
            "mutable global selector storage is outside the bounded query")
        at = b%receiver
        do while (node(at)%kind == e_member .or. node(at)%kind == e_element)
            if (node(at)%kind == e_member) then
                if (symbol(node(at)%symbol)%is_pointer) call refuse_bound(b, &
                    "pointer component is a dynamic storage boundary")
                if (symbol(node(at)%symbol)%is_allocatable) call refuse_bound(b, &
                    "allocatable component is an ownership boundary")
            end if
            at = node(at)%child
        end do
        if (parent(parent(n)) /= arm .or. size(children(arm)) /= 1) &
            call refuse_bound(b, "component call is not the single direct arm "// &
            "statement")
    end subroutine check_component_receiver

    logical function is_overridden(bound, declared) result(yes)
        !! Whether an extension of the type has a binding of its own.
        integer, intent(in) :: bound, declared
        integer :: s

        yes = .true.
        do s = 1, symbols_used
            if (symbol(s)%kind /= s_type) cycle
            if (.not. extends_type(s, declared)) cycle
            if (binding_in(s, symbol(bound)%name) /= bound) return
        end do
        yes = .false.
    end function is_overridden

    integer function only_runtime_type(b, declared) result(found)
        !! The one type of this file that is not abstract and that an object
        !! declared as CLASS can have.
        type(binding_t), intent(in) :: b
        integer, intent(in) :: declared
        integer :: s, count

        found = 0
        count = 0
        do s = 1, symbols_used
            if (symbol(s)%kind /= s_type) cycle
            if (symbol(s)%is_abstract) cycle
            if (.not. extends_type(s, declared)) cycle
            count = count + 1
            found = s
        end do
        if (count == 0) call refuse_bound(b, &
            "deferred binding has an empty dispatch target set")
        if (count == 1) return
        if (node(b%receiver)%kind == e_element) call refuse_bound(b, &
            "polymorphic array receiver requires one fixed concrete runtime path")
        call refuse_bound(b, "direct polymorphic dispatch requires one "// &
            "FortFront-proven concrete runtime target; multiple runtime targets "// &
            "are unsupported")
    end function only_runtime_type

    logical function extends_type(s, ancestor) result(yes)
        integer, intent(in) :: s, ancestor
        integer :: at

        at = s
        do while (at > 0 .and. at /= ancestor)
            at = symbol(at)%parent
        end do
        yes = at == ancestor
    end function extends_type

    integer function binding_in(t, name) result(s)
        !! The binding of a type or of the nearest type that it extends.
        integer, intent(in) :: t, name
        integer :: at

        s = 0
        at = t
        do while (at > 0)
            s = symbol_named(name, symbol(at)%inner)
            if (s > 0) return
            at = symbol(at)%parent
        end do
    end function binding_in

    integer function implementation(bound) result(s)
        integer, intent(in) :: bound
        integer :: name, inside

        name = symbol(bound)%target
        if (name == 0) name = symbol(bound)%name
        inside = symbol(bound)%scope
        s = 0
        do while (inside > 0)
            s = symbol_named(name, inside)
            if (s > 0) then
                if (symbol(s)%kind == s_function .or. &
                    symbol(s)%kind == s_subroutine) exit
            end if
            s = 0
            inside = scope(inside)%outer
        end do
        if (s > 0) then
            if (unit_of(s) == 0) s = 0
        end if
    end function implementation

    subroutine refuse_bound(b, reason)
        type(binding_t), intent(in) :: b
        character(len=*), intent(in) :: reason

        call refuse("unsupported type-bound call '"//b%name//"': "//reason)
    end subroutine refuse_bound

    ! Calls of procedures in the same file

    recursive subroutine check_direct_calls(unit, seen)
        !! The arguments of every call that inlining can follow from here.
        integer, intent(in) :: unit
        integer, allocatable, intent(inout) :: seen(:)
        integer :: n, callee

        if (any(seen == unit)) return
        seen = [seen, unit]
        do n = 1, nodes
            if (node(n)%kind /= e_call) cycle
            if (.not. is_inside(n, unit)) cycle
            if (node(node(n)%child)%kind /= e_name) cycle
            if (node(n)%symbol <= 0) cycle
            callee = unit_of(node(n)%symbol)
            if (callee == 0) cycle
            if (call_rule_has(name_of_symbol(node(n)%symbol))) cycle
            call check_arguments(n, node(n)%symbol)
            call check_direct_calls(callee, seen)
        end do
    end subroutine check_direct_calls

    subroutine check_arguments(n, callee)
        integer, intent(in) :: n, callee
        integer :: i, d, actual, s

        do i = 1, symbol(callee)%arguments
            d = dummy_of(callee, i)
            if (d == 0) cycle
            if (symbol(d)%is_procedure) cycle
            actual = actual_for(n, d)
            if (actual == 0) cycle
            s = 0
            if (node(actual)%kind == e_name .or. node(actual)%kind == e_member) &
                s = node(actual)%symbol
            if (is_any(d, s, "pointer")) &
                call refuse_direct(n, "pointer storage is not part of this slice")
            if (is_any(d, s, "allocatable")) call refuse_direct(n, &
                "allocatable storage is not part of this slice")
            if (is_any(d, s, "target")) call refuse_direct(n, &
                "TARGET alias storage is not part of this slice")
            if (symbol(d)%is_value .or. symbol(d)%intent == intent_in) cycle
            if (node(actual)%kind /= e_name) call refuse_direct(n, &
                "writable formal requires a plain scalar or whole-array actual")
            if (count_uses(n, node(actual)%symbol) > 1) call refuse_direct(n, &
                "pointer, allocatable, TARGET, or aliased storage is not part of "// &
                "this slice")
        end do
    end subroutine check_arguments

    integer function count_uses(call, s) result(uses)
        !! How often the arguments of a call name a variable. The body of the
        !! callee replaces the call, so an argument that changes may stand in no
        !! other one.
        integer, intent(in) :: call, s
        integer :: i

        uses = 0
        do i = 1, nodes
            if (node(i)%kind /= e_name .or. node(i)%symbol /= s) cycle
            if (is_inside(i, call)) uses = uses + 1
        end do
    end function count_uses

    logical function is_any(a, b, attribute) result(yes)
        integer, intent(in) :: a, b
        character(len=*), intent(in) :: attribute
        integer :: s, i

        yes = .false.
        do i = 1, 2
            s = merge(a, b, i == 1)
            if (s <= 0) cycle
            select case (attribute)
            case ("pointer")
                yes = yes .or. symbol(s)%is_pointer
            case ("allocatable")
                yes = yes .or. symbol(s)%is_allocatable
            case ("target")
                yes = yes .or. symbol(s)%is_target
            end select
        end do
    end function is_any

    subroutine refuse_direct(n, reason)
        integer, intent(in) :: n
        character(len=*), intent(in) :: reason

        call refuse("unsupported direct same-file procedure call at line "// &
            itoa(line_of(n))//": "//reason)
    end subroutine refuse_direct

end module fortad_lower_calls
