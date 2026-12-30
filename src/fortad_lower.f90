module fortad_lower
    !! Fortran source to the IR.
    !!
    !! FortFront reads one program per process and ends it at the first mistake.
    !! So a forked child reads and lowers, and sends the procedure back or the
    !! reason why FortAD refuses it.
    use, intrinsic :: iso_c_binding, only: c_int
    use fortad_child, only: start_child, send_and_stop, receive
    use fortad_directive, only: check_directives
    use fortad_inline, only: inline_calls, inline_status_t, references
    use fortad_ir, only: fad_proc_t, FAD_CALL, FAD_CALL_STMT
    use fortad_lower_calls, only: check_direct_calls, first_global
    use fortad_lower_statements, only: lower_procedure
    use fortad_lower_types, only: lower_status_t
    use fortad_source, only: open_source
    use fortad_syntax, only: REFUSED, refuse, open_syntax_view, line_of, &
        text_of_token, name_of_symbol, procedure_name, find_parents, itoa, same_name
    use fortad_wire, only: to_text, from_text
    use front_end, only: open_front_end, read_program
    use program_units, only: open_meaning, find_meaning
    use rule_numbers, only: r_function_subprogram, r_subroutine_subprogram
    use symbols, only: s_module, s_variable, scope, symbol, symbols_used
    use tree, only: node, nodes
    implicit none
    private

    public :: lower_source, lower_status_t

contains

    subroutine lower_source(source, proc, status, proc_name)
        !! The first procedure of the source, or the one with this name, with the
        !! procedures of the same source that it calls put in place.
        character(len=*), intent(in) :: source
        type(fad_proc_t), intent(out) :: proc
        type(lower_status_t), intent(out) :: status
        character(len=*), intent(in), optional :: proc_name
        character(len=:), allocatable :: text, name
        integer(c_int) :: child, pipe
        logical :: is_child

        name = ""
        if (present(proc_name)) name = trim(proc_name)
        call start_child(is_child, child, pipe, status%ok)
        if (is_child) call read_and_lower(source, name)
        if (.not. status%ok) then
            status%message = "no process for the front end"
            return
        end if
        call receive(child, pipe, text)
        call take(text, proc, status)
    end subroutine lower_source

    subroutine take(text, proc, status)
        character(len=*), intent(in) :: text
        type(fad_proc_t), intent(inout) :: proc
        type(lower_status_t), intent(out) :: status

        status%message = ""
        status%ok = len(text) > 0 .and. index(text, REFUSED) /= 1
        if (status%ok) then
            call from_text(text, proc)
        else if (len(text) == 0) then
            status%message = "the front end broke down"
        else
            status%message = text(len(REFUSED) + 1:)
        end if
    end subroutine take

    ! In the child

    subroutine read_and_lower(source, name)
        character(len=*), intent(in) :: source, name
        type(fad_proc_t) :: proc
        type(lower_status_t) :: status
        character(len=:), allocatable :: text
        integer, allocatable :: seen(:)
        integer :: unit

        call open_source(source)
        call open_front_end()
        call open_meaning()
        call read_program()
        call find_meaning(1)
        call open_syntax_view(source)
        call find_parents(1)
        call check_module_state()
        unit = wanted_unit(name)
        call lower_procedure(unit, proc)
        allocate (seen(0))
        call check_direct_calls(unit, seen)
        call check_globals(unit)
        call inline_reachable(unit, proc)
        call restore_names(proc)
        status%ok = .true.
        call check_directives(proc, status)
        if (.not. status%ok) call refuse(status%message)
        call to_text(proc, text)
        call send_and_stop(text)
    end subroutine read_and_lower

    integer function wanted_unit(name) result(unit)
        character(len=*), intent(in) :: name

        do unit = 1, nodes
            if (.not. is_procedure(unit)) cycle
            if (len(name) == 0) return
            if (same_name(name_of_symbol(node(unit)%symbol), name)) return
        end do
        if (len(name) > 0) &
            call refuse("no procedure named '"//name//"' in this source")
        call refuse("no function or subroutine found in source")
    end function wanted_unit

    logical function is_procedure(n) result(yes)
        integer, intent(in) :: n

        yes = (node(n)%kind == r_function_subprogram .or. &
            node(n)%kind == r_subroutine_subprogram) .and. node(n)%symbol > 0
    end function is_procedure

    subroutine check_module_state()
        !! No derivative can repeat an allocation that other procedures see.
        integer :: s, owner

        do s = 1, symbols_used
            if (symbol(s)%kind /= s_variable) cycle
            if (.not. symbol(s)%is_allocatable) cycle
            owner = scope(symbol(s)%scope)%owner
            if (owner == 0) cycle
            if (symbol(owner)%kind == s_module) call refuse("module-level "// &
                "allocatable mutable state is not supported; use local or dummy "// &
                "ownership")
        end do
    end subroutine check_module_state

    subroutine check_globals(unit)
        integer, intent(in) :: unit
        integer :: n, s
        character(len=:), allocatable :: kind

        n = first_global(unit)
        if (n == 0) return
        s = node(n)%symbol
        kind = "SAVE"
        if (scope(symbol(s)%scope)%owner > 0) then
            if (symbol(scope(symbol(s)%scope)%owner)%kind == s_module) kind = "module"
        end if
        if (symbol(s)%is_saved .and. .not. symbol(s)%is_kept) kind = "SAVE"
        if (symbol(s)%common /= 0) kind = "COMMON"
        call refuse("unsupported active global mutable state '"// &
            text_of_token(node(n)%token)//"' ("//kind//") at line "// &
            itoa(line_of(n))//"; global mutable state requires an explicit "// &
            "derivative rule")
    end subroutine check_globals

    subroutine inline_reachable(chosen, proc)
        !! A procedure that cannot be lowered stays a call, and a rule can still
        !! give its derivative.
        integer, intent(in) :: chosen
        type(fad_proc_t), intent(inout) :: proc
        integer, parameter :: MAX_PROCS = 64
        type(fad_proc_t), allocatable :: others(:)
        type(inline_status_t) :: status
        integer, allocatable :: tried(:)
        integer :: unit, found
        logical :: is_ready

        allocate (others(MAX_PROCS))
        tried = [chosen]
        found = 0
        do
            is_ready = .true.
            do unit = 1, nodes
                if (.not. is_procedure(unit)) cycle
                if (any(tried == unit) .or. found == MAX_PROCS) cycle
                if (.not. is_called(procedure_name(node(unit)%symbol))) cycle
                call check_globals(unit)
                tried = [tried, unit]
                call lower_apart(unit, others(found + 1), is_ready)
                if (is_ready) found = found + 1
                is_ready = .false.
            end do
            if (is_ready) exit
        end do
        if (found == 0) return
        call inline_calls(proc, others(:found), found, status)
        if (.not. status%ok) call refuse(status%message)

    contains

        logical function is_called(name) result(yes)
            character(len=*), intent(in) :: name
            integer :: i

            yes = references(proc, name)
            do i = 1, found
                yes = yes .or. references(others(i), name)
            end do
        end function is_called

    end subroutine inline_reachable

    subroutine restore_names(proc)
        !! A call that stays has the name that its source gave it.
        type(fad_proc_t), intent(inout) :: proc
        character(len=:), allocatable :: name, plain
        integer :: n, i

        do n = 1, nodes
            if (.not. is_procedure(n)) cycle
            name = procedure_name(node(n)%symbol)
            plain = name_of_symbol(node(n)%symbol)
            if (name == plain) cycle
            if (proc%name == name) proc%name = plain
            do i = 1, proc%n_exprs
                if (proc%exprs(i)%kind /= FAD_CALL) cycle
                if (proc%exprs(i)%text == name) proc%exprs(i)%text = plain
                if (.not. allocated(proc%exprs(i)%callback_target)) cycle
                if (proc%exprs(i)%callback_target == name) &
                    proc%exprs(i)%callback_target = plain
            end do
            do i = 1, proc%n_stmts
                if (proc%stmts(i)%kind /= FAD_CALL_STMT) cycle
                if (proc%stmts(i)%target == name) proc%stmts(i)%target = plain
            end do
        end do
    end subroutine restore_names

    subroutine lower_apart(unit, proc, ok)
        !! In a process of its own, since a refusal ends it.
        integer, intent(in) :: unit
        type(fad_proc_t), intent(inout) :: proc
        logical, intent(out) :: ok
        type(fad_proc_t) :: lowered
        type(lower_status_t) :: status
        character(len=:), allocatable :: text
        integer(c_int) :: child, pipe
        logical :: is_child

        call start_child(is_child, child, pipe, ok)
        if (is_child) then
            call lower_procedure(unit, lowered)
            call to_text(lowered, text)
            call send_and_stop(text)
        end if
        if (.not. ok) call refuse("no process for a called procedure")
        call receive(child, pipe, text)
        call take(text, proc, status)
        ok = status%ok
    end subroutine lower_apart

end module fortad_lower
