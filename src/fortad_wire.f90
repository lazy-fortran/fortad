module fortad_wire
    !! A procedure of the IR as one text, for the way from one process to another.
    !!
    !! Each `carry` writes its argument or reads it, so every list of components
    !! exists once.
    use fortad_ir, only: fad_proc_t, fad_expr_t, fad_stmt_t, fad_decl_t
    implicit none
    private

    public :: to_text, from_text

    integer, parameter :: INT_BYTES = storage_size(1)/8

    type :: wire_t
        character(len=:), allocatable :: text
        integer :: at = 0
        logical :: is_reading = .false.
    end type wire_t

    interface carry
        module procedure carry_integer, carry_logical, carry_text, &
            carry_integers, carry_texts
    end interface carry

contains

    subroutine to_text(proc, text)
        type(fad_proc_t), intent(inout) :: proc
        character(len=:), allocatable, intent(out) :: text
        type(wire_t) :: wire

        allocate (character(len=100000) :: wire%text)
        call carry_proc(wire, proc)
        text = wire%text(:wire%at)
    end subroutine to_text

    subroutine from_text(text, proc)
        character(len=*), intent(in) :: text
        type(fad_proc_t), intent(out) :: proc
        type(wire_t) :: wire

        wire%text = text
        wire%is_reading = .true.
        call carry_proc(wire, proc)
    end subroutine from_text

    subroutine carry_proc(wire, proc)
        type(wire_t), intent(inout) :: wire
        type(fad_proc_t), intent(inout) :: proc
        integer :: i

        call carry(wire, proc%name)
        call carry(wire, proc%result_name)
        call carry(wire, proc%is_function)
        call carry(wire, proc%real_suffix)
        call carry(wire, proc%is_pure)
        call carry(wire, proc%is_elemental)
        call carry(wire, proc%uses)
        call carry(wire, proc%n_uses)
        call carry(wire, proc%params)
        call carry(wire, proc%n_exprs)
        call carry(wire, proc%n_stmts)
        call carry(wire, proc%n_decls)
        if (wire%is_reading) then
            ! The room that the arrays had, because bucket_next goes with exprs
            allocate (proc%decls(max(1, proc%n_decls)))
            allocate (proc%stmts(max(1, proc%n_stmts)))
        end if
        call carry(wire, proc%bucket_head)
        call carry(wire, proc%bucket_next)
        if (wire%is_reading .and. allocated(proc%bucket_next)) &
            allocate (proc%exprs(size(proc%bucket_next)))
        do i = 1, proc%n_decls
            call carry_decl(wire, proc%decls(i))
        end do
        do i = 1, proc%n_exprs
            call carry_expr(wire, proc%exprs(i))
        end do
        do i = 1, proc%n_stmts
            call carry_stmt(wire, proc%stmts(i))
        end do
    end subroutine carry_proc

    subroutine carry_decl(wire, d)
        type(wire_t), intent(inout) :: wire
        type(fad_decl_t), intent(inout) :: d

        call carry(wire, d%name)
        call carry(wire, d%type_name)
        call carry(wire, d%line)
        call carry(wire, d%intent)
        call carry(wire, d%is_value)
        call carry(wire, d%is_optional)
        call carry(wire, d%is_array)
        call carry(wire, d%is_contiguous)
        call carry(wire, d%is_result)
        call carry(wire, d%is_allocatable)
        call carry(wire, d%is_parameter)
        call carry(wire, d%initializer)
        call carry(wire, d%is_polymorphic)
        call carry(wire, d%is_unlimited_polymorphic)
        call carry(wire, d%is_select_alias)
        call carry(wire, d%is_associate_alias)
        call carry(wire, d%alias_target)
        call carry(wire, d%dims)
    end subroutine carry_decl

    subroutine carry_expr(wire, e)
        type(wire_t), intent(inout) :: wire
        type(fad_expr_t), intent(inout) :: e

        call carry(wire, e%kind)
        call carry(wire, e%text)
        call carry(wire, e%args)
        call carry(wire, e%call_arg_names)
        call carry(wire, e%callback_formal)
        call carry(wire, e%callback_target)
        call carry(wire, e%rank)
        call carry(wire, e%is_array_section)
        call carry(wire, e%is_component_path)
        call carry(wire, e%component_is_allocatable)
        call carry(wire, e%component_is_pointer)
        call carry(wire, e%component_is_target)
        call carry(wire, e%component_is_polymorphic)
        call carry(wire, e%component_is_global)
        call carry(wire, e%component_is_real)
        call carry(wire, e%component_rank)
        call carry(wire, e%component_type_name)
        call carry(wire, e%component_original_path)
    end subroutine carry_expr

    subroutine carry_stmt(wire, s)
        type(wire_t), intent(inout) :: wire
        type(fad_stmt_t), intent(inout) :: s

        call carry(wire, s%kind)
        call carry(wire, s%target)
        call carry(wire, s%target_is_component_path)
        call carry(wire, s%target_component_is_allocatable)
        call carry(wire, s%target_component_is_pointer)
        call carry(wire, s%target_component_is_target)
        call carry(wire, s%target_component_is_polymorphic)
        call carry(wire, s%target_component_is_global)
        call carry(wire, s%target_component_is_real)
        call carry(wire, s%target_component_rank)
        call carry(wire, s%target_component_type_name)
        call carry(wire, s%value)
        call carry(wire, s%is_automatic_reallocation)
        call carry(wire, s%lo)
        call carry(wire, s%hi)
        call carry(wire, s%step)
        call carry(wire, s%line)
        call carry(wire, s%call_args)
        call carry(wire, s%call_arg_names)
        call carry(wire, s%callback_formal)
        call carry(wire, s%callback_target)
        call carry(wire, s%allocation_args)
        call carry(wire, s%allocation_source)
        call carry(wire, s%allocation_mold)
        call carry(wire, s%allocation_target_component)
        call carry(wire, s%allocation_target_polymorphic)
        call carry(wire, s%allocation_target_unlimited_polymorphic)
    end subroutine carry_stmt

    subroutine carry_integer(wire, value)
        type(wire_t), intent(inout) :: wire
        integer, intent(inout) :: value
        character(len=INT_BYTES) :: bytes

        if (wire%is_reading) then
            bytes = wire%text(wire%at + 1:wire%at + INT_BYTES)
            value = transfer(bytes, value)
        else
            call make_room(wire, INT_BYTES)
            wire%text(wire%at + 1:wire%at + INT_BYTES) = transfer(value, bytes)
        end if
        wire%at = wire%at + INT_BYTES
    end subroutine carry_integer

    subroutine carry_logical(wire, value)
        type(wire_t), intent(inout) :: wire
        logical, intent(inout) :: value
        integer :: number

        number = merge(1, 0, value)
        call carry(wire, number)
        value = number == 1
    end subroutine carry_logical

    subroutine carry_text(wire, value)
        type(wire_t), intent(inout) :: wire
        character(len=:), allocatable, intent(inout) :: value
        integer :: length

        length = -1
        if (allocated(value)) length = len(value)
        call carry(wire, length)
        if (length < 0) return
        if (wire%is_reading) then
            value = wire%text(wire%at + 1:wire%at + length)
        else
            call make_room(wire, length)
            wire%text(wire%at + 1:wire%at + length) = value
        end if
        wire%at = wire%at + length
    end subroutine carry_text

    subroutine carry_integers(wire, values)
        type(wire_t), intent(inout) :: wire
        integer, allocatable, intent(inout) :: values(:)
        integer :: count, i

        count = -1
        if (allocated(values)) count = size(values)
        call carry(wire, count)
        if (count < 0) return
        if (wire%is_reading) allocate (values(count))
        do i = 1, count
            call carry(wire, values(i))
        end do
    end subroutine carry_integers

    subroutine carry_texts(wire, values)
        type(wire_t), intent(inout) :: wire
        character(len=:), allocatable, intent(inout) :: values(:)
        integer :: count, length, i

        count = -1
        length = 0
        if (allocated(values)) then
            count = size(values)
            length = len(values)
        end if
        call carry(wire, count)
        call carry(wire, length)
        if (count < 0) return
        if (wire%is_reading) allocate (character(len=length) :: values(count))
        do i = 1, count
            if (wire%is_reading) then
                values(i) = wire%text(wire%at + 1:wire%at + length)
            else
                call make_room(wire, length)
                wire%text(wire%at + 1:wire%at + length) = values(i)
            end if
            wire%at = wire%at + length
        end do
    end subroutine carry_texts

    subroutine make_room(wire, bytes)
        type(wire_t), intent(inout) :: wire
        integer, intent(in) :: bytes
        character(len=:), allocatable :: larger

        if (wire%at + bytes <= len(wire%text)) return
        allocate (character(len=2*(wire%at + bytes)) :: larger)
        larger(:wire%at) = wire%text(:wire%at)
        call move_alloc(larger, wire%text)
    end subroutine make_room

end module fortad_wire
