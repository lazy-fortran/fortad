module fortad_source
    !! The two procedures that FortFront asks its user for: where the source comes
    !! from and where the text of a mistake goes.
    use buffers, only: buffer, open_buffer, put_text
    use fixed_form, only: make_free_form
    use fortad_syntax, only: refuse
    implicit none
    private

    public :: open_source, next_byte, add_error_byte, has_fixed_form, to_free_form

    character(len=:), allocatable :: source, mistake
    integer :: at = 0

contains

    subroutine open_source(text)
        character(len=*), intent(in) :: text

        source = text
        mistake = ""
        at = 0
    end subroutine open_source

    integer function next_byte() result(byte)
        at = at + 1
        byte = 0
        if (at <= len(source)) byte = ichar(source(at:at))
    end function next_byte

    subroutine add_error_byte(byte)
        !! The first line is the mistake, and FortFront would stop behind it.
        integer, intent(in) :: byte

        if (byte == 10) call refuse("parse failed: "//mistake)
        mistake = mistake//achar(byte)
    end subroutine add_error_byte

    pure logical function has_fixed_form(path) result(yes)
        character(len=*), intent(in) :: path
        integer :: dot

        dot = index(path, ".", back=.true.)
        yes = .false.
        if (dot == 0) return
        select case (path(dot:))
        case (".f", ".for", ".ftn", ".f77", ".F", ".FOR", ".FTN", ".F77")
            yes = .true.
        end select
    end function has_fixed_form

    function to_free_form(fixed) result(free)
        !! Every statement stays on its first line.
        character(len=*), intent(in) :: fixed
        character(len=:), allocatable :: free
        type(buffer) :: text
        integer :: i

        call open_buffer(text, len(fixed) + 2)
        call put_text(text, fixed//achar(10))
        call make_free_form(text)
        allocate (character(len=text%length) :: free)
        do i = 1, text%length
            free(i:i) = text%c(i)
        end do
    end function to_free_form

end module fortad_source

subroutine get_byte(byte)
    use fortad_source, only: next_byte
    implicit none
    integer, intent(out) :: byte

    byte = next_byte()
end subroutine get_byte

subroutine put_error_byte(byte)
    use fortad_source, only: add_error_byte
    implicit none
    integer, intent(in) :: byte

    call add_error_byte(byte)
end subroutine put_error_byte
