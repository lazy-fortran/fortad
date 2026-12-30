module fortad_child
    !! A child process that sends one text back.
    !!
    !! FortFront ends the program at the first mistake and reads one program per
    !! process, while a user of FortAD differentiates many. A forked child has the
    !! memory of its parent, so it needs no arguments and no program of its own.
    use, intrinsic :: iso_c_binding, only: c_int, c_size_t, c_ptr, c_loc, c_char, &
        c_null_ptr
    use, intrinsic :: iso_fortran_env, only: int64
    implicit none
    private

    public :: start_child, send_and_stop, receive

    integer(c_int) :: sending = -1

    interface
        function c_pipe(ends) bind(c, name="pipe") result(failure)
            import :: c_int
            integer(c_int), intent(out) :: ends(2)
            integer(c_int) :: failure
        end function c_pipe

        function c_fork() bind(c, name="fork") result(pid)
            import :: c_int
            integer(c_int) :: pid
        end function c_fork

        function c_close(descriptor) bind(c, name="close") result(failure)
            import :: c_int
            integer(c_int), value :: descriptor
            integer(c_int) :: failure
        end function c_close

        function c_read(descriptor, buffer, count) bind(c, name="read") result(done)
            import :: c_int, c_ptr, c_size_t
            integer(c_int), value :: descriptor
            type(c_ptr), value :: buffer
            integer(c_size_t), value :: count
            integer(c_size_t) :: done
        end function c_read

        function c_write(descriptor, buffer, count) bind(c, name="write") result(done)
            import :: c_int, c_ptr, c_size_t
            integer(c_int), value :: descriptor
            type(c_ptr), value :: buffer
            integer(c_size_t), value :: count
            integer(c_size_t) :: done
        end function c_write

        function c_waitpid(pid, state, options) bind(c, name="waitpid") result(found)
            import :: c_int, c_ptr
            integer(c_int), value :: pid
            type(c_ptr), value :: state
            integer(c_int), value :: options
            integer(c_int) :: found
        end function c_waitpid

        subroutine c_exit(code) bind(c, name="_exit")
            import :: c_int
            integer(c_int), value :: code
        end subroutine c_exit
    end interface

contains

    subroutine start_child(is_child, child, source, ok)
        !! Returns twice: once in the child and once in the parent, which then
        !! calls `receive` with `child` and `source`.
        logical, intent(out) :: is_child, ok
        integer(c_int), intent(out) :: child, source
        integer(c_int) :: ends(2), ignored

        is_child = .false.
        source = -1
        child = -1
        ok = c_pipe(ends) == 0
        if (.not. ok) return
        child = c_fork()
        if (child == 0) then
            is_child = .true.
            ignored = c_close(ends(1))
            sending = ends(2)
            return
        end if
        ignored = c_close(ends(2))
        source = ends(1)
        if (child > 0) return
        ok = .false.
        ignored = c_close(source)
    end subroutine start_child

    subroutine send_and_stop(text)
        !! Ends the child without the end of a Fortran program, which would write
        !! the buffers of the parent's files a second time.
        character(len=*), intent(in) :: text
        character(kind=c_char), allocatable, target :: bytes(:)
        integer(c_size_t) :: first, done
        integer :: i

        allocate (bytes(len(text)))
        do i = 1, len(text)
            bytes(i) = text(i:i)
        end do
        first = 1
        do while (first <= size(bytes, kind=c_size_t))
            done = c_write(sending, c_loc(bytes(first)), &
                size(bytes, kind=c_size_t) - first + 1)
            if (done <= 0) call c_exit(1_c_int)
            first = first + done
        end do
        call c_exit(0_c_int)
    end subroutine send_and_stop

    subroutine receive(child, source, text)
        !! Everything the child sends. Empty if it broke down.
        integer(c_int), intent(in) :: child, source
        character(len=:), allocatable, intent(out) :: text
        character(kind=c_char), allocatable, target :: bytes(:), larger(:)
        integer(c_size_t) :: used, done
        integer(c_int) :: ignored
        integer(int64) :: i

        allocate (bytes(65536))
        used = 0
        do
            if (used == size(bytes, kind=c_size_t)) then
                allocate (larger(2*size(bytes, kind=c_size_t)))
                larger(:used) = bytes
                call move_alloc(larger, bytes)
            end if
            done = c_read(source, c_loc(bytes(used + 1)), &
                size(bytes, kind=c_size_t) - used)
            if (done <= 0) exit
            used = used + done
        end do
        ignored = c_close(source)
        ignored = c_waitpid(child, c_null_ptr, 0_c_int)
        allocate (character(len=used) :: text)
        do i = 1, used
            text(i:i) = bytes(i)
        end do
    end subroutine receive

end module fortad_child
