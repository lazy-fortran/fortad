module doc_support
    !! File, process and plot helpers of the documentation build.
    use fortad, only: fad_result_t
    use fortplot, only: figure, plot, xlabel, ylabel, title, legend, &
        set_xscale, set_yscale, savefig, wp
    implicit none
    private

    public :: read_file, write_result, compile_and_run, plot_fd_error

contains

    function read_file(path) result(text)
        character(len=*), intent(in) :: path
        character(len=:), allocatable :: text
        integer :: unit, length

        open (newunit=unit, file=path, access="stream", form="unformatted", &
            status="old", action="read")
        inquire (unit=unit, size=length)
        allocate (character(len=length) :: text)
        read (unit) text
        close (unit)
    end function read_file

    subroutine write_result(res, path)
        type(fad_result_t), intent(in) :: res
        character(len=*), intent(in) :: path
        integer :: unit

        if (.not. res%ok) error stop res%message
        open (newunit=unit, file=path, status="replace", action="write")
        write (unit, '(a)') res%code
        close (unit)
    end subroutine write_result

    subroutine compile_and_run(sources, program)
        !! Compile `sources` into `program` and write its output to
        !! `program.txt`. The compiler is `$FC`, or `gfortran`.
        character(len=*), intent(in) :: sources, program

        call run(compiler()//" -o "//program//" "//sources)
        call run("./"//program//" > "//program//".txt")
        ! The media directory is published, binaries are not.
        call run("rm -f "//program//" *.mod")
    end subroutine compile_and_run

    function compiler() result(fc)
        character(len=:), allocatable :: fc
        integer :: length, stat

        call get_environment_variable("FC", length=length, status=stat)
        if (stat /= 0 .or. length == 0) then
            fc = "gfortran"
            return
        end if
        allocate (character(len=length) :: fc)
        call get_environment_variable("FC", fc)
    end function compiler

    subroutine run(command)
        character(len=*), intent(in) :: command
        integer :: exitstat, cmdstat

        call execute_command_line(command, exitstat=exitstat, cmdstat=cmdstat)
        if (cmdstat /= 0 .or. exitstat /= 0) error stop "failed: "//command
    end subroutine run

    subroutine plot_fd_error(data, image)
        character(len=*), intent(in) :: data, image
        real(wp) :: h(23), err(23)
        integer :: unit, k

        open (newunit=unit, file=data, status="old", action="read")
        do k = 1, size(h)
            read (unit, *) h(k), err(k)
        end do
        close (unit)

        call figure(figsize=[6.4_wp, 4.0_wp])
        call plot(h, err, label="central difference", marker="o")
        call plot(h(:10), 1.61e2_wp*h(:10)**2, label="h^2", linestyle="--")
        call set_xscale("log")
        call set_yscale("log")
        call xlabel("step h")
        call ylabel("|FD - JVP|")
        call title("Finite differences against the generated JVP")
        call legend(loc="lower right")
        call savefig(image)
    end subroutine plot_fd_error

end module doc_support
