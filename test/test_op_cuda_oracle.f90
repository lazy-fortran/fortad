program test_op_cuda_oracle
    !! CUDA operations of fad_op_cuda against closed forms.
    !!
    !!   resid(n, u, p, r):          r(i) = p u(i)^2 - sin u(i)
    !!   pair(n, a, b, s, t, x, y):  x(i) = exp(-s a(i)) b(i) + t,
    !!                               y(i) = sqrt(a(i)^2 + b(i)^2) / t
    !!
    !! Non-pointwise subroutines are refused by name. With nvcc and a CUDA
    !! device, test/op_cuda_driver.cu calls the generated entry points on
    !! device arrays and checks value, JVP, VJP, the adjoint identity, bitwise
    !! repeatable scalar adjoints, n = 0, a negative extent and the
    !! description. FORTAD_NVCC names nvcc; without it and without nvcc on
    !! the path the GPU part is skipped and says so.
    use fortad_op_cuda, only: fad_op_cuda
    use fortad, only: fad_result_t
    implicit none

    character(len=1), parameter :: nl = achar(10)
    type(fad_result_t) :: resid, pair
    character(len=:), allocatable :: dir, nvcc
    integer :: stat, unit, length, probe

    dir = "build/oracle_op_cuda"
    call execute_command_line("mkdir -p "//dir, exitstat=stat)

    resid = fad_op_cuda( &
        "subroutine resid(n, u, p, r)"//nl// &
        "    implicit none"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: u(n), p"//nl// &
        "    real(8), intent(out) :: r(n)"//nl// &
        "    integer :: i"//nl// &
        "    do i = 1, n"//nl// &
        "        r(i) = p*u(i)**2 - sin(u(i))"//nl// &
        "    end do"//nl// &
        "end subroutine resid"//nl, version="1")
    call require(resid, "resid")
    pair = fad_op_cuda( &
        "subroutine pair(n, a, b, s, t, x, y)"//nl// &
        "    implicit none"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: a(n), b(n), s, t"//nl// &
        "    real(8), intent(out) :: x(n), y(n)"//nl// &
        "    real(8) :: w"//nl// &
        "    integer :: i"//nl// &
        "    do i = 1, n"//nl// &
        "        w = exp(-s*a(i))"//nl// &
        "        x(i) = w*b(i) + t"//nl// &
        "        y(i) = sqrt(a(i)**2 + b(i)**2)/t"//nl// &
        "    end do"//nl// &
        "end subroutine pair"//nl)
    call require(pair, "pair")

    call refused("neighbour", &
        "subroutine nb(n, u, r)"//nl//"    implicit none"//nl// &
        "    integer, intent(in) :: n"//nl//"    real(8), intent(in) :: u(n)"//nl// &
        "    real(8), intent(out) :: r(n)"//nl//"    integer :: i"//nl// &
        "    do i = 1, n"//nl//"        r(i) = u(i) - u(1)"//nl//"    end do"//nl// &
        "end subroutine nb"//nl, "u(...) is not read at the loop index i")
    call refused("branch", &
        "subroutine br(n, u, r)"//nl//"    implicit none"//nl// &
        "    integer, intent(in) :: n"//nl//"    real(8), intent(in) :: u(n)"//nl// &
        "    real(8), intent(out) :: r(n)"//nl//"    integer :: i"//nl// &
        "    do i = 1, n"//nl//"        if (u(i) > 0d0) then"//nl// &
        "            r(i) = u(i)"//nl//"        else"//nl//"            r(i) = -u(i)"//nl// &
        "        end if"//nl//"    end do"//nl// &
        "end subroutine br"//nl, "loops, branches and calls are not pointwise")
    call refused("reduction", &
        "subroutine rd(n, u, s)"//nl//"    implicit none"//nl// &
        "    integer, intent(in) :: n"//nl//"    real(8), intent(in) :: u(n)"//nl// &
        "    real(8), intent(out) :: s"//nl//"    integer :: i"//nl// &
        "    s = 0d0"//nl//"    do i = 1, n"//nl//"        s = s + u(i)"//nl// &
        "    end do"//nl//"end subroutine rd"//nl, "one loop do i = 1, n")
    call refused("carried", &
        "subroutine cr(n, u, r)"//nl//"    implicit none"//nl// &
        "    integer, intent(in) :: n"//nl//"    real(8), intent(in) :: u(n)"//nl// &
        "    real(8), intent(out) :: r(n)"//nl//"    real(8) :: c"//nl// &
        "    integer :: i"//nl//"    do i = 1, n"//nl//"        r(i) = c*u(i)"//nl// &
        "        c = u(i)"//nl//"    end do"//nl// &
        "end subroutine cr"//nl, "c is read before it is set")
    call refused("index value", &
        "subroutine ix(n, u, r)"//nl//"    implicit none"//nl// &
        "    integer, intent(in) :: n"//nl//"    real(8), intent(in) :: u(n)"//nl// &
        "    real(8), intent(out) :: r(n)"//nl//"    integer :: i"//nl// &
        "    do i = 1, n"//nl//"        r(i) = i*u(i)"//nl//"    end do"//nl// &
        "end subroutine ix"//nl, "the loop index i is read as a value")

    call refused("C++ keyword", &
        "subroutine kw(n, new, r)"//nl//"    implicit none"//nl// &
        "    integer, intent(in) :: n"//nl//"    real(8), intent(in) :: new(n)"//nl// &
        "    real(8), intent(out) :: r(n)"//nl//"    integer :: i"//nl// &
        "    do i = 1, n"//nl//"        r(i) = 2d0*new(i)"//nl//"    end do"//nl// &
        "end subroutine kw"//nl, "is a C++ keyword or starts with fad_")

    open (newunit=unit, file=dir//"/ops.cu", status="replace", action="write")
    write (unit, '(a)') resid%code
    write (unit, '(a)') pair%code
    close (unit)

    call get_environment_variable("FORTAD_NVCC", length=length)
    if (length > 0) then
        allocate (character(len=length) :: nvcc)
        call get_environment_variable("FORTAD_NVCC", nvcc)
    else
        ! A shell that cannot run the probe also means no nvcc.
        stat = 1
        call execute_command_line("command -v nvcc > /dev/null 2>&1", exitstat=stat, &
            cmdstat=probe)
        nvcc = ""
        if (probe == 0 .and. stat == 0) nvcc = "nvcc"
    end if
    if (len(nvcc) == 0) then
        print *, "test_op_cuda_oracle: generation passed; GPU run skipped (no nvcc)"
        stop
    end if
    call execute_command_line("cd "//dir//" && "//nvcc//" -O2 -std=c++17 -o run ops.cu "// &
        "../../test/op_cuda_driver.cu > build.log 2>&1", exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: generated CUDA did not compile"
        call show_file(dir//"/build.log")
        error stop 1
    end if
    call execute_command_line("cd "//dir//" && ./run > out.txt 2>&1", exitstat=stat)
    call show_file(dir//"/out.txt")
    if (stat /= 0) then
        print *, "FAIL: CUDA oracle mismatch"
        error stop 1
    end if
    print *, "test_op_cuda_oracle: passed on the GPU"

contains

    subroutine require(res, name)
        type(fad_result_t), intent(in) :: res
        character(len=*), intent(in) :: name
        if (.not. res%ok) then
            print *, "FAIL: fad_op_cuda ", name, ": ", res%message
            error stop 1
        end if
    end subroutine require

    subroutine refused(what, source, reason)
        character(len=*), intent(in) :: what, source, reason
        type(fad_result_t) :: res

        res = fad_op_cuda(source)
        if (res%ok) then
            print *, "FAIL: ", what, " was accepted as pointwise"
            error stop 1
        end if
        if (index(res%message, reason) == 0) then
            print *, "FAIL: ", what, " refused without '", reason, "': ", res%message
            error stop 1
        end if
    end subroutine refused

    subroutine show_file(path)
        character(len=*), intent(in) :: path
        character(len=1024) :: line
        integer :: u, ios

        open (newunit=u, file=path, status="old", action="read", iostat=ios)
        if (ios /= 0) return
        do
            read (u, '(a)', iostat=ios) line
            if (ios /= 0) exit
            print '(a)', trim(line)
        end do
        close (u)
    end subroutine show_file

end program test_op_cuda_oracle
