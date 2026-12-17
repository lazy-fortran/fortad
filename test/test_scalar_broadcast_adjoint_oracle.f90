program test_scalar_broadcast_adjoint_oracle
    !! The reverse derivative of a scalar broadcast into an array expression.
    !!
    !! In `u = x*y` with a scalar y, y_b receives the sum of the array seed.
    !! The reverse sweep added the array seed itself, and the generated code
    !! did not compile. `mixed` checks that a scalar seed holding a reduction
    !! gets no second sum.
    use fortad, only: fad_vjp, fad_result_t
    implicit none

    character(len=1), parameter :: nl = achar(10)
    character(len=*), parameter :: dir = "build/oracle_scalar_broadcast_adjoint"
    character(len=6), parameter :: procs(3) = [character(len=6) :: &
        "rank1", "rank2", "mixed"]
    character(len=:), allocatable :: generated
    type(fad_result_t) :: res
    integer :: stat, i

    call execute_command_line("mkdir -p "//dir, exitstat=stat)
    generated = ""
    do i = 1, size(procs)
        res = fad_vjp(primal_text(), ["x", "y"], "z", name=trim(procs(i))//"_vjp", &
            module_name=trim(procs(i))//"_vjp_mod", from=trim(procs(i)))
        if (.not. res%ok) then
            print *, "FAIL: fad_vjp ", trim(procs(i)), ": ", res%message
            error stop 1
        end if
        generated = generated//res%code//nl
    end do

    call write_file(dir//"/primal.f90", primal_text())
    call write_file(dir//"/generated.f90", generated)
    call write_file(dir//"/driver.f90", driver_text())
    call execute_command_line("cd "//dir//" && gfortran -O2 -o run "// &
        "primal.f90 generated.f90 driver.f90 > build.log 2>&1", exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: generated code did not compile"
        call execute_command_line("cat "//dir//"/build.log")
        error stop 1
    end if
    call execute_command_line("cd "//dir//" && ./run > out.txt 2>&1", exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: gradient against central differences"
        call execute_command_line("cat "//dir//"/out.txt")
        error stop 1
    end if
    print *, "test_scalar_broadcast_adjoint_oracle: passed"

contains

    subroutine put(text, line)
        character(len=:), allocatable, intent(inout) :: text
        character(len=*), intent(in) :: line

        text = text//line//nl
    end subroutine put

    function primal_text() result(text)
        character(len=:), allocatable :: text

        text = ""
        call put(text, "subroutine rank1(n, x, y, z)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: x(n), y")
        call put(text, "    real(8), intent(out) :: z")
        call put(text, "    real(8) :: u(n)")
        call put(text, "    u = x*y")
        call put(text, "    z = sum(u*u)")
        call put(text, "end subroutine rank1")
        call put(text, "")
        call put(text, "subroutine rank2(n, x, y, z)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: x(n), y")
        call put(text, "    real(8), intent(out) :: z")
        call put(text, "    real(8) :: a(n, 2)")
        call put(text, "    integer :: i")
        call put(text, "    do i = 1, n")
        call put(text, "        a(i, 1) = x(i)")
        call put(text, "        a(i, 2) = 2.0d0*x(i)")
        call put(text, "    end do")
        call put(text, "    a = sin(a*y)")
        call put(text, "    z = sum(a*a)")
        call put(text, "end subroutine rank2")
        call put(text, "")
        call put(text, "subroutine mixed(n, x, y, z)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: x(n), y")
        call put(text, "    real(8), intent(out) :: z")
        call put(text, "    z = y*sum(x*x) + sum(x)*y*y")
        call put(text, "end subroutine mixed")
    end function primal_text

    function driver_text() result(text)
        character(len=:), allocatable :: text

        text = ""
        call put(text, "program driver")
        call put(text, "    use rank1_vjp_mod, only: rank1_vjp")
        call put(text, "    use rank2_vjp_mod, only: rank2_vjp")
        call put(text, "    use mixed_vjp_mod, only: mixed_vjp")
        call put(text, "    implicit none")
        call put(text, "    integer, parameter :: n = 4")
        call put(text, "    real(8) :: x(n), dx(n), xb(n), y, dy, yb, z, zp, zm, h")
        call put(text, "    integer :: failures")
        call put(text, "    failures = 0")
        call put(text, "    x = [0.3d0, -1.1d0, 0.7d0, 1.9d0]")
        call put(text, "    dx = [0.5d0, 0.2d0, -0.8d0, 0.1d0]")
        call put(text, "    y = 0.35d0")
        call put(text, "    dy = -0.7d0")
        call put(text, "    h = 1.0d-6")
        call put(text, "    call rank1_vjp(n, x, y, z, 1.0d0, xb, yb)")
        call put(text, "    call rank1(n, x + h*dx, y + h*dy, zp)")
        call put(text, "    call rank1(n, x - h*dx, y - h*dy, zm)")
        call put(text, "    call compare('rank1')")
        call put(text, "    call rank2_vjp(n, x, y, z, 1.0d0, xb, yb)")
        call put(text, "    call rank2(n, x + h*dx, y + h*dy, zp)")
        call put(text, "    call rank2(n, x - h*dx, y - h*dy, zm)")
        call put(text, "    call compare('rank2')")
        call put(text, "    call mixed_vjp(n, x, y, z, 1.0d0, xb, yb)")
        call put(text, "    call mixed(n, x + h*dx, y + h*dy, zp)")
        call put(text, "    call mixed(n, x - h*dx, y - h*dy, zm)")
        call put(text, "    call compare('mixed')")
        call put(text, "    if (failures > 0) error stop 1")
        call put(text, "contains")
        call put(text, "    subroutine compare(label)")
        call put(text, "        character(len=*), intent(in) :: label")
        call put(text, "        real(8) :: fd, rev")
        call put(text, "        fd = (zp - zm)/(2*h)")
        call put(text, "        rev = dot_product(xb, dx) + yb*dy")
        call put(text, "        print '(a, 2es24.15)', label, fd, rev")
        call put(text, "        if (abs(rev - fd) > 1.0d-7*max(1.0d0, abs(fd))) then")
        call put(text, "            print *, 'FAIL ', label")
        call put(text, "            failures = failures + 1")
        call put(text, "        end if")
        call put(text, "    end subroutine compare")
        call put(text, "end program driver")
    end function driver_text

    subroutine write_file(path, text)
        character(len=*), intent(in) :: path, text
        integer :: unit

        open (newunit=unit, file=path, status="replace", action="write")
        write (unit, '(a)') text
        close (unit)
    end subroutine write_file

end program test_scalar_broadcast_adjoint_oracle
