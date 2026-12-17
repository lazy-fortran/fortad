program test_loop_invariant_adjoint_oracle
    !! Adjoint of an elementwise residual r(i) = p u(i)^2 - sin(u(i)) against
    !! its closed form, run on eight OpenMP threads.
    !!
    !! Every iteration of the reverse loop adds to p_b, the adjoint of the
    !! loop-invariant input p. The loop once carried an OpenMP directive
    !! without a reduction for p_b, so threads raced and p_b came out 83 %
    !! too small. The sweep also zeroes each consumed element of the seed r_b,
    !! which was declared intent(in), so the adjoint did not compile.
    use fortad, only: fad_vjp, fad_result_t
    implicit none

    character(len=1), parameter :: nl = achar(10)
    type(fad_result_t) :: vjp
    character(len=:), allocatable :: dir, source
    integer :: stat, unit

    dir = "build/oracle_loop_invariant_adjoint"
    call execute_command_line("mkdir -p "//dir, exitstat=stat)

    source = &
        "subroutine resid(n, u, p, r)"//nl// &
        "    implicit none"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: u(n), p"//nl// &
        "    real(8), intent(out) :: r(n)"//nl// &
        "    integer :: i"//nl// &
        "    do i = 1, n"//nl// &
        "        r(i) = p*u(i)**2 - sin(u(i))"//nl// &
        "    end do"//nl// &
        "end subroutine resid"//nl

    vjp = fad_vjp(source, ["u", "p"], name="resid_vjp", module_name="resid_vjp_mod")
    if (.not. vjp%ok) then
        print *, "FAIL: fad_vjp: ", vjp%message
        error stop 1
    end if

    open (newunit=unit, file=dir//"/generated.f90", status="replace", action="write")
    write (unit, '(a)') vjp%code
    close (unit)
    open (newunit=unit, file=dir//"/driver.f90", status="replace", action="write")
    write (unit, '(a)') driver_text()
    close (unit)

    call execute_command_line("cd "//dir//" && gfortran -O2 -fopenmp -o run generated.f90 "// &
        "driver.f90 > build.log 2>&1", exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: generated code did not compile"
        call show_file(dir//"/build.log")
        error stop 1
    end if
    call execute_command_line("cd "//dir//" && OMP_NUM_THREADS=8 ./run > out.txt 2>&1", &
        exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: oracle mismatch"
        call show_file(dir//"/out.txt")
        error stop 1
    end if
    print *, "test_loop_invariant_adjoint_oracle: passed"

contains

    function driver_text() result(text)
        !! With seed r_b(i) = w(i): p_b = sum w u^2, u_b(i) = w(i) (2 p u(i) - cos u(i)).
        character(len=:), allocatable :: text

        text = &
            "program driver"//nl// &
            "    use resid_vjp_mod, only: resid_vjp"//nl// &
            "    implicit none"//nl// &
            "    integer, parameter :: n = 200000"//nl// &
            "    real(8) :: u(n), w(n), r(n), r_b(n), u_b(n), p, p_b, want"//nl// &
            "    integer :: i"//nl// &
            "    p = 1.3d0"//nl// &
            "    do i = 1, n"//nl// &
            "        u(i) = 0.5d0 + 1.0d-6*i"//nl// &
            "        w(i) = 1.0d0 + 1.0d-7*i"//nl// &
            "    end do"//nl// &
            "    r_b = w"//nl// &
            "    call resid_vjp(n, u, p, r, r_b, u_b, p_b)"//nl// &
            "    want = 0.0d0"//nl// &
            "    do i = 1, n"//nl// &
            "        want = want + w(i)*u(i)**2"//nl// &
            "    end do"//nl// &
            "    if (abs(p_b - want) > 1.0d-12*abs(want)) then"//nl// &
            "        print *, 'p_b', p_b, 'want', want"//nl// &
            "        error stop 1"//nl// &
            "    end if"//nl// &
            "    do i = 1, n"//nl// &
            "        want = w(i)*(2.0d0*p*u(i) - cos(u(i)))"//nl// &
            "        if (abs(u_b(i) - want) > 1.0d-14*max(1.0d0, abs(want))) then"//nl// &
            "            print *, 'u_b', i, u_b(i), 'want', want"//nl// &
            "            error stop 1"//nl// &
            "        end if"//nl// &
            "        if (abs(r(i) - (p*u(i)**2 - sin(u(i)))) > 1.0d-14) then"//nl// &
            "            print *, 'r', i, r(i)"//nl// &
            "            error stop 1"//nl// &
            "        end if"//nl// &
            "    end do"//nl// &
            "end program driver"//nl
    end function driver_text

    subroutine show_file(path)
        !! Echo a file to stdout, for failure diagnostics.
        character(len=*), intent(in) :: path
        integer :: unit, ios
        character(len=512) :: buf

        open (newunit=unit, file=path, status="old", action="read", iostat=ios)
        if (ios /= 0) return
        do
            read (unit, '(a)', iostat=ios) buf
            if (ios /= 0) exit
            print *, "    ", trim(buf)
        end do
        close (unit)
    end subroutine show_file

end program test_loop_invariant_adjoint_oracle
