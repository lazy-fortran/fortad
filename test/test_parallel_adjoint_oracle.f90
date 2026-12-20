program test_parallel_adjoint_oracle
    !! Adjoints and tangents of OpenMP loops are race-free: the adjoint of a
    !! stencil scatters into neighbouring elements and needs an array
    !! reduction. On four threads its gradient must match the analytic one,
    !! and fo lint must find nothing in the generated code.
    !!
    !! f(i) = z(i - 1) z(i + 1) - 2 z(i), with seed w = f_b, has the gradient
    !! z_b(k) = w(k + 1) z(k + 2) + w(k - 1) z(k - 2) - 2 w(k).
    use fortad, only: fad_vjp, fad_jvp, fad_result_t
    implicit none

    character(len=1), parameter :: nl = achar(10)
    type(fad_result_t) :: vjp, jvp, field_vjp, energy_vjp
    character(len=:), allocatable :: dir, stencil, field, energy
    integer :: stat, unit, probe

    dir = "build/oracle_parallel_adjoint"
    call execute_command_line("rm -rf "//dir//" && mkdir -p "//dir//"/lint/src", &
        exitstat=stat)
    stencil = &
        "subroutine stencil(n, z, f)"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: z(0:n + 1)"//nl// &
        "    real(8), intent(out) :: f(n)"//nl// &
        "    integer :: i"//nl// &
        "    !$omp parallel do"//nl// &
        "    do i = 1, n"//nl// &
        "        f(i) = z(i - 1)*z(i + 1) - 2*z(i)"//nl// &
        "    end do"//nl// &
        "    !$omp end parallel do"//nl// &
        "end subroutine stencil"//nl
    field = &
        "subroutine field(n, r, z, f)"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: r(n), z(n, 2)"//nl// &
        "    real(8), intent(out) :: f(n)"//nl// &
        "    integer :: i"//nl// &
        "    real(8) :: s"//nl// &
        "    !$omp parallel do private(s)"//nl// &
        "    do i = 1, n"//nl// &
        "        s = z(i, 1)*z(i, 2)"//nl// &
        "        f(i) = r(i)*sin(s)"//nl// &
        "    end do"//nl// &
        "    !$omp end parallel do"//nl// &
        "end subroutine field"//nl
    energy = &
        "subroutine energy(n, z, y)"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: z(n)"//nl// &
        "    real(8), intent(out) :: y"//nl// &
        "    integer :: i"//nl// &
        "    y = 0.0d0"//nl// &
        "    !$omp parallel do reduction(+:y)"//nl// &
        "    do i = 1, n"//nl// &
        "        y = y + z(i)*exp(-z(i)*z(i))"//nl// &
        "    end do"//nl// &
        "    !$omp end parallel do"//nl// &
        "end subroutine energy"//nl
    vjp = fad_vjp(stencil, ["z"], name="stencil_vjp", module_name="stencil_vjp_mod")
    jvp = fad_jvp(stencil, ["z"], name="stencil_jvp", module_name="stencil_jvp_mod")
    field_vjp = fad_vjp(field, ["z"], name="field_vjp", module_name="field_vjp_mod")
    energy_vjp = fad_vjp(energy, ["z"], name="energy_vjp", module_name="energy_vjp_mod")
    if (.not. (vjp%ok .and. jvp%ok .and. field_vjp%ok .and. energy_vjp%ok)) then
        print *, "FAIL: generation: ", vjp%message, jvp%message, field_vjp%message, &
            energy_vjp%message
        error stop 1
    end if

    call write_text(dir//"/lint/src/stencil_vjp.f90", vjp%code)
    call write_text(dir//"/lint/src/stencil_jvp.f90", jvp%code)
    call write_text(dir//"/lint/src/field_vjp.f90", field_vjp%code)
    call write_text(dir//"/lint/src/energy_vjp.f90", energy_vjp%code)
    call write_text(dir//"/lint/fpm.toml", 'name = "parallel_adjoint"'//nl)
    call write_text(dir//"/driver.f90", driver_text())
    call execute_command_line("cd "//dir//" && gfortran -O2 -fopenmp -o run "// &
        "lint/src/stencil_vjp.f90 driver.f90 > build.log 2>&1", exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: generated adjoint did not compile"
        call execute_command_line("cat "//dir//"/build.log")
        error stop 1
    end if
    call execute_command_line("cd "//dir//" && OMP_NUM_THREADS=4 ./run > out.txt 2>&1", &
        exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: adjoint on four threads differs from the analytic gradient"
        call execute_command_line("cat "//dir//"/out.txt")
        error stop 1
    end if

    stat = 1
    call execute_command_line("command -v fo > /dev/null 2>&1", exitstat=stat, &
        cmdstat=probe)
    if (probe == 0 .and. stat == 0) then
        call execute_command_line("cd "//dir//"/lint && fo lint --all > lint.txt 2>&1; "// &
            "grep -q 'no issues found' lint.txt", exitstat=stat)
        if (stat /= 0) then
            print *, "FAIL: fo lint reports findings in generated derivatives"
            call execute_command_line("cat "//dir//"/lint/lint.txt")
            error stop 1
        end if
    else
        print *, "SKIP: fo lint of generated derivatives needs fo on PATH"
    end if
    print *, "test_parallel_adjoint_oracle: passed"

contains

    subroutine write_text(path, text)
        character(len=*), intent(in) :: path, text

        open (newunit=unit, file=path, status="replace", action="write")
        write (unit, '(a)') text
        close (unit)
    end subroutine write_text

    function driver_text() result(text)
        character(len=:), allocatable :: text

        text = &
            "program driver"//nl// &
            "    use stencil_vjp_mod, only: stencil_vjp"//nl// &
            "    implicit none"//nl// &
            "    integer, parameter :: n = 20000"//nl// &
            "    real(8) :: z(0:n + 1), f(n), f_b(n), w(n), z_b(0:n + 1), want, err"//nl// &
            "    integer :: k"//nl// &
            "    do k = 0, n + 1"//nl// &
            "        z(k) = sin(0.37d0*k) + 0.1d0*k/n"//nl// &
            "    end do"//nl// &
            "    do k = 1, n"//nl// &
            "        w(k) = cos(0.11d0*k)"//nl// &
            "    end do"//nl// &
            "    f_b = w"//nl// &
            "    call stencil_vjp(n, z, f, f_b, z_b)"//nl// &
            "    err = 0.0d0"//nl// &
            "    do k = 0, n + 1"//nl// &
            "        want = 0.0d0"//nl// &
            "        if (k + 1 <= n) want = want + w(k + 1)*z(k + 2)"//nl// &
            "        if (k - 1 >= 1) want = want + w(k - 1)*z(k - 2)"//nl// &
            "        if (k >= 1 .and. k <= n) want = want - 2*w(k)"//nl// &
            "        err = max(err, abs(z_b(k) - want))"//nl// &
            "    end do"//nl// &
            "    if (err > 1.0d-13) then"//nl// &
            "        print *, 'max error', err"//nl// &
            "        error stop 1"//nl// &
            "    end if"//nl// &
            "end program driver"//nl
    end function driver_text
end program test_parallel_adjoint_oracle
