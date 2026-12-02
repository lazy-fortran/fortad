program test_batch_adjoint_oracle
    !! Gradient and Hessian of a batched energy density against central
    !! differences.
    !!
    !! The kernel is MILCA's CEMV energy density with quadratic profiles in
    !! s = x^2 + y^2 (MIT, MILCA contributors). Its reverse loop body assigns
    !! more than 64 scalars and accumulates the same adjoint term twice into
    !! one variable, from `(1 - s)*(1 - s)`. Both once produced a gradient
    !! that was silently wrong in its x and y components. The Hessian is the
    !! forward pass over that adjoint, whose own temporaries must not be
    !! reused by the second pass.
    !!
    !! The batch loop of both products carries OpenMP directives. Run on four
    !! threads, a long batch must reproduce the serial products: the gradient
    !! of the directive-free adjoint, and its forward pass composed by hand.
    !! A primal whose loop carries its own OpenMP directive gives the same
    !! tangent and Hessian.
    use fortad, only: fad_vjp, fad_jvp, fad_hvp, fad_result_t
    implicit none

    character(len=1), parameter :: nl = achar(10)
    type(fad_result_t) :: vjp, hvp, vjp_serial, hvp_hand
    type(fad_result_t) :: jvp, jvp_omp, hvp_omp, refused
    character(len=:), allocatable :: source_omp
    character(len=:), allocatable :: dir, source, adjoint
    integer :: stat, unit, failures

    failures = 0
    dir = "build/oracle_batch_adjoint"
    call execute_command_line("mkdir -p "//dir, exitstat=stat)

    source = &
        "subroutine energy(n, r, z, y)"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: r(n), z(n, 8)"//nl// &
        "    real(8), intent(out) :: y"//nl// &
        "    integer :: i"//nl// &
        "    real(8) :: x, yy, x_r, x_p, x_z, y_r, y_p, y_z, s, tau, gp, pres, w"//nl// &
        "    y = 0.0d0"//nl// &
        "    do i = 1, n"//nl// &
        "        x = z(i, 1)"//nl// &
        "        yy = z(i, 2)"//nl// &
        "        x_r = z(i, 3)"//nl// &
        "        x_p = z(i, 4)"//nl// &
        "        x_z = z(i, 5)"//nl// &
        "        y_r = z(i, 6)"//nl// &
        "        y_p = z(i, 7)"//nl// &
        "        y_z = z(i, 8)"//nl// &
        "        s = x*x + yy*yy"//nl// &
        "        tau = -1.0d0 - 0.2d0*s + 0.05d0*s*s"//nl// &
        "        gp = -0.4d0 - 0.3d0*s + 0.1d0*s*s"//nl// &
        "        pres = 0.08d0*(1.0d0 - s)*(1.0d0 - s)"//nl// &
        "        w = r(i)*(-pres + ((tau*(-x_r*y_z + x_z*y_r))**2 &"//nl// &
        "            + (-gp*(x*x_r + yy*y_r)*2/r(i) + tau*(-x_p*y_r + x_r*y_p))**2 &"//nl// &
        "            + (gp*(x*x_z + yy*y_z)*2/r(i) + tau*(x_p*y_z - x_z*y_p))**2)/2.0d0)"//nl// &
        "        y = y + w"//nl// &
        "    end do"//nl// &
        "end subroutine energy"//nl

    vjp = fad_vjp(source, ["z"], name="energy_vjp")
    if (.not. vjp%ok) then
        print *, "FAIL: vjp generation failed: ", vjp%message
        error stop 1
    end if
    hvp = fad_hvp(source, ["z"], name="energy_hvp")
    if (.not. hvp%ok) then
        print *, "FAIL: hvp generation failed: ", hvp%message
        error stop 1
    end if
    vjp_serial = fad_vjp(source, ["z"], name="energy_vjp_serial")
    if (.not. vjp_serial%ok) then
        print *, "FAIL: serial vjp generation failed: ", vjp_serial%message
        error stop 1
    end if
    adjoint = without_directives(vjp_serial%code)
    hvp_hand = fad_jvp(adjoint, ["z"], name="energy_hvp_hand")
    if (.not. hvp_hand%ok) then
        print *, "FAIL: forward pass over the serial adjoint failed: ", &
            hvp_hand%message
        error stop 1
    end if

    source_omp = with_directive(source, &
        "    !$omp parallel do reduction(+:y) private(x, yy, s, w)")
    jvp = fad_jvp(source, ["z"], name="energy_jvp")
    jvp_omp = fad_jvp(source_omp, ["z"], name="energy_jvp_omp")
    hvp_omp = fad_hvp(source_omp, ["z"], name="energy_hvp_omp")
    if (.not. (jvp%ok .and. jvp_omp%ok .and. hvp_omp%ok)) then
        print *, "FAIL: products of the OpenMP primal failed: ", jvp_omp%message, &
            hvp_omp%message
        error stop 1
    end if
    refused = fad_hvp(with_directive(source, "    !$omp parallel do schedule(static)"), &
        ["z"])
    if (refused%ok .or. index(refused%message, "'schedule'") == 0) then
        print *, "FAIL: a dropped schedule clause was not refused by name"
        error stop 1
    end if

    open (newunit=unit, file=dir//"/generated.f90", status="replace", action="write")
    write (unit, '(a)') source
    write (unit, '(a)') vjp%code
    write (unit, '(a)') hvp%code
    write (unit, '(a)') adjoint
    write (unit, '(a)') hvp_hand%code
    write (unit, '(a)') jvp%code
    write (unit, '(a)') jvp_omp%code
    write (unit, '(a)') hvp_omp%code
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
    call execute_command_line("cd "//dir//" && OMP_NUM_THREADS=4 ./run > out.txt 2>&1", &
        exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: oracle mismatch"
        call show_file(dir//"/out.txt")
        error stop 1
    end if
    print *, "test_batch_adjoint_oracle: passed"

contains

    function with_directive(code, directive) result(out)
        !! CODE with DIRECTIVE on the line before its loop.
        character(len=*), intent(in) :: code, directive
        character(len=:), allocatable :: out
        integer :: at

        at = index(code, "    do i = 1, n")
        out = code(:at - 1)//directive//nl//code(at:)
    end function with_directive

    function without_directives(code) result(out)
        character(len=*), intent(in) :: code
        character(len=:), allocatable :: out, line
        integer :: start, stop_at

        out = ""
        start = 1
        do while (start <= len(code))
            stop_at = index(code(start:), nl)
            if (stop_at == 0) then
                stop_at = len(code)
            else
                stop_at = start + stop_at - 1
            end if
            line = code(start:stop_at)
            if (index(adjustl(line), "!$omp") /= 1 .and. &
                index(adjustl(line), "!$acc") /= 1) out = out//line
            start = stop_at + 1
        end do
    end function without_directives

    function driver_text() result(text)
        !! Every gradient entry and Hessian column of two points against
        !! central differences of the primal and of the gradient.
        character(len=:), allocatable :: text

        text = &
            "program driver"//nl// &
            "    implicit none"//nl// &
            "    integer, parameter :: n = 2"//nl// &
            "    real(8) :: r(n), z(n, 8), zp(n, 8), g(n, 8), gp(n, 8), gm(n, 8)"//nl// &
            "    real(8) :: dz(n, 8), hd(n, 8), gb(n, 8), y, yp, ym, yd, h, fd"//nl// &
            "    integer, parameter :: m = 20000"//nl// &
            "    real(8), allocatable :: rm(:), zm(:, :), dm(:, :), g1(:, :), g2(:, :)"//nl// &
            "    real(8), allocatable :: h1(:, :), h2(:, :)"//nl// &
            "    real(8) :: y2, yd2"//nl// &
            "    integer :: i, j"//nl// &
            "    logical :: bad"//nl// &
            "    bad = .false."//nl// &
            "    r = [1.4d0, 1.7d0]"//nl// &
            "    do j = 1, 8"//nl// &
            "        z(1, j) = 0.1d0*j - 0.35d0"//nl// &
            "        z(2, j) = 0.05d0*j + 0.1d0"//nl// &
            "    end do"//nl// &
            "    call energy_vjp(n, r, z, y, 1.0d0, g)"//nl// &
            "    h = 1.0d-6"//nl// &
            "    do i = 1, n"//nl// &
            "        do j = 1, 8"//nl// &
            "            zp = z"//nl// &
            "            zp(i, j) = z(i, j) + h"//nl// &
            "            call energy(n, r, zp, yp)"//nl// &
            "            zp(i, j) = z(i, j) - h"//nl// &
            "            call energy(n, r, zp, ym)"//nl// &
            "            fd = (yp - ym)/(2*h)"//nl// &
            "            if (abs(fd - g(i, j)) > 1.0d-7*max(1.0d0, abs(fd))) then"//nl// &
            "                print *, 'gradient', i, j, g(i, j), fd"//nl// &
            "                bad = .true."//nl// &
            "            end if"//nl// &
            "        end do"//nl// &
            "    end do"//nl// &
            "    h = 1.0d-5"//nl// &
            "    do j = 1, 8"//nl// &
            "        dz = 0.0d0"//nl// &
            "        dz(:, j) = 1.0d0"//nl// &
            "        call energy_hvp(n, r, z, dz, y, yd, 1.0d0, gb, hd)"//nl// &
            "        zp = z"//nl// &
            "        zp(:, j) = z(:, j) + h"//nl// &
            "        call energy_vjp(n, r, zp, y, 1.0d0, gp)"//nl// &
            "        zp(:, j) = z(:, j) - h"//nl// &
            "        call energy_vjp(n, r, zp, y, 1.0d0, gm)"//nl// &
            "        if (maxval(abs(gb - g)) > 1.0d-12) then"//nl// &
            "            print *, 'gradient from the Hessian pass', j"//nl// &
            "            bad = .true."//nl// &
            "        end if"//nl// &
            "        if (maxval(abs((gp - gm)/(2*h) - hd)) > 1.0d-6) then"//nl// &
            "            print *, 'Hessian column', j, maxval(abs((gp - gm)/(2*h) - hd))"//nl// &
            "            bad = .true."//nl// &
            "        end if"//nl// &
            "    end do"//nl// &
            "    allocate (rm(m), zm(m, 8), dm(m, 8), g1(m, 8), g2(m, 8), h1(m, 8), &"//nl// &
            "        h2(m, 8))"//nl// &
            "    do i = 1, m"//nl// &
            "        rm(i) = 1.5d0 + 0.3d0*cos(0.1d0*i)"//nl// &
            "        do j = 1, 8"//nl// &
            "            zm(i, j) = 0.4d0*sin(1.3d0*i + 0.7d0*j)"//nl// &
            "            dm(i, j) = cos(0.9d0*i - 0.3d0*j)"//nl// &
            "        end do"//nl// &
            "    end do"//nl// &
            "    call energy_vjp(m, rm, zm, y, 1.0d0, g1)"//nl// &
            "    call energy_vjp_serial(m, rm, zm, y2, 1.0d0, g2)"//nl// &
            "    if (maxval(abs(g1 - g2)) > 1.0d-13*maxval(abs(g2)) .or. &"//nl// &
            "        abs(y - y2) > 1.0d-12*abs(y2)) then"//nl// &
            "        print *, 'threaded gradient', abs(y - y2), maxval(abs(g1 - g2))"//nl// &
            "        bad = .true."//nl// &
            "    end if"//nl// &
            "    call energy_hvp(m, rm, zm, dm, y, yd, 1.0d0, g1, h1)"//nl// &
            "    call energy_hvp_hand(m, rm, zm, dm, y2, yd2, 1.0d0, g2, h2)"//nl// &
            "    if (maxval(abs(h1 - h2)) > 1.0d-13*maxval(abs(h2)) .or. &"//nl// &
            "        abs(yd - yd2) > 1.0d-12*abs(yd2)) then"//nl// &
            "        print *, 'threaded Hessian', abs(yd - yd2), maxval(abs(h1 - h2))"//nl// &
            "        bad = .true."//nl// &
            "    end if"//nl// &
            "    call energy_hvp_omp(m, rm, zm, dm, y, yd, 1.0d0, g1, h1)"//nl// &
            "    if (maxval(abs(h1 - h2)) > 1.0d-13*maxval(abs(h2)) .or. &"//nl// &
            "        abs(yd - yd2) > 1.0d-12*abs(yd2)) then"//nl// &
            "        print *, 'Hessian of the OpenMP primal', maxval(abs(h1 - h2))"//nl// &
            "        bad = .true."//nl// &
            "    end if"//nl// &
            "    call energy_jvp(m, rm, zm, dm, y2, yd2)"//nl// &
            "    call energy_jvp_omp(m, rm, zm, dm, y, yd)"//nl// &
            "    if (abs(y - y2) > 1.0d-12*abs(y2) .or. abs(yd - yd2) > 1.0d-12*abs(yd2)) then"//nl// &
            "        print *, 'tangent of the OpenMP primal', abs(y - y2), abs(yd - yd2)"//nl// &
            "        bad = .true."//nl// &
            "    end if"//nl// &
            "    if (bad) error stop 1"//nl// &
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

end program test_batch_adjoint_oracle
