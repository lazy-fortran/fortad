program test_op_oracle
    !! The C entry points of fad_op against closed forms.
    !!
    !! Two operations are generated, compiled with a driver that calls only
    !! their bind(c) entry points, and run on four OpenMP threads:
    !!
    !!   resid(n, u, p, r):       r(i) = p u(i)^2 - sin u(i)
    !!   field(n, m, a, s, b, e): b(i,j) = s a(i,j)^2,  e = s^2
    !!
    !! With input tangents (du, dp), output cotangents (w, c) and closed-form
    !! derivatives the driver checks value, JVP and VJP, the summed VJP of the
    !! two outputs of field, the adjoint identity <w, J du> = <J^T w, du>, that
    !! inputs, tangents and cotangents are unchanged, and the description.
    use fortad_op, only: fad_op
    use fortad, only: fad_result_t
    implicit none

    character(len=1), parameter :: nl = achar(10)
    type(fad_result_t) :: resid, field, refused
    character(len=:), allocatable :: dir
    integer :: stat, unit

    dir = "build/oracle_op"
    call execute_command_line("mkdir -p "//dir, exitstat=stat)

    resid = fad_op( &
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
    field = fad_op( &
        "subroutine field(n, m, a, s, b, e)"//nl// &
        "    implicit none"//nl// &
        "    integer, intent(in) :: n, m"//nl// &
        "    real(8), intent(in) :: a(n, m), s"//nl// &
        "    real(8), intent(out) :: b(n, m), e"//nl// &
        "    integer :: i, j"//nl// &
        "    do j = 1, m"//nl// &
        "        do i = 1, n"//nl// &
        "            b(i, j) = s*a(i, j)**2"//nl// &
        "        end do"//nl// &
        "    end do"//nl// &
        "    e = s*s"//nl// &
        "end subroutine field"//nl)
    call require(field, "field")

    refused = fad_op( &
        "subroutine bad(x, y)"//nl// &
        "    implicit none"//nl// &
        "    real(8), intent(inout) :: x"//nl// &
        "    real(8), intent(out) :: y"//nl// &
        "    y = x"//nl// &
        "end subroutine bad"//nl)
    if (refused%ok .or. index(refused%message, "argument x of bad") == 0 .or. &
        index(refused%message, "intent(in) or intent(out)") == 0) then
        print *, "FAIL: intent(inout) was not refused by name: ", refused%message
        error stop 1
    end if
    refused = fad_op( &
        "subroutine bad(x, y)"//nl// &
        "    implicit none"//nl// &
        "    real(8), intent(in) :: x(:)"//nl// &
        "    real(8), intent(out) :: y"//nl// &
        "    y = x(1)"//nl// &
        "end subroutine bad"//nl)
    if (refused%ok .or. index(refused%message, "explicit extents") == 0) then
        print *, "FAIL: assumed shape was not refused: ", refused%message
        error stop 1
    end if

    open (newunit=unit, file=dir//"/generated.f90", status="replace", action="write")
    write (unit, '(a)') resid%code
    write (unit, '(a)') field%code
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
    print *, "test_op_oracle: passed"

contains

    subroutine require(res, name)
        type(fad_result_t), intent(in) :: res
        character(len=*), intent(in) :: name
        if (.not. res%ok) then
            print *, "FAIL: fad_op ", name, ": ", res%message
            error stop 1
        end if
    end subroutine require

    function driver_text() result(text)
        character(len=:), allocatable :: text

        text = &
            "program driver"//nl// &
            "    use, intrinsic :: iso_c_binding"//nl// &
            "    use resid_op, only: resid_value, resid_jvp, resid_vjp, resid_describe"//nl// &
            "    use field_op, only: field_value, field_jvp, field_vjp"//nl// &
            "    implicit none"//nl// &
            "    integer, parameter :: n = 1000, m = 3"//nl// &
            "    real(c_double), target :: u(n), p, du(n), dp, r(n), dr(n), w(n)"//nl// &
            "    real(c_double), target :: ub(n), pb, u0(n), w0(n)"//nl// &
            "    real(c_double), target :: a(n, m), s, da(n, m), ds, b(n, m), db(n, m)"//nl// &
            "    real(c_double), target :: e, de, wb(n, m), we, ab(n, m), sb, wb0(n, m)"//nl// &
            "    integer(c_int64_t) :: ints(2)"//nl// &
            "    character(kind=c_char) :: message(256), text(512)"//nl// &
            "    integer(c_size_t) :: required"//nl// &
            "    real(c_double) :: want, lhs, rhs"//nl// &
            "    integer :: i, j"//nl// &
            "    logical :: bad"//nl// &
            "    bad = .false."//nl// &
            "    p = 1.3d0; dp = -0.7d0"//nl// &
            "    do i = 1, n"//nl// &
            "        u(i) = 0.5d0 + 1.0d-3*i; du(i) = cos(0.01d0*i); w(i) = 1.0d0 + 1.0d-4*i"//nl// &
            "    end do"//nl// &
            "    u0 = u; w0 = w"//nl// &
            "    ints(1) = n"//nl// &
            "    if (resid_value(ints, [c_loc(u), c_loc(p)], [c_loc(r)], message, 256_c_size_t) /= 0) bad = .true."//nl// &
            "    if (resid_jvp(ints, [c_loc(u), c_loc(p)], [c_loc(du), c_loc(dp)], [c_loc(r)], [c_loc(dr)], &"//nl// &
            "        message, 256_c_size_t) /= 0) bad = .true."//nl// &
            "    if (resid_vjp(ints, [c_loc(u), c_loc(p)], [c_loc(w)], [c_loc(ub), c_loc(pb)], &"//nl// &
            "        message, 256_c_size_t) /= 0) bad = .true."//nl// &
            "    do i = 1, n"//nl// &
            "        if (abs(r(i) - (p*u(i)**2 - sin(u(i)))) > 1.0d-14) then"//nl// &
            "            print *, 'value', i; bad = .true.; exit"//nl// &
            "        end if"//nl// &
            "        want = (2*p*u(i) - cos(u(i)))*du(i) + u(i)**2*dp"//nl// &
            "        if (abs(dr(i) - want) > 1.0d-13*max(1.0d0, abs(want))) then"//nl// &
            "            print *, 'jvp', i, dr(i), want; bad = .true.; exit"//nl// &
            "        end if"//nl// &
            "        want = w(i)*(2*p*u(i) - cos(u(i)))"//nl// &
            "        if (abs(ub(i) - want) > 1.0d-13*max(1.0d0, abs(want))) then"//nl// &
            "            print *, 'vjp u', i, ub(i), want; bad = .true.; exit"//nl// &
            "        end if"//nl// &
            "    end do"//nl// &
            "    want = sum(w*u**2)"//nl// &
            "    if (abs(pb - want) > 1.0d-12*abs(want)) then"//nl// &
            "        print *, 'vjp p', pb, want; bad = .true."//nl// &
            "    end if"//nl// &
            "    lhs = sum(w*dr); rhs = sum(ub*du) + pb*dp"//nl// &
            "    if (abs(lhs - rhs) > 1.0d-12*abs(lhs)) then"//nl// &
            "        print *, 'adjoint identity', lhs, rhs; bad = .true."//nl// &
            "    end if"//nl// &
            "    if (any(u /= u0) .or. any(w /= w0)) then"//nl// &
            "        print *, 'input or cotangent modified'; bad = .true."//nl// &
            "    end if"//nl// &
            "    if (resid_describe(text, 4_c_size_t, required) == 0 .or. required < 40) then"//nl// &
            "        print *, 'describe ignored a small buffer'; bad = .true."//nl// &
            "    end if"//nl// &
            "    if (resid_describe(text, 512_c_size_t, required) /= 0) bad = .true."//nl// &
            "    if (transfer(text(1:13), 'abcdefghijklm') /= 'fortad.op.v1'//achar(10)) then"//nl// &
            "        print *, 'describe header'; bad = .true."//nl// &
            "    end if"//nl// &
            "    s = 0.8d0; ds = 0.3d0; we = -1.5d0"//nl// &
            "    do j = 1, m"//nl// &
            "        do i = 1, n"//nl// &
            "            a(i, j) = sin(0.1d0*i + j); da(i, j) = 0.5d0 - 1.0d-3*i*j"//nl// &
            "            wb(i, j) = cos(0.2d0*i - j)"//nl// &
            "        end do"//nl// &
            "    end do"//nl// &
            "    wb0 = wb"//nl// &
            "    ints = [int(n, c_int64_t), int(m, c_int64_t)]"//nl// &
            "    if (field_value(ints, [c_loc(a), c_loc(s)], [c_loc(b), c_loc(e)], message, &"//nl// &
            "        256_c_size_t) /= 0) bad = .true."//nl// &
            "    if (field_jvp(ints, [c_loc(a), c_loc(s)], [c_loc(da), c_loc(ds)], [c_loc(b), c_loc(e)], &"//nl// &
            "        [c_loc(db), c_loc(de)], message, 256_c_size_t) /= 0) bad = .true."//nl// &
            "    if (field_vjp(ints, [c_loc(a), c_loc(s)], [c_loc(wb), c_loc(we)], [c_loc(ab), c_loc(sb)], &"//nl// &
            "        message, 256_c_size_t) /= 0) bad = .true."//nl// &
            "    if (maxval(abs(b - s*a**2)) > 1.0d-15 .or. abs(e - s*s) > 1.0d-15) then"//nl// &
            "        print *, 'field value'; bad = .true."//nl// &
            "    end if"//nl// &
            "    if (maxval(abs(db - (ds*a**2 + 2*s*a*da))) > 1.0d-14 .or. abs(de - 2*s*ds) > 1.0d-15) then"//nl// &
            "        print *, 'field jvp'; bad = .true."//nl// &
            "    end if"//nl// &
            "    if (maxval(abs(ab - 2*s*a*wb)) > 1.0d-14) then"//nl// &
            "        print *, 'field vjp a'; bad = .true."//nl// &
            "    end if"//nl// &
            "    want = sum(wb*a**2) + 2*s*we"//nl// &
            "    if (abs(sb - want) > 1.0d-12*abs(want)) then"//nl// &
            "        print *, 'field vjp s (sum over both outputs)', sb, want; bad = .true."//nl// &
            "    end if"//nl// &
            "    if (any(wb /= wb0)) then"//nl// &
            "        print *, 'field cotangent modified'; bad = .true."//nl// &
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

end program test_op_oracle
