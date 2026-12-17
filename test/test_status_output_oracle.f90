program test_status_output_oracle
    !! An integer status argument is an output of the generated VJP.
    !!
    !! The status is set in the primal, in a branch, in a branch inside a
    !! loop, and by a rule routine in the forward and in the reverse sweep. The
    !! sweep once renamed it into SSA locals whose stores dead-code elimination
    !! removed, so the caller's status was never assigned, and the rule's
    !! reverse call wrote a local. Without a named dependent, the integer
    !! status was also chosen as the dependent. The routine also left empty
    !! IF blocks, on which lowering the generated code again crashed.
    use fortad, only: fad_vjp, fad_roundtrip, fad_add_call_rule, &
        fad_clear_rules, fad_result_t
    implicit none

    character(len=1), parameter :: nl = achar(10)
    character(len=*), parameter :: dir = "build/oracle_status_output"
    type(fad_result_t) :: checked, looped, scaled, again
    integer :: stat, unit

    call execute_command_line("mkdir -p "//dir, exitstat=stat)

    checked = fad_vjp( &
        "subroutine checked(n, x, y, info)"//nl// &
        "    implicit none"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: x(n)"//nl// &
        "    real(8), intent(out) :: y(n)"//nl// &
        "    integer, intent(out) :: info"//nl// &
        "    integer :: i"//nl// &
        "    info = 0"//nl// &
        "    if (x(1) < 0.0d0) then"//nl// &
        "        info = 1"//nl// &
        "    end if"//nl// &
        "    do i = 1, n"//nl// &
        "        y(i) = sqrt(abs(x(i)))"//nl// &
        "    end do"//nl// &
        "end subroutine checked"//nl, ["x"], name="checked_vjp")
    call require(checked, "checked")
    again = fad_roundtrip(checked%code)
    if (.not. again%ok) then
        print *, "FAIL: the generated VJP does not lower again: ", again%message
        error stop 1
    end if

    looped = fad_vjp( &
        "subroutine looped(n, x, y, info)"//nl// &
        "    implicit none"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: x(n)"//nl// &
        "    real(8), intent(out) :: y(n)"//nl// &
        "    integer, intent(inout) :: info"//nl// &
        "    integer :: i"//nl// &
        "    do i = 1, n"//nl// &
        "        if (x(i) > 1.0d0) then"//nl// &
        "            info = 1"//nl// &
        "            y(i) = 1.0d0"//nl// &
        "        else"//nl// &
        "            y(i) = x(i)**2"//nl// &
        "        end if"//nl// &
        "    end do"//nl// &
        "end subroutine looped"//nl, ["x"], name="looped_vjp")
    call require(looped, "looped")

    call fad_clear_rules()
    call fad_add_call_rule("twice", 4, &
        tangent=[character(len=64) :: "call twice_tangent($1, $2d, $3d, $4)"], &
        adjoint=[character(len=64) :: "call twice_adjoint($1, $3b, $2b, $4)"], &
        stat=stat)
    if (stat /= 0) error stop "rule registration failed"
    scaled = fad_vjp( &
        "subroutine scale(n, x, y, info)"//nl// &
        "    implicit none"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: x(n)"//nl// &
        "    real(8), intent(out) :: y(n)"//nl// &
        "    integer, intent(out) :: info"//nl// &
        "    info = 0"//nl// &
        "    call twice(n, x, y, info)"//nl// &
        "end subroutine scale"//nl, ["x"], name="scale_vjp")
    call fad_clear_rules()
    call require(scaled, "scale")

    open (newunit=unit, file=dir//"/generated.f90", status="replace", action="write")
    write (unit, '(a)') &
        "module status_vjp"//nl// &
        "    implicit none"//nl// &
        "contains"//nl// &
        checked%code//nl//looped%code//nl//scaled%code//nl// &
        "end module status_vjp"//nl// &
        "subroutine twice(n, x, y, info)"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: x(n)"//nl// &
        "    real(8), intent(out) :: y(n)"//nl// &
        "    integer, intent(inout) :: info"//nl// &
        "    y = 2.0d0*x"//nl// &
        "    if (any(x > 100.0d0)) info = 2"//nl// &
        "end subroutine twice"//nl// &
        "subroutine twice_adjoint(n, y_b, x_b, info)"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: y_b(n)"//nl// &
        "    real(8), intent(inout) :: x_b(n)"//nl// &
        "    integer, intent(inout) :: info"//nl// &
        "    x_b = x_b + 2.0d0*y_b"//nl// &
        "    if (any(y_b > 100.0d0)) info = 3"//nl// &
        "end subroutine twice_adjoint"//nl
    close (unit)
    open (newunit=unit, file=dir//"/driver.f90", status="replace", action="write")
    write (unit, '(a)') &
        "program driver"//nl// &
        "    use status_vjp, only: checked_vjp, looped_vjp, scale_vjp"//nl// &
        "    implicit none"//nl// &
        "    real(8) :: x(3), y(3), y_b(3), x_b(3), want(3)"//nl// &
        "    integer :: info"//nl// &
        "    x = [0.5d0, 2.0d0, 3.0d0]"//nl// &
        "    y_b = [1.0d0, 2.0d0, 3.0d0]"//nl// &
        "    want = y_b/(2*sqrt(x))"//nl// &
        "    info = -7"//nl// &
        "    call checked_vjp(3, x, y, info, y_b, x_b)"//nl// &
        "    call expect('checked', info, 0, x_b, want)"//nl// &
        "    x(1) = -0.5d0"//nl// &
        "    y_b = [1.0d0, 2.0d0, 3.0d0]"//nl// &
        "    want(1) = -y_b(1)/(2*sqrt(0.5d0))"//nl// &
        "    call checked_vjp(3, x, y, info, y_b, x_b)"//nl// &
        "    call expect('checked in branch', info, 1, x_b, want)"//nl// &
        "    x = [0.5d0, 0.25d0, 0.75d0]"//nl// &
        "    y_b = [1.0d0, 2.0d0, 3.0d0]"//nl// &
        "    want = 2*x*y_b"//nl// &
        "    info = 0"//nl// &
        "    call looped_vjp(3, x, y, info, y_b, x_b)"//nl// &
        "    call expect('looped', info, 0, x_b, want)"//nl// &
        "    x(2) = 1.5d0"//nl// &
        "    y_b = [1.0d0, 2.0d0, 3.0d0]"//nl// &
        "    want(2) = 0.0d0"//nl// &
        "    call looped_vjp(3, x, y, info, y_b, x_b)"//nl// &
        "    call expect('looped in branch', info, 1, x_b, want)"//nl// &
        "    x = [0.5d0, 2.0d0, 3.0d0]"//nl// &
        "    y_b = [1.0d0, 2.0d0, 3.0d0]"//nl// &
        "    call scale_vjp(3, x, y, info, y_b, x_b)"//nl// &
        "    call expect('scale', info, 0, x_b, 2*[1.0d0, 2.0d0, 3.0d0])"//nl// &
        "    x(3) = 300.0d0"//nl// &
        "    call scale_vjp(3, x, y, info, y_b, x_b)"//nl// &
        "    call expect('scale forward', info, 2, x_b, 2*[1.0d0, 2.0d0, 3.0d0])"//nl// &
        "    x(3) = 3.0d0"//nl// &
        "    y_b = [1.0d0, 200.0d0, 3.0d0]"//nl// &
        "    call scale_vjp(3, x, y, info, y_b, x_b)"//nl// &
        "    call expect('scale reverse', info, 3, x_b, 2*[1.0d0, 200.0d0, 3.0d0])"//nl// &
        "contains"//nl// &
        "    subroutine expect(label, info, info_want, x_b, x_b_want)"//nl// &
        "        character(len=*), intent(in) :: label"//nl// &
        "        integer, intent(in) :: info, info_want"//nl// &
        "        real(8), intent(in) :: x_b(:), x_b_want(:)"//nl// &
        "        if (info /= info_want .or. any(abs(x_b - x_b_want) > 1.0d-14)) then"//nl// &
        "            print *, label, info, info_want, x_b, x_b_want"//nl// &
        "            error stop 1"//nl// &
        "        end if"//nl// &
        "    end subroutine expect"//nl// &
        "end program driver"//nl
    close (unit)
    call execute_command_line("cd "//dir//" && gfortran -O2 -o run generated.f90 "// &
        "driver.f90 > build.log 2>&1", exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: generated code did not compile"
        call execute_command_line("cat "//dir//"/build.log")
        error stop 1
    end if
    call execute_command_line("cd "//dir//" && ./run > out.txt 2>&1", exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: status or gradient"
        call execute_command_line("cat "//dir//"/out.txt")
        error stop 1
    end if
    print *, "test_status_output_oracle: passed"

contains

    subroutine require(res, label)
        type(fad_result_t), intent(in) :: res
        character(len=*), intent(in) :: label

        if (res%ok) return
        print *, "FAIL: fad_vjp ", label, ": ", res%message
        error stop 1
    end subroutine require

end program test_status_output_oracle
