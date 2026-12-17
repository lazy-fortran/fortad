program test_call_rule_dependent_oracle
    !! The reverse derivative through a registered call rule whose output is
    !! the dependent itself.
    !!
    !! scale(n, x, y) calls an opaque twice(n, x, y), y = 2 x, with the rule
    !! x_b += 2 y_b. The sweep once cleared the adjoints of all real actuals
    !! of the call before applying the rule, the dependent's included. That
    !! cleared the incoming seed y_b and every gradient was silently zero.
    !! The gradient-only routine once dropped the declaration of y, which the
    !! rule's primal call still writes, and did not compile.
    use fortad, only: fad_vjp, fad_add_call_rule, fad_clear_rules, fad_result_t
    implicit none

    character(len=1), parameter :: nl = achar(10)
    character(len=*), parameter :: scale = &
        "subroutine scale(n, x, y)"//nl// &
        "    implicit none"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: x(n)"//nl// &
        "    real(8), intent(out) :: y(n)"//nl// &
        "    call twice(n, x, y)"//nl// &
        "end subroutine scale"//nl
    type(fad_result_t) :: vjp, grad
    character(len=:), allocatable :: dir
    integer :: stat, unit

    dir = "build/oracle_call_rule_dependent"
    call execute_command_line("mkdir -p "//dir, exitstat=stat)
    call fad_clear_rules()
    call fad_add_call_rule("twice", 3, &
        tangent=[character(len=64) :: "call twice($1, $2d, $3d)"], &
        adjoint=[character(len=64) :: "call twice_adjoint($1, $3b, $2b)"], stat=stat)
    if (stat /= 0) error stop "rule registration failed"
    vjp = fad_vjp(scale, ["x"], name="scale_vjp", module_name="scale_vjp_mod")
    grad = fad_vjp(scale, ["x"], name="scale_grad", module_name="scale_grad_mod", &
        with_primal=.false.)
    call fad_clear_rules()
    if (.not. vjp%ok) then
        print *, "FAIL: fad_vjp: ", vjp%message
        error stop 1
    end if
    if (.not. grad%ok) then
        print *, "FAIL: gradient-only fad_vjp: ", grad%message
        error stop 1
    end if

    open (newunit=unit, file=dir//"/generated.f90", status="replace", action="write")
    write (unit, '(a)') &
        "subroutine twice(n, x, y)"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: x(n)"//nl// &
        "    real(8), intent(out) :: y(n)"//nl// &
        "    y = 2.0d0*x"//nl// &
        "end subroutine twice"//nl// &
        "subroutine twice_adjoint(n, y_b, x_b)"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: y_b(n)"//nl// &
        "    real(8), intent(inout) :: x_b(n)"//nl// &
        "    x_b = x_b + 2.0d0*y_b"//nl// &
        "end subroutine twice_adjoint"//nl
    write (unit, '(a)') vjp%code
    write (unit, '(a)') grad%code
    close (unit)
    open (newunit=unit, file=dir//"/driver.f90", status="replace", action="write")
    write (unit, '(a)') &
        "program driver"//nl// &
        "    use scale_vjp_mod, only: scale_vjp"//nl// &
        "    use scale_grad_mod, only: scale_grad"//nl// &
        "    implicit none"//nl// &
        "    real(8) :: x(4), y(4), y_b(4), x_b(4), g_b(4)"//nl// &
        "    x = [1.0d0, -2.0d0, 0.5d0, 3.0d0]"//nl// &
        "    y_b = [1.0d0, 2.0d0, -1.0d0, 0.25d0]"//nl// &
        "    call scale_vjp(4, x, y, y_b, x_b)"//nl// &
        "    if (any(abs(y - 2*x) > 0.0d0)) error stop 'value'"//nl// &
        "    if (any(abs(x_b - 2*[1.0d0, 2.0d0, -1.0d0, 0.25d0]) > 0.0d0)) then"//nl// &
        "        print *, 'x_b', x_b"//nl// &
        "        error stop 1"//nl// &
        "    end if"//nl// &
        "    call scale_grad(4, x, y_b, g_b)"//nl// &
        "    if (any(abs(g_b - x_b) > 0.0d0)) then"//nl// &
        "        print *, 'g_b', g_b"//nl// &
        "        error stop 2"//nl// &
        "    end if"//nl// &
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
        print *, "FAIL: gradient through the rule"
        call execute_command_line("cat "//dir//"/out.txt")
        error stop 1
    end if
    print *, "test_call_rule_dependent_oracle: passed"
end program test_call_rule_dependent_oracle
