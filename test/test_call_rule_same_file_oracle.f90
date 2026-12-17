program test_call_rule_same_file_oracle
    !! A registered call rule takes precedence over a callee defined in the
    !! same source, so a library can keep its derivative routines next to
    !! the solver.
    !!
    !! poisson(n, k, f, u) assembles a tridiagonal matrix in local arrays and
    !! calls tridiag_solve from the same file. The call boundary check once
    !! refused this call because FortFront cannot map the local actuals,
    !! although the rule replaces the call and its body is never
    !! differentiated.
    use fortad, only: fad_vjp, fad_add_call_rule, fad_clear_rules, fad_result_t
    implicit none

    character(len=1), parameter :: nl = achar(10)
    character(len=*), parameter :: solver = &
        "subroutine tridiag_solve(n, a, b, c, f, u)"//nl// &
        "    implicit none"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: a(n), b(n), c(n), f(n)"//nl// &
        "    real(8), intent(out) :: u(n)"//nl// &
        "    real(8) :: cp(n), dp(n), m"//nl// &
        "    integer :: i"//nl// &
        "    cp(1) = c(1)/b(1)"//nl// &
        "    dp(1) = f(1)/b(1)"//nl// &
        "    do i = 2, n"//nl// &
        "        m = b(i) - a(i)*cp(i - 1)"//nl// &
        "        cp(i) = c(i)/m"//nl// &
        "        dp(i) = (f(i) - a(i)*dp(i - 1))/m"//nl// &
        "    end do"//nl// &
        "    u(n) = dp(n)"//nl// &
        "    do i = n - 1, 1, -1"//nl// &
        "        u(i) = dp(i) - cp(i)*u(i + 1)"//nl// &
        "    end do"//nl// &
        "end subroutine tridiag_solve"//nl
    character(len=*), parameter :: poisson = &
        "subroutine poisson(n, k, f, u)"//nl// &
        "    implicit none"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: k(n + 1), f(n)"//nl// &
        "    real(8), intent(out) :: u(n)"//nl// &
        "    real(8) :: lower(n), diag(n), upper(n)"//nl// &
        "    integer :: i"//nl// &
        "    do i = 1, n"//nl// &
        "        lower(i) = -k(i)"//nl// &
        "        diag(i) = k(i) + k(i + 1)"//nl// &
        "        upper(i) = -k(i + 1)"//nl// &
        "    end do"//nl// &
        "    call tridiag_solve(n, lower, diag, upper, f, u)"//nl// &
        "end subroutine poisson"//nl
    type(fad_result_t) :: vjp
    character(len=:), allocatable :: dir
    integer :: stat, unit

    dir = "build/oracle_call_rule_same_file"
    call execute_command_line("mkdir -p "//dir, exitstat=stat)
    call fad_clear_rules()
    call fad_add_call_rule("tridiag_solve", 6, &
        tangent=[character(len=80) :: &
        "call tridiag_solve_tangent($1, $2, $3, $4, $6, $2d, $3d, $4d, $5d, $6d)"], &
        adjoint=[character(len=80) :: &
        "call tridiag_solve_adjoint($1, $2, $3, $4, $6, $6b, $2b, $3b, $4b, $5b)"], &
        stat=stat)
    if (stat /= 0) error stop "rule registration failed"
    vjp = fad_vjp(poisson//solver, ["k"], dependent="u", name="poisson_vjp", &
        module_name="poisson_vjp_mod", from="poisson")
    call fad_clear_rules()
    if (.not. vjp%ok) then
        print *, "FAIL: fad_vjp: ", vjp%message
        error stop 1
    end if
    if (index(vjp%code, "call tridiag_solve_adjoint(") == 0) then
        print *, "FAIL: the rule did not replace the same-file call"
        error stop 1
    end if

    ! The adjoint of u = A^-1 f is f_b = A^-T u_b and A_b = -f_b u^T on the
    ! three diagonals. A^T of a tridiagonal matrix swaps the off-diagonals.
    open (newunit=unit, file=dir//"/generated.f90", status="replace", action="write")
    write (unit, '(a)') poisson//solver// &
        "subroutine tridiag_solve_adjoint(n, a, b, c, u, u_b, a_b, b_b, c_b, f_b)"//nl// &
        "    implicit none"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: a(n), b(n), c(n), u(n), u_b(n)"//nl// &
        "    real(8), intent(inout) :: a_b(n), b_b(n), c_b(n), f_b(n)"//nl// &
        "    real(8) :: at(n), ct(n), w(n)"//nl// &
        "    integer :: i"//nl// &
        "    at = 0.0d0"//nl// &
        "    ct = 0.0d0"//nl// &
        "    at(2:n) = c(1:n - 1)"//nl// &
        "    ct(1:n - 1) = a(2:n)"//nl// &
        "    call tridiag_solve(n, at, b, ct, u_b, w)"//nl// &
        "    f_b = f_b + w"//nl// &
        "    b_b = b_b - w*u"//nl// &
        "    do i = 2, n"//nl// &
        "        a_b(i) = a_b(i) - w(i)*u(i - 1)"//nl// &
        "    end do"//nl// &
        "    do i = 1, n - 1"//nl// &
        "        c_b(i) = c_b(i) - w(i)*u(i + 1)"//nl// &
        "    end do"//nl// &
        "end subroutine tridiag_solve_adjoint"//nl
    write (unit, '(a)') vjp%code
    close (unit)
    open (newunit=unit, file=dir//"/driver.f90", status="replace", action="write")
    write (unit, '(a)') &
        "program driver"//nl// &
        "    use poisson_vjp_mod, only: poisson_vjp"//nl// &
        "    implicit none"//nl// &
        "    integer, parameter :: n = 5"//nl// &
        "    real(8) :: k(n + 1), f(n), u(n), u_b(n), k_b(n + 1), kp(n + 1), up(n), um(n)"//nl// &
        "    real(8) :: fd, h"//nl// &
        "    integer :: j"//nl// &
        "    k = [1.0d0, 1.5d0, 0.7d0, 2.0d0, 1.2d0, 0.9d0]"//nl// &
        "    f = [1.0d0, -0.5d0, 2.0d0, 0.3d0, 1.1d0]"//nl// &
        "    u_b = [0.4d0, 1.0d0, -0.2d0, 0.7d0, 0.5d0]"//nl// &
        "    call poisson_vjp(n, k, f, u, u_b, k_b)"//nl// &
        "    h = 1.0d-6"//nl// &
        "    do j = 1, n + 1"//nl// &
        "        kp = k"//nl// &
        "        kp(j) = k(j) + h"//nl// &
        "        call poisson(n, kp, f, up)"//nl// &
        "        kp(j) = k(j) - h"//nl// &
        "        call poisson(n, kp, f, um)"//nl// &
        "        fd = dot_product(u_b, up - um)/(2*h)"//nl// &
        "        if (abs(k_b(j) - fd) > 1.0d-7*max(1.0d0, abs(fd))) then"//nl// &
        "            print *, j, k_b(j), fd"//nl// &
        "            error stop 1"//nl// &
        "        end if"//nl// &
        "    end do"//nl// &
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
        print *, "FAIL: gradient through the rule against central differences"
        call execute_command_line("cat "//dir//"/out.txt")
        error stop 1
    end if
    print *, "test_call_rule_same_file_oracle: passed"
end program test_call_rule_same_file_oracle
