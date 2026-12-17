program test_call_rule_inout_element_oracle
    !! An array element as the `inout` actual of a rule call inside a loop,
    !! checked against central differences and against the forward mode.
    !!
    !! `grow(a, s)` scales s in place, s = (1 + a) s, like a solve that
    !! overwrites its right-hand side. `scalar` passes a scalar copy of the
    !! element written by the loop, `between` also reads that copy before
    !! the call, and `element` passes the element itself. The reverse sweep
    !! must restore the value from before the call, not the one on entry to
    !! the iteration.
    use fortad, only: fad_vjp, fad_jvp, fad_add_call_rule, fad_clear_rules, &
        fad_result_t
    implicit none

    character(len=1), parameter :: nl = achar(10)
    character(len=*), parameter :: dir = "build/oracle_call_rule_inout_element"
    character(len=8), parameter :: procs(3) = [character(len=8) :: &
        "scalar", "between", "element"]
    character(len=:), allocatable :: generated
    type(fad_result_t) :: res
    integer :: stat, i

    call execute_command_line("mkdir -p "//dir, exitstat=stat)
    call fad_clear_rules()
    call fad_add_call_rule("grow", intents="in,inout", &
        tangent=[character(len=64) :: "call grow_tangent($1, $2, $1d, $2d)"], &
        adjoint=[character(len=64) :: "call grow_adjoint($1, $2, $2b, $1b)"], stat=stat)
    if (stat /= 0) error stop "rule registration failed"

    generated = ""
    do i = 1, size(procs)
        res = fad_vjp(primal_text(), ["x", "y"], "z", name=trim(procs(i))//"_vjp", &
            module_name=trim(procs(i))//"_vjp_mod", from=trim(procs(i)))
        call require(res, "fad_vjp "//trim(procs(i)))
        generated = generated//res%code//nl
        res = fad_jvp(primal_text(), ["x", "y"], name=trim(procs(i))//"_jvp", &
            module_name=trim(procs(i))//"_jvp_mod", from=trim(procs(i)))
        call require(res, "fad_jvp "//trim(procs(i)))
        generated = generated//res%code//nl
    end do
    call fad_clear_rules()

    call write_file(dir//"/primal.f90", primal_text())
    call write_file(dir//"/rules.f90", rules_text())
    call write_file(dir//"/generated.f90", generated)
    call write_file(dir//"/driver.f90", driver_text())
    call execute_command_line("cd "//dir//" && gfortran -O2 -o run "// &
        "rules.f90 primal.f90 generated.f90 driver.f90 > build.log 2>&1", &
        exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: generated code did not compile"
        call show_file(dir//"/build.log")
        error stop 1
    end if
    call execute_command_line("cd "//dir//" && ./run > out.txt 2>&1", exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: derivative mismatch"
        call show_file(dir//"/out.txt")
        error stop 1
    end if
    print *, "test_call_rule_inout_element_oracle: passed"

contains

    subroutine require(res, label)
        type(fad_result_t), intent(in) :: res
        character(len=*), intent(in) :: label

        if (res%ok) return
        print *, "FAIL: ", label, ": ", res%message
        error stop 1
    end subroutine require

    subroutine put(text, line)
        character(len=:), allocatable, intent(inout) :: text
        character(len=*), intent(in) :: line

        text = text//line//nl
    end subroutine put

    function primal_text() result(text)
        character(len=:), allocatable :: text

        text = ""
        call put(text, "subroutine scalar(n, x, y, z)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: x(n), y")
        call put(text, "    real(8), intent(out) :: z")
        call put(text, "    real(8) :: s")
        call put(text, "    integer :: i")
        call put(text, "    z = 0.0d0")
        call put(text, "    do i = 1, n")
        call put(text, "        s = x(i)*y")
        call put(text, "        call grow(y, s)")
        call put(text, "        z = z + s*s")
        call put(text, "    end do")
        call put(text, "end subroutine scalar")
        call put(text, "")
        call put(text, "subroutine between(n, x, y, z)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: x(n), y")
        call put(text, "    real(8), intent(out) :: z")
        call put(text, "    real(8) :: s")
        call put(text, "    integer :: i")
        call put(text, "    z = 0.0d0")
        call put(text, "    s = 1.0d0")
        call put(text, "    do i = 1, n")
        call put(text, "        z = z + sin(s)")
        call put(text, "        s = x(i)*y")
        call put(text, "        z = z + s*s*s")
        call put(text, "        call grow(y, s)")
        call put(text, "        z = z + s*s")
        call put(text, "    end do")
        call put(text, "end subroutine between")
        call put(text, "")
        call put(text, "subroutine element(n, x, y, z)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: x(n), y")
        call put(text, "    real(8), intent(out) :: z")
        call put(text, "    real(8) :: u(n)")
        call put(text, "    integer :: i")
        call put(text, "    z = 0.0d0")
        call put(text, "    do i = 1, n")
        call put(text, "        u(i) = x(i)*y")
        call put(text, "    end do")
        call put(text, "    do i = 1, n")
        call put(text, "        call grow(y, u(i))")
        call put(text, "        z = z + u(i)*u(i)")
        call put(text, "    end do")
        call put(text, "end subroutine element")
    end function primal_text

    function rules_text() result(text)
        character(len=:), allocatable :: text

        text = ""
        call put(text, "subroutine grow(a, s)")
        call put(text, "    implicit none")
        call put(text, "    real(8), intent(in) :: a")
        call put(text, "    real(8), intent(inout) :: s")
        call put(text, "    s = (1.0d0 + a)*s")
        call put(text, "end subroutine grow")
        call put(text, "")
        call put(text, "! s is the value after the call in both rules.")
        call put(text, "subroutine grow_tangent(a, s, a_d, s_d)")
        call put(text, "    implicit none")
        call put(text, "    real(8), intent(in) :: a, s, a_d")
        call put(text, "    real(8), intent(inout) :: s_d")
        call put(text, "    s_d = (1.0d0 + a)*s_d + s/(1.0d0 + a)*a_d")
        call put(text, "end subroutine grow_tangent")
        call put(text, "")
        call put(text, "subroutine grow_adjoint(a, s, s_b, a_b)")
        call put(text, "    implicit none")
        call put(text, "    real(8), intent(in) :: a, s")
        call put(text, "    real(8), intent(inout) :: s_b, a_b")
        call put(text, "    a_b = a_b + s/(1.0d0 + a)*s_b")
        call put(text, "    s_b = (1.0d0 + a)*s_b")
        call put(text, "end subroutine grow_adjoint")
    end function rules_text

    function driver_text() result(text)
        character(len=:), allocatable :: text

        text = ""
        call put(text, "program driver")
        call put(text, "    use scalar_vjp_mod, only: scalar_vjp")
        call put(text, "    use scalar_jvp_mod, only: scalar_jvp")
        call put(text, "    use between_vjp_mod, only: between_vjp")
        call put(text, "    use between_jvp_mod, only: between_jvp")
        call put(text, "    use element_vjp_mod, only: element_vjp")
        call put(text, "    use element_jvp_mod, only: element_jvp")
        call put(text, "    implicit none")
        call put(text, "    integer, parameter :: n = 5")
        call put(text, "    real(8) :: x(n), dx(n), xb(n), y, dy, yb, z, z_d, zp, zm, zb, h")
        call put(text, "    real(8) :: fd, rev, fwd")
        call put(text, "    integer :: failures")
        call put(text, "    failures = 0")
        call put(text, "    x = [0.3d0, -1.1d0, 0.7d0, 1.9d0, -0.4d0]")
        call put(text, "    dx = [0.5d0, 0.2d0, -0.8d0, 0.1d0, 0.6d0]")
        call put(text, "    y = 0.35d0")
        call put(text, "    dy = -0.7d0")
        call put(text, "    zb = 1.3d0")
        call put(text, "    h = 1.0d-6")
        call put(text, "    call scalar_vjp(n, x, y, z, zb, xb, yb)")
        call put(text, "    call scalar_jvp(n, x, dx, y, dy, z, z_d)")
        call put(text, "    call scalar(n, x + h*dx, y + h*dy, zp)")
        call put(text, "    call scalar(n, x - h*dx, y - h*dy, zm)")
        call put(text, "    call compare('scalar')")
        call put(text, "    call between_vjp(n, x, y, z, zb, xb, yb)")
        call put(text, "    call between_jvp(n, x, dx, y, dy, z, z_d)")
        call put(text, "    call between(n, x + h*dx, y + h*dy, zp)")
        call put(text, "    call between(n, x - h*dx, y - h*dy, zm)")
        call put(text, "    call compare('between')")
        call put(text, "    call element_vjp(n, x, y, z, zb, xb, yb)")
        call put(text, "    call element_jvp(n, x, dx, y, dy, z, z_d)")
        call put(text, "    call element(n, x + h*dx, y + h*dy, zp)")
        call put(text, "    call element(n, x - h*dx, y - h*dy, zm)")
        call put(text, "    call compare('element')")
        call put(text, "    if (failures > 0) error stop 1")
        call put(text, "contains")
        call put(text, "    subroutine compare(label)")
        call put(text, "        character(len=*), intent(in) :: label")
        call put(text, "        fd = zb*(zp - zm)/(2*h)")
        call put(text, "        rev = dot_product(xb, dx) + yb*dy")
        call put(text, "        fwd = zb*z_d")
        call put(text, "        print '(a, 3es24.15)', label, fd, rev, fwd")
        call put(text, "        if (abs(rev - fd) > 1.0d-7*max(1.0d0, abs(fd)) .or. &")
        call put(text, "            abs(rev - fwd) > 1.0d-12*max(1.0d0, abs(fwd))) then")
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

    subroutine show_file(path)
        character(len=*), intent(in) :: path

        call execute_command_line("cat "//path)
    end subroutine show_file

end program test_call_rule_inout_element_oracle
