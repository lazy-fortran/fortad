program test_kernel_lower_oracle
    !! fortad derivatives lowered to fortgen's kernel IR, emitted as Fortran
    !! by fortgen, against the same derivatives emitted by fortad.
    !!
    !!   f(x, y, c) = c x^2 / (1 + y^2) - exp(-x y) + sqrt(x) y^3 - tanh(-y)
    !!
    !! with one temporary and both accumulating adjoints. The JVP and the VJP
    !! of f are lowered; fortgen's Fortran and fortad's Fortran run side by
    !! side at five points. The lowered IR computes each subexpression once
    !! and has no node that feeds no output. Loops, branches, calls, arrays, unknown functions
    !! and unset outputs are refused by name.
    use fortad, only: fad_jvp, fad_vjp, fad_result_t
    use fortad_ir, only: fad_proc_t
    use fortad_lower, only: lower_source, lower_status_t
    use fortad_kernel_lower, only: lower_straight_line
    use fortgen_kernel_ir, only: kernel_ir_t, IR_SYMBOL
    use fortgen_kernel_emit, only: kernel_emit_spec_t, emit_fortran_kernel_ir, &
        TARGET_FORTRAN_CPU
    use fortgen_string, only: str, chars
    implicit none

    character(len=1), parameter :: nl = achar(10)
    character(len=:), allocatable :: source, dir, fortgen_code
    type(fad_result_t) :: jvp, vjp
    integer :: stat, unit

    source = "subroutine f(x, y, c, r)"//nl// &
        "    implicit none"//nl// &
        "    real(8), intent(in) :: x, y, c"//nl// &
        "    real(8), intent(out) :: r"//nl// &
        "    real(8) :: t"//nl// &
        "    t = x*x/(1.0d0 + y**2)"//nl// &
        "    r = c*t - exp(-x*y) + sqrt(x)*y**3 - tanh(-y)"//nl// &
        "end subroutine f"//nl
    jvp = fad_jvp(source, ["x", "y", "c"], name="f_jvp")
    vjp = fad_vjp(source, ["x", "y", "c"], dependent="r", name="f_vjp", with_primal=.false.)
    if (.not. jvp%ok .or. .not. vjp%ok) then
        print *, "FAIL: fortad: ", jvp%message, vjp%message
        error stop 1
    end if
    fortgen_code = lowered(jvp%code, "f_jvp", "k_jvp")//nl//lowered(vjp%code, "f_vjp", "k_vjp")

    call refused("loop", "subroutine g(x, r)"//nl//"real(8), intent(in) :: x"//nl// &
        "real(8), intent(out) :: r"//nl//"integer :: i"//nl//"r = x"//nl// &
        "do i = 1, 3"//nl//"r = r*x"//nl//"end do"//nl//"end subroutine g"//nl, &
        "the do statement is not straight-line code", ["x"], ["r"])
    call refused("branch", "subroutine g(x, r)"//nl//"real(8), intent(in) :: x"//nl// &
        "real(8), intent(out) :: r"//nl//"if (x > 0d0) then"//nl//"r = x"//nl// &
        "else"//nl//"r = -x"//nl//"end if"//nl//"end subroutine g"//nl, &
        "the if statement is not straight-line code", ["x"], ["r"])
    call refused("call", "subroutine g(x, r)"//nl//"real(8), intent(in) :: x"//nl// &
        "real(8), intent(out) :: r"//nl//"call h(x, r)"//nl//"end subroutine g"//nl, &
        "the call statement is not straight-line code", ["x"], ["r"])
    call refused("array element", "subroutine g(x, r)"//nl// &
        "real(8), intent(in) :: x(2)"//nl//"real(8), intent(out) :: r"//nl// &
        "r = x(1)"//nl//"end subroutine g"//nl, "x is an array, not a scalar", ["x"], ["r"])
    call refused("whole array", "subroutine g(x, r)"//nl// &
        "real(8), intent(in) :: x(3)"//nl//"real(8), intent(out) :: r(3)"//nl// &
        "r = sin(x)"//nl//"end subroutine g"//nl, "x is an array, not a scalar", ["x"], ["r"])
    call refused("unknown function", "subroutine g(x, r)"//nl// &
        "real(8), intent(in) :: x"//nl//"real(8), intent(out) :: r"//nl// &
        "r = myfun(x)"//nl//"end subroutine g"//nl, "call of myfun is not a kernel function", &
        ["x"], ["r"])
    call refused("unset output", "subroutine g(x, r, s)"//nl// &
        "real(8), intent(in) :: x"//nl//"real(8), intent(out) :: r, s"//nl// &
        "r = x"//nl//"end subroutine g"//nl, "output s of g is never set", ["x"], ["r", "s"])

    dir = "build/oracle_kernel_lower"
    call execute_command_line("mkdir -p "//dir, exitstat=stat)
    open (newunit=unit, file=dir//"/kernels.f90", status="replace", action="write")
    write (unit, '(a)') "module fortad_side"//nl//"contains"//nl//jvp%code//nl//vjp%code// &
        nl//"end module fortad_side"//nl//"module fortgen_side"//nl//"contains"//nl// &
        fortgen_code//nl//"end module fortgen_side"
    close (unit)
    open (newunit=unit, file=dir//"/driver.f90", status="replace", action="write")
    write (unit, '(a)') driver_text()
    close (unit)
    call execute_command_line("cd "//dir//" && gfortran -O0 -o run kernels.f90 driver.f90 "// &
        "> build.log 2>&1 && ./run > out.txt 2>&1", exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: lowered kernels disagree or do not compile"
        call show_file(dir//"/build.log")
        call show_file(dir//"/out.txt")
        error stop 1
    end if
    print *, "test_kernel_lower_oracle: passed"

contains

    function lowered(code, name, kernel) result(text)
        !! fortgen's Fortran subroutine `kernel` for fortad's procedure `name`.
        character(len=*), intent(in) :: code, name, kernel
        character(len=:), allocatable :: text, message
        type(fad_proc_t) :: proc
        type(lower_status_t) :: lstat
        type(kernel_ir_t) :: ir
        type(kernel_emit_spec_t) :: spec
        character(len=8), allocatable :: ins(:), outs(:)
        logical :: ok

        call lower_source(code, proc, lstat, name)
        if (.not. lstat%ok) then
            print *, "FAIL: cannot read ", name, ": ", lstat%message
            error stop 1
        end if
        if (name == "f_jvp") then
            ins = ["x  ", "x_d", "y  ", "y_d", "c  ", "c_d"]
            outs = ["r  ", "r_d"]
        else
            ins = ["x  ", "y  ", "c  ", "r_b"]
            outs = ["x_b", "y_b", "c_b"]
        end if
        call lower_straight_line(proc, ins, outs, ir, ok, message)
        if (.not. ok) then
            print *, "FAIL: lowering ", name, ": ", message
            error stop 1
        end if
        call require_shared_and_live(ir, name)
        spec%name = str(kernel)
        allocate (spec%args(size(ins)), spec%outputs(size(outs)))
        block
            integer :: k
            do k = 1, size(ins)
                spec%args(k) = str(trim(ins(k)))
            end do
            do k = 1, size(outs)
                spec%outputs(k) = str(trim(outs(k)))
            end do
        end block
        spec%target = TARGET_FORTRAN_CPU
        text = chars(emit_fortran_kernel_ir(ir, spec, ok, message))
        if (.not. ok) then
            print *, "FAIL: fortgen ", name, ": ", message
            error stop 1
        end if
    end function lowered

    subroutine require_shared_and_live(ir, name)
        !! Each subexpression is one node, and every node other than a symbol
        !! feeds an output, so the emitted kernel has no repeated or unused
        !! temporary.
        type(kernel_ir_t), intent(in) :: ir
        character(len=*), intent(in) :: name
        integer, allocatable :: uses(:)
        integer :: i, j, k

        allocate (uses(ir%n_nodes), source=0)
        do i = 1, ir%n_nodes
            do k = 0, ir%nodes(i)%n_operands - 1
                uses(ir%operands(ir%nodes(i)%first_operand + k)) = &
                    uses(ir%operands(ir%nodes(i)%first_operand + k)) + 1
            end do
        end do
        uses(ir%outputs) = uses(ir%outputs) + 1
        do i = 1, ir%n_nodes
            if (uses(i) == 0 .and. ir%nodes(i)%operation /= IR_SYMBOL) then
                print *, "FAIL: ", name, ": node ", i, " feeds no output"
                error stop 1
            end if
            do j = 1, i - 1
                if (same(ir, i, j)) then
                    print *, "FAIL: ", name, ": nodes ", j, " and ", i, " are equal"
                    error stop 1
                end if
            end do
        end do
    end subroutine require_shared_and_live

    logical function same(ir, i, j)
        type(kernel_ir_t), intent(in) :: ir
        integer, intent(in) :: i, j
        integer :: n

        associate (a => ir%nodes(i), b => ir%nodes(j))
            n = a%n_operands
            same = a%operation == b%operation .and. n == b%n_operands .and. &
                a%value == b%value .and. chars(a%name) == chars(b%name)
            if (same .and. n > 0) same = all(ir%operands(a%first_operand: &
                a%first_operand + n - 1) == ir%operands(b%first_operand:b%first_operand + n - 1))
        end associate
    end function same

    subroutine refused(what, code, reason, ins, outs)
        character(len=*), intent(in) :: what, code, reason
        character(len=*), intent(in) :: ins(:), outs(:)
        type(fad_proc_t) :: proc
        type(lower_status_t) :: lstat
        type(kernel_ir_t) :: ir
        character(len=:), allocatable :: message
        logical :: ok

        call lower_source(code, proc, lstat)
        if (.not. lstat%ok) then
            print *, "FAIL: cannot read the ", what, " case: ", lstat%message
            error stop 1
        end if
        call lower_straight_line(proc, ins, outs, ir, ok, message)
        if (ok .or. index(message, reason) == 0) then
            print *, "FAIL: ", what, " not refused with '", reason, "': ", message
            error stop 1
        end if
    end subroutine refused

    function driver_text() result(text)
        character(len=:), allocatable :: text

        ! The JVP has r = f; tangents and cotangents are fixed directions.
        text = &
            "program driver"//nl// &
            "    use fortad_side"//nl// &
            "    use fortgen_side"//nl// &
            "    implicit none"//nl// &
            "    real(8) :: x, y, c, r1, r2, d1, d2, xb1, yb1, cb1, xb2, yb2, cb2, rb"//nl// &
            "    real(8) :: worst"//nl// &
            "    integer :: k"//nl// &
            "    worst = 0d0"//nl// &
            "    do k = 1, 5"//nl// &
            "        x = 0.3d0*k"//nl// &
            "        y = 1.1d0 - 0.4d0*k"//nl// &
            "        c = 0.7d0 + 0.2d0*k"//nl// &
            "        rb = 1.5d0 - 0.3d0*k"//nl// &
            "        call f_jvp(x, 0.4d0, y, -1.2d0, c, 0.9d0, r1, d1)"//nl// &
            "        call k_jvp(x, 0.4d0, y, -1.2d0, c, 0.9d0, r2, d2)"//nl// &
            "        call f_vjp(x, y, c, rb, xb1, yb1, cb1)"//nl// &
            "        call k_vjp(x, y, c, rb, xb2, yb2, cb2)"//nl// &
            "        worst = max(worst, rel(r1, r2), rel(d1, d2), rel(xb1, xb2), "// &
            "rel(yb1, yb2), rel(cb1, cb2))"//nl// &
            "    end do"//nl// &
            "    print *, 'largest relative difference', worst"//nl// &
            "    if (worst > 1d-14) error stop 1"//nl// &
            "contains"//nl// &
            "    real(8) function rel(a, b)"//nl// &
            "        real(8), intent(in) :: a, b"//nl// &
            "        rel = abs(a - b)/max(abs(a), abs(b), 1d-300)"//nl// &
            "    end function rel"//nl// &
            "end program driver"//nl
    end function driver_text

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

end program test_kernel_lower_oracle
