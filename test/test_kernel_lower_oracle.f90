program test_kernel_lower_oracle
    !! fortad derivatives lowered to fortgen's kernel IR, emitted as Fortran
    !! by fortgen, against the same derivatives emitted by fortad.
    !!
    !!   f(x, y, c) = c x^2 / (1 + y^2) - exp(-x y) + sqrt(x) y^3 - tanh(-y)
    !!
    !! with one temporary, and the five fortnum kernels of fortad#20: det2,
    !! det3, dawson_outer_value, and erf and erfc per element. For each, the
    !! JVP and the VJP are lowered, and fortgen's Fortran and fortad's
    !! Fortran run side by side at five points. The lowered IR computes each
    !! subexpression once and has no node that feeds no output. Loops,
    !! branches, calls, arrays, unknown functions and unset outputs are
    !! refused by name.
    use fortad, only: fad_jvp, fad_vjp, fad_result_t
    use fortad_ir, only: fad_proc_t, FAD_INTENT_IN, FAD_INTENT_OUT
    use fortad_lower, only: lower_source, lower_status_t
    use fortad_kernel_lower, only: lower_straight_line
    use fortgen_kernel_ir, only: kernel_ir_t, IR_SYMBOL
    use fortgen_kernel_emit, only: kernel_emit_spec_t, emit_fortran_kernel_ir, &
        TARGET_FORTRAN_CPU
    use fortgen_string, only: str, chars
    implicit none

    character(len=1), parameter :: nl = achar(10)
    character(len=:), allocatable :: dir, fortad_code, fortgen_code, calls
    integer :: stat, unit, n_kernels

    fortad_code = ""
    fortgen_code = ""
    calls = ""
    n_kernels = 0
    call compare("f", "real(8), intent(in) :: x, y, c"//nl// &
        "real(8), intent(out) :: r"//nl//"real(8) :: t"//nl// &
        "t = x*x/(1.0d0 + y**2)"//nl//"r = c*t - exp(-x*y) + sqrt(x)*y**3 - tanh(-y)", &
        ["x", "y", "c"], "x, y, c, r", "r")
    call compare("det2", "real(8), intent(in) :: a, b, c, d"//nl// &
        "real(8), intent(out) :: value"//nl//"value = a*d - c*b", &
        ["a", "b", "c", "d"], "a, b, c, d, value", "value")
    call compare("det3", "real(8), intent(in) :: a, b, c, d, f, g, h, j, k"//nl// &
        "real(8), intent(out) :: value"//nl// &
        "value = a*(f*k - j*g) - d*(b*k - j*c) + h*(b*g - f*c)", &
        ["a", "b", "c", "d", "f", "g", "h", "j", "k"], "a, b, c, d, f, g, h, j, k, value", &
        "value")
    call compare("dawson_outer_value", "real(8), intent(in) :: f"//nl// &
        "real(8), intent(out) :: value"//nl//"value = sin(f) + f**2", ["f"], "f, value", &
        "value")
    call compare("erf_point", "real(8), intent(in) :: x"//nl// &
        "real(8), intent(out) :: value"//nl//"value = erf(x)", ["x"], "x, value", "value")
    call compare("erfc_point", "real(8), intent(in) :: x"//nl// &
        "real(8), intent(out) :: value"//nl//"value = erfc(x)", ["x"], "x, value", "value")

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
    write (unit, '(a)') "module fortad_side"//nl//"contains"//nl//fortad_code// &
        "end module fortad_side"//nl//"module fortgen_side"//nl//"contains"//nl// &
        fortgen_code//nl//"end module fortgen_side"
    close (unit)
    open (newunit=unit, file=dir//"/driver.f90", status="replace", action="write")
    write (unit, '(a)') &
        "program driver"//nl// &
        "    use fortad_side"//nl// &
        "    use fortgen_side"//nl// &
        "    implicit none"//nl// &
        "    real(8) :: v(40), p(40), q(40), worst"//nl// &
        "    integer :: point, i"//nl// &
        "    worst = 0d0"//nl// &
        "    do point = 1, 5"//nl// &
        "        do i = 1, size(v)"//nl// &
        "            v(i) = 0.15d0*point + 0.11d0*i - 0.3d0*mod(i, 3)"//nl// &
        "        end do"//nl// &
        "        p = 0d0"//nl// &
        "        q = 0d0"//nl// &
        calls// &
        "        do i = 1, size(p)"//nl// &
        "            worst = max(worst, abs(p(i) - q(i))/max(abs(p(i)), abs(q(i)), 1d-300))"//nl// &
        "        end do"//nl// &
        "    end do"//nl// &
        "    print *, 'kernel pairs', "//itoa(n_kernels)//", ' largest relative difference', worst"//nl// &
        "    if (worst > 1d-14) error stop 1"//nl// &
        "end program driver"//nl
    close (unit)
    call execute_command_line("cd "//dir//" && gfortran -O0 -o run kernels.f90 driver.f90 "// &
        "> build.log 2>&1 && ./run > out.txt 2>&1", exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: lowered kernels disagree or do not compile"
        call show_file(dir//"/build.log")
        call show_file(dir//"/out.txt")
        error stop 1
    end if
    call show_file(dir//"/out.txt")
    print *, "test_kernel_lower_oracle: passed"

contains

    subroutine compare(name, body, independents, dummies, output)
        !! JVP and VJP of `subroutine name(dummies)` with `body`, each by
        !! fortad and lowered through fortgen, and the driver calls of both.
        character(len=*), intent(in) :: name, body, dummies, output
        character(len=*), intent(in) :: independents(:)
        character(len=:), allocatable :: source
        type(fad_result_t) :: jvp, vjp

        source = "subroutine "//name//"("//dummies//")"//nl//"implicit none"//nl// &
            body//nl//"end subroutine "//name//nl
        jvp = fad_jvp(source, independents, name=name//"_jvp")
        vjp = fad_vjp(source, independents, dependent=output, name=name//"_vjp", &
            with_primal=.false.)
        if (.not. jvp%ok .or. .not. vjp%ok) then
            print *, "FAIL: fortad ", name, ": ", jvp%message, vjp%message
            error stop 1
        end if
        call add_kernel(jvp%code, name//"_jvp")
        call add_kernel(vjp%code, name//"_vjp")
    end subroutine compare

    subroutine add_kernel(code, name)
        !! fortgen's subroutine k_<name> for fortad's `name`, and calls of both
        !! with input k at v(k), fortad's output k into p(k) and fortgen's into
        !! q(k), numbering the dummies in order.
        character(len=*), intent(in) :: code, name
        character(len=:), allocatable :: message, ins_list, outs_p, outs_q, all_p
        type(fad_proc_t) :: proc
        type(lower_status_t) :: lstat
        type(kernel_ir_t) :: ir
        type(kernel_emit_spec_t) :: spec
        character(len=64), allocatable :: ins(:), outs(:)
        integer :: i, di, n_in, n_out
        logical :: ok

        call lower_source(code, proc, lstat, name)
        if (.not. lstat%ok) then
            print *, "FAIL: cannot read ", name, ": ", lstat%message
            error stop 1
        end if
        allocate (ins(size(proc%params)), outs(size(proc%params)))
        n_in = 0
        n_out = 0
        ins_list = ""
        outs_p = ""
        outs_q = ""
        all_p = ""
        do i = 1, size(proc%params)
            di = proc%decl_index(trim(proc%params(i)))
            if (i > 1) all_p = all_p//", "
            if (proc%decls(di)%intent == FAD_INTENT_IN) then
                n_in = n_in + 1
                ins(n_in) = proc%params(i)
                ins_list = ins_list//"v("//itoa(i)//"), "
                all_p = all_p//"v("//itoa(i)//")"
            else if (proc%decls(di)%intent == FAD_INTENT_OUT) then
                n_out = n_out + 1
                outs(n_out) = proc%params(i)
                if (n_out > 1) outs_q = outs_q//", "
                outs_q = outs_q//"q("//itoa(i)//")"
                all_p = all_p//"p("//itoa(i)//")"
            else
                print *, "FAIL: ", name, ": ", trim(proc%params(i)), " is neither in nor out"
                error stop 1
            end if
        end do
        call lower_straight_line(proc, ins(:n_in), outs(:n_out), ir, ok, message)
        if (.not. ok) then
            print *, "FAIL: lowering ", name, ": ", message
            error stop 1
        end if
        call require_shared_and_live(ir, name)
        spec%name = str("k_"//name)
        allocate (spec%args(n_in), spec%outputs(n_out))
        do i = 1, n_in
            spec%args(i) = str(trim(ins(i)))
        end do
        do i = 1, n_out
            spec%outputs(i) = str(trim(outs(i)))
        end do
        spec%target = TARGET_FORTRAN_CPU
        fortgen_code = fortgen_code//chars(emit_fortran_kernel_ir(ir, spec, ok, message))//nl
        if (.not. ok) then
            print *, "FAIL: fortgen ", name, ": ", message
            error stop 1
        end if
        fortad_code = fortad_code//code//nl
        calls = calls//"        call "//name//"("//all_p//")"//nl// &
            "        call k_"//name//"("//ins_list//outs_q//")"//nl
        n_kernels = n_kernels + 1
    end subroutine add_kernel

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

    function itoa(n) result(text)
        integer, intent(in) :: n
        character(len=:), allocatable :: text
        character(len=16) :: buf

        write (buf, '(i0)') n
        text = trim(buf)
    end function itoa

end program test_kernel_lower_oracle
