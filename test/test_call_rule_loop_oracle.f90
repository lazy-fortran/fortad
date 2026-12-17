program test_call_rule_loop_oracle
    !! Calls with an intent rule inside loops, and nested branches outside
    !! them, checked on eight OpenMP threads against central differences and
    !! against the forward mode.
    !!
    !! Each case requires <w, J d> from the JVP, <J^T w, d> from the VJP and
    !! the central difference of <w, y> along d to agree:
    !!
    !! - evolve: a time loop assembling a CSC matrix from the parameters and
    !!   the previous state in a child loop, then a solve whose rule reads the
    !!   solution and writes a status, in the forward and in the reverse sweep
    !! - sometimes: the solve in a branch inside the time loop
    !! - relaxed: a rule with an inout argument
    !! - loads: the fortsparse solve signature inside a loop over load cases
    !! - chain: an else-if chain in the procedure body
    !! - armcall: rule calls and status writes in nested branch arms
    !!
    !! It also requires the refusal of a count-only rule inside a loop and of
    !! rule intents that contradict the callee's interface.
    use fortad, only: fad_vjp, fad_jvp, fad_add_call_rule, fad_clear_rules, &
        fad_result_t
    implicit none

    character(len=1), parameter :: nl = achar(10)
    character(len=*), parameter :: dir = "build/oracle_call_rule_loop"
    character(len=10), parameter :: procs(6) = [character(len=10) :: &
        "evolve", "sometimes", "relaxed", "loads", "chain", "armcall"]
    character(len=2), parameter :: deps(6) = [character(len=2) :: &
        "x", "x", "x", "s", "y", "y"]
    character(len=:), allocatable :: generated
    type(fad_result_t) :: res
    integer :: stat, i

    call execute_command_line("mkdir -p "//dir, exitstat=stat)
    call register_rules(.true.)

    generated = ""
    do i = 1, size(procs)
        res = fad_vjp(primal_text(), independents(i), trim(deps(i)), &
            name=trim(procs(i))//"_vjp", module_name=trim(procs(i))//"_vjp_mod", &
            from=trim(procs(i)))
        call require(res, "fad_vjp "//trim(procs(i)))
        generated = generated//res%code//nl
        if (trim(procs(i)) == "armcall") cycle
        res = fad_jvp(primal_text(), independents(i), &
            name=trim(procs(i))//"_jvp", module_name=trim(procs(i))//"_jvp_mod", &
            from=trim(procs(i)))
        call require(res, "fad_jvp "//trim(procs(i)))
        generated = generated//res%code//nl
    end do

    ! A rule with an argument count only cannot say what a call in a loop
    ! overwrites.
    call register_rules(.false.)
    res = fad_vjp(primal_text(), ["a ", "x0"], "x", from="relaxed")
    call refused(res, "needs one intent per argument")
    call fad_clear_rules()
    call fad_add_call_rule("twice", tangent=[character(len=40) :: &
        "call twice($1, $2d, $3d)"], adjoint=[character(len=40) :: &
        "call twice_adjoint($1, $3b, $2b)"], intents="in,in,in", stat=stat)
    if (stat /= 0) error stop "rule registration failed"
    res = fad_vjp(mismatch_text(), ["x"], "y", from="user")
    call refused(res, "interface declares intent(out)")
    call fad_clear_rules()

    call write_file(dir//"/primal.f90", primal_text())
    call write_file(dir//"/standins.f90", standins_text())
    call write_file(dir//"/generated.f90", generated)
    call write_file(dir//"/driver.f90", driver_text())
    call execute_command_line("cd "//dir//" && gfortran -O2 -fopenmp -o run "// &
        "standins.f90 primal.f90 generated.f90 driver.f90 > build.log 2>&1", &
        exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: generated code did not compile"
        call show_file(dir//"/build.log")
        error stop 1
    end if
    call execute_command_line("cd "//dir//" && OMP_NUM_THREADS=8 ./run > out.txt 2>&1", &
        exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: derivative or status mismatch"
        call show_file(dir//"/out.txt")
        error stop 1
    end if
    print *, "test_call_rule_loop_oracle: passed"

contains

    subroutine register_rules(with_intents)
        !! The solve, fortsparse and inout rules, with intents or with the
        !! count-only form.
        logical, intent(in) :: with_intents
        character(len=*), parameter :: solve_t = "call solve_tangent($1, $2, "// &
            "$3, $4, $5, $7, $5d, $6d, $7d, $8)"
        character(len=*), parameter :: solve_a = "call solve_adjoint($1, $2, "// &
            "$3, $4, $5, $7, $7b, $5b, $6b, $8)"
        character(len=*), parameter :: csc_t = "call fortsparse_csc_solve_"// &
            "tangent($1, $2, $3, $4, $5, $7, $5d, $6d, $7d)"
        character(len=*), parameter :: csc_a = "call fortsparse_csc_solve_"// &
            "adjoint($1, $2, $3, $4, $5, $7, $7b, $5b, $6b)"
        character(len=*), parameter :: relax_t = &
            "call relax_tangent($1, $2, $3, $2d, $3d)"
        character(len=*), parameter :: relax_a = &
            "call relax_adjoint($1, $2, $3, $3b, $2b)"
        integer :: s(5)

        call fad_clear_rules()
        if (.not. with_intents) then
            call fad_add_call_rule("relax", 3, [relax_t], [relax_a], stat=s(1))
            if (s(1) /= 0) error stop "rule registration failed"
            return
        end if
        call fad_add_call_rule("solve", tangent=[solve_t], adjoint=[solve_a], &
            intents="in,in,in,in,in,in,out,inout", stat=s(1))
        call fad_add_call_rule("fortsparse_csc_solve", tangent=[csc_t], &
            adjoint=[csc_a], intents="in,in,in,in,in,in,out", stat=s(2))
        call fad_add_call_rule("relax", tangent=[relax_t], adjoint=[relax_a], &
            intents="in,in,inout", stat=s(3))
        call fad_add_call_rule("twice", tangent=[character(len=40) :: &
            "call twice($1, $2d, $3d)"], adjoint=[character(len=40) :: &
            "call twice_adjoint($1, $3b, $2b)"], intents="in,in,out", stat=s(4))
        call fad_add_call_rule("thrice", tangent=[character(len=40) :: &
            "call thrice($1, $2d, $3d)"], adjoint=[character(len=40) :: &
            "call thrice_adjoint($1, $3b, $2b)"], intents="in,in,out", stat=s(5))
        if (any(s /= 0)) error stop "rule registration failed"
    end subroutine register_rules

    function independents(i) result(names)
        integer, intent(in) :: i
        character(len=:), allocatable :: names(:)

        select case (i)
        case (1, 2)
            names = [character(len=2) :: "k", "f", "x0"]
        case (3)
            names = [character(len=2) :: "a", "x0"]
        case (4)
            names = [character(len=1) :: "k", "f", "w"]
        case default
            names = [character(len=1) :: "x"]
        end select
    end function independents

    subroutine require(res, label)
        type(fad_result_t), intent(in) :: res
        character(len=*), intent(in) :: label

        if (res%ok) return
        print *, "FAIL: ", label, ": ", res%message
        error stop 1
    end subroutine require

    subroutine refused(res, expected)
        type(fad_result_t), intent(in) :: res
        character(len=*), intent(in) :: expected

        if (res%ok) then
            print *, "FAIL: no refusal, expected one with: ", expected
            error stop 1
        end if
        if (index(res%message, expected) == 0) then
            print *, "FAIL: refusal ", res%message, " lacks: ", expected
            error stop 1
        end if
    end subroutine refused

    function mismatch_text() result(text)
        !! A module procedure whose third dummy is intent(out).
        character(len=:), allocatable :: text

        text = &
            "module iface_mod"//nl// &
            "    implicit none"//nl// &
            "contains"//nl// &
            "    subroutine twice(n, x, y)"//nl// &
            "        integer, intent(in) :: n"//nl// &
            "        real(8), intent(in) :: x(n)"//nl// &
            "        real(8), intent(out) :: y(n)"//nl// &
            "        y = 2.0d0*x"//nl// &
            "    end subroutine twice"//nl// &
            "    subroutine user(n, x, y)"//nl// &
            "        integer, intent(in) :: n"//nl// &
            "        real(8), intent(in) :: x(n)"//nl// &
            "        real(8), intent(out) :: y(n)"//nl// &
            "        call twice(n, x, y)"//nl// &
            "    end subroutine user"//nl// &
            "end module iface_mod"//nl
    end function mismatch_text

    subroutine put(text, line)
        character(len=:), allocatable, intent(inout) :: text
        character(len=*), intent(in) :: line

        text = text//line//nl
    end subroutine put

    subroutine write_file(path, text)
        character(len=*), intent(in) :: path, text
        integer :: unit

        open (newunit=unit, file=path, status="replace", action="write")
        write (unit, '(a)') text
        close (unit)
    end subroutine write_file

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

    function primal_text() result(text)
        character(len=:), allocatable :: text

        text = ""
        call put(text, "subroutine evolve(n, nnz, nt, k, f, x0, x, info)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n, nnz, nt")
        call put(text, "    real(8), intent(in) :: k(n + 1), f(n), x0(n)")
        call put(text, "    real(8), intent(out) :: x(n)")
        call put(text, "    integer, intent(out) :: info")
        call put(text, "    real(8) :: val(nnz), b(n)")
        call put(text, "    integer :: row_idx(nnz), col_ptr(n + 1)")
        call put(text, "    integer :: it, j, e")
        call put(text, "    info = 0")
        call put(text, "    do j = 1, n")
        call put(text, "        x(j) = x0(j)")
        call put(text, "    end do")
        call put(text, "    do it = 1, nt")
        call put(text, "        e = 0")
        call put(text, "        col_ptr(1) = 1")
        call put(text, "        do j = 1, n")
        call put(text, "            if (j > 1) then")
        call put(text, "                e = e + 1")
        call put(text, "                row_idx(e) = j - 1")
        call put(text, "                val(e) = -k(j)")
        call put(text, "            end if")
        call put(text, "            e = e + 1")
        call put(text, "            row_idx(e) = j")
        call put(text, "            val(e) = 1.0d0 + k(j) + k(j + 1) + 0.1d0*x(j)**2")
        call put(text, "            if (j < n) then")
        call put(text, "                e = e + 1")
        call put(text, "                row_idx(e) = j + 1")
        call put(text, "                val(e) = -k(j + 1)")
        call put(text, "            end if")
        call put(text, "            col_ptr(j + 1) = e + 1")
        call put(text, "            b(j) = f(j) + x(j)")
        call put(text, "        end do")
        call put(text, "        call solve(n, nnz, col_ptr, row_idx, val, b, x, info)")
        call put(text, "    end do")
        call put(text, "end subroutine evolve")
        call put(text, "")
        call put(text, "subroutine sometimes(n, nnz, nt, k, f, x0, x, info)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n, nnz, nt")
        call put(text, "    real(8), intent(in) :: k(n + 1), f(n), x0(n)")
        call put(text, "    real(8), intent(out) :: x(n)")
        call put(text, "    integer, intent(out) :: info")
        call put(text, "    real(8) :: val(nnz), b(n)")
        call put(text, "    integer :: row_idx(nnz), col_ptr(n + 1)")
        call put(text, "    integer :: it, j, e")
        call put(text, "    info = 0")
        call put(text, "    e = 0")
        call put(text, "    col_ptr(1) = 1")
        call put(text, "    do j = 1, n")
        call put(text, "        if (j > 1) then")
        call put(text, "            e = e + 1")
        call put(text, "            row_idx(e) = j - 1")
        call put(text, "            val(e) = -k(j)")
        call put(text, "        end if")
        call put(text, "        e = e + 1")
        call put(text, "        row_idx(e) = j")
        call put(text, "        val(e) = 1.0d0 + k(j) + k(j + 1)")
        call put(text, "        if (j < n) then")
        call put(text, "            e = e + 1")
        call put(text, "            row_idx(e) = j + 1")
        call put(text, "            val(e) = -k(j + 1)")
        call put(text, "        end if")
        call put(text, "        col_ptr(j + 1) = e + 1")
        call put(text, "        x(j) = x0(j)")
        call put(text, "    end do")
        call put(text, "    do it = 1, nt")
        call put(text, "        do j = 1, n")
        call put(text, "            b(j) = f(j) + sin(x(j))")
        call put(text, "        end do")
        call put(text, "        if (mod(it, 3) /= 0) then")
        call put(text, "            call solve(n, nnz, col_ptr, row_idx, val, b, x, info)")
        call put(text, "        end if")
        call put(text, "    end do")
        call put(text, "end subroutine sometimes")
        call put(text, "")
        call put(text, "subroutine relaxed(n, nt, a, x0, x)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n, nt")
        call put(text, "    real(8), intent(in) :: a(n), x0(n)")
        call put(text, "    real(8), intent(out) :: x(n)")
        call put(text, "    integer :: it, j")
        call put(text, "    do j = 1, n")
        call put(text, "        x(j) = x0(j)")
        call put(text, "    end do")
        call put(text, "    do it = 1, nt")
        call put(text, "        call relax(n, a, x)")
        call put(text, "    end do")
        call put(text, "end subroutine relaxed")
        call put(text, "")
        call put(text, "subroutine loads(n, nnz, nt, k, f, w, s)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n, nnz, nt")
        call put(text, "    real(8), intent(in) :: k(n + 1), f(n), w(nt)")
        call put(text, "    real(8), intent(out) :: s")
        call put(text, "    real(8) :: val(nnz), u(n)")
        call put(text, "    integer :: row_idx(nnz), col_ptr(n + 1)")
        call put(text, "    integer :: it, j, e")
        call put(text, "    s = 0.0d0")
        call put(text, "    do it = 1, nt")
        call put(text, "        e = 0")
        call put(text, "        col_ptr(1) = 1")
        call put(text, "        do j = 1, n")
        call put(text, "            if (j > 1) then")
        call put(text, "                e = e + 1")
        call put(text, "                row_idx(e) = j - 1")
        call put(text, "                val(e) = -k(j)*it")
        call put(text, "            end if")
        call put(text, "            e = e + 1")
        call put(text, "            row_idx(e) = j")
        call put(text, "            val(e) = (k(j) + k(j + 1))*it")
        call put(text, "            if (j < n) then")
        call put(text, "                e = e + 1")
        call put(text, "                row_idx(e) = j + 1")
        call put(text, "                val(e) = -k(j + 1)*it")
        call put(text, "            end if")
        call put(text, "            col_ptr(j + 1) = e + 1")
        call put(text, "        end do")
        call put(text, "        call fortsparse_csc_solve(n, nnz, col_ptr, row_idx, val, f, u)")
        call put(text, "        s = s + w(it)*u(1)**2")
        call put(text, "    end do")
        call put(text, "end subroutine loads")
        call put(text, "")
        call put(text, "subroutine chain(x, y)")
        call put(text, "    implicit none")
        call put(text, "    real(8), intent(in) :: x")
        call put(text, "    real(8), intent(out) :: y")
        call put(text, "    if (x > 1.0d0) then")
        call put(text, "        y = x**2")
        call put(text, "    else if (x > 0.0d0) then")
        call put(text, "        y = 3.0d0*x")
        call put(text, "    else")
        call put(text, "        y = sin(x)")
        call put(text, "    end if")
        call put(text, "end subroutine chain")
        call put(text, "")
        call put(text, "subroutine armcall(n, x, y, info)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: x(n)")
        call put(text, "    real(8), intent(out) :: y(n)")
        call put(text, "    integer, intent(out) :: info")
        call put(text, "    info = 0")
        call put(text, "    if (x(1) > 1.0d0) then")
        call put(text, "        info = 1")
        call put(text, "        call twice(n, x, y)")
        call put(text, "    else")
        call put(text, "        if (x(1) > 0.0d0) then")
        call put(text, "            call thrice(n, x, y)")
        call put(text, "        else")
        call put(text, "            call twice(n, x, y)")
        call put(text, "            info = 2")
        call put(text, "        end if")
        call put(text, "    end if")
        call put(text, "end subroutine armcall")
    end function primal_text

    function standins_text() result(text)
        character(len=:), allocatable :: text

        text = ""
        call put(text, "subroutine csc_dense(n, nnz, col_ptr, row_idx, val, a)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n, nnz, col_ptr(n + 1), row_idx(nnz)")
        call put(text, "    real(8), intent(in) :: val(nnz)")
        call put(text, "    real(8), intent(out) :: a(n, n)")
        call put(text, "    integer :: j, p")
        call put(text, "    a = 0.0d0")
        call put(text, "    do j = 1, n")
        call put(text, "        do p = col_ptr(j), col_ptr(j + 1) - 1")
        call put(text, "            a(row_idx(p), j) = val(p)")
        call put(text, "        end do")
        call put(text, "    end do")
        call put(text, "end subroutine csc_dense")
        call put(text, "")
        call put(text, "subroutine dense_solve(n, a, b, x)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: a(n, n), b(n)")
        call put(text, "    real(8), intent(out) :: x(n)")
        call put(text, "    real(8) :: m(n, n), f")
        call put(text, "    integer :: i, j")
        call put(text, "    m = a")
        call put(text, "    x = b")
        call put(text, "    do j = 1, n - 1")
        call put(text, "        do i = j + 1, n")
        call put(text, "            f = m(i, j)/m(j, j)")
        call put(text, "            m(i, j:n) = m(i, j:n) - f*m(j, j:n)")
        call put(text, "            x(i) = x(i) - f*x(j)")
        call put(text, "        end do")
        call put(text, "    end do")
        call put(text, "    do i = n, 1, -1")
        call put(text, "        x(i) = (x(i) - sum(m(i, i + 1:n)*x(i + 1:n)))/m(i, i)")
        call put(text, "    end do")
        call put(text, "end subroutine dense_solve")
        call put(text, "")
        call put(text, "subroutine solve(n, nnz, col_ptr, row_idx, val, b, x, info)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n, nnz, col_ptr(n + 1), row_idx(nnz)")
        call put(text, "    real(8), intent(in) :: val(nnz), b(n)")
        call put(text, "    real(8), intent(out) :: x(n)")
        call put(text, "    integer, intent(inout) :: info")
        call put(text, "    real(8) :: a(n, n)")
        call put(text, "    call csc_dense(n, nnz, col_ptr, row_idx, val, a)")
        call put(text, "    call dense_solve(n, a, b, x)")
        call put(text, "    if (any(abs(b) > 1.0d6)) info = 2")
        call put(text, "end subroutine solve")
        call put(text, "")
        call put(text, "subroutine solve_tangent(n, nnz, col_ptr, row_idx, val, x, val_d, b_d, x_d, info)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n, nnz, col_ptr(n + 1), row_idx(nnz)")
        call put(text, "    real(8), intent(in) :: val(nnz), x(n), val_d(nnz), b_d(n)")
        call put(text, "    real(8), intent(out) :: x_d(n)")
        call put(text, "    integer, intent(inout) :: info")
        call put(text, "    real(8) :: a(n, n), a_d(n, n)")
        call put(text, "    call csc_dense(n, nnz, col_ptr, row_idx, val, a)")
        call put(text, "    call csc_dense(n, nnz, col_ptr, row_idx, val_d, a_d)")
        call put(text, "    call dense_solve(n, a, b_d - matmul(a_d, x), x_d)")
        call put(text, "    if (any(abs(b_d) > 1.0d6)) info = 3")
        call put(text, "end subroutine solve_tangent")
        call put(text, "")
        call put(text, "subroutine solve_adjoint(n, nnz, col_ptr, row_idx, val, x, x_b, val_b, b_b, info)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n, nnz, col_ptr(n + 1), row_idx(nnz)")
        call put(text, "    real(8), intent(in) :: val(nnz), x(n), x_b(n)")
        call put(text, "    real(8), intent(inout) :: val_b(nnz), b_b(n)")
        call put(text, "    integer, intent(inout) :: info")
        call put(text, "    real(8) :: a(n, n), lam(n)")
        call put(text, "    integer :: j, p")
        call put(text, "    call csc_dense(n, nnz, col_ptr, row_idx, val, a)")
        call put(text, "    call dense_solve(n, transpose(a), x_b, lam)")
        call put(text, "    b_b = b_b + lam")
        call put(text, "    do j = 1, n")
        call put(text, "        do p = col_ptr(j), col_ptr(j + 1) - 1")
        call put(text, "            val_b(p) = val_b(p) - lam(row_idx(p))*x(j)")
        call put(text, "        end do")
        call put(text, "    end do")
        call put(text, "    if (any(abs(x_b) > 1.0d6)) info = 3")
        call put(text, "end subroutine solve_adjoint")
        call put(text, "")
        call put(text, "subroutine fortsparse_csc_solve(n, nnz, col_ptr, row_idx, val, f, u)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n, nnz, col_ptr(n + 1), row_idx(nnz)")
        call put(text, "    real(8), intent(in) :: val(nnz), f(n)")
        call put(text, "    real(8), intent(out) :: u(n)")
        call put(text, "    integer :: info")
        call put(text, "    info = 0")
        call put(text, "    call solve(n, nnz, col_ptr, row_idx, val, f, u, info)")
        call put(text, "end subroutine fortsparse_csc_solve")
        call put(text, "")
        call put(text, "subroutine fortsparse_csc_solve_tangent(n, nnz, col_ptr, row_idx, val, u, &")
        call put(text, "        val_d, f_d, u_d)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n, nnz, col_ptr(n + 1), row_idx(nnz)")
        call put(text, "    real(8), intent(in) :: val(nnz), u(n), val_d(nnz), f_d(n)")
        call put(text, "    real(8), intent(out) :: u_d(n)")
        call put(text, "    integer :: info")
        call put(text, "    info = 0")
        call put(text, "    call solve_tangent(n, nnz, col_ptr, row_idx, val, u, val_d, f_d, u_d, info)")
        call put(text, "end subroutine fortsparse_csc_solve_tangent")
        call put(text, "")
        call put(text, "subroutine fortsparse_csc_solve_adjoint(n, nnz, col_ptr, row_idx, val, u, &")
        call put(text, "        u_b, val_b, f_b)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n, nnz, col_ptr(n + 1), row_idx(nnz)")
        call put(text, "    real(8), intent(in) :: val(nnz), u(n), u_b(n)")
        call put(text, "    real(8), intent(inout) :: val_b(nnz), f_b(n)")
        call put(text, "    integer :: info")
        call put(text, "    info = 0")
        call put(text, "    call solve_adjoint(n, nnz, col_ptr, row_idx, val, u, u_b, val_b, f_b, info)")
        call put(text, "end subroutine fortsparse_csc_solve_adjoint")
        call put(text, "")
        call put(text, "subroutine relax(n, a, x)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: a(n)")
        call put(text, "    real(8), intent(inout) :: x(n)")
        call put(text, "    x = x*exp(a)")
        call put(text, "end subroutine relax")
        call put(text, "")
        call put(text, "subroutine relax_tangent(n, a, x, a_d, x_d)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: a(n), x(n), a_d(n)")
        call put(text, "    real(8), intent(inout) :: x_d(n)")
        call put(text, "    x_d = x_d*exp(a) + x*a_d")
        call put(text, "end subroutine relax_tangent")
        call put(text, "")
        call put(text, "subroutine relax_adjoint(n, a, x, x_b, a_b)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: a(n), x(n)")
        call put(text, "    real(8), intent(inout) :: x_b(n), a_b(n)")
        call put(text, "    a_b = a_b + x_b*x")
        call put(text, "    x_b = x_b*exp(a)")
        call put(text, "end subroutine relax_adjoint")
        call put(text, "")
        call put(text, "subroutine twice(n, x, y)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: x(n)")
        call put(text, "    real(8), intent(out) :: y(n)")
        call put(text, "    y = 2.0d0*x")
        call put(text, "end subroutine twice")
        call put(text, "")
        call put(text, "subroutine twice_adjoint(n, y_b, x_b)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: y_b(n)")
        call put(text, "    real(8), intent(inout) :: x_b(n)")
        call put(text, "    x_b = x_b + 2.0d0*y_b")
        call put(text, "end subroutine twice_adjoint")
        call put(text, "")
        call put(text, "subroutine thrice(n, x, y)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: x(n)")
        call put(text, "    real(8), intent(out) :: y(n)")
        call put(text, "    y = 3.0d0*x")
        call put(text, "end subroutine thrice")
        call put(text, "")
        call put(text, "subroutine thrice_adjoint(n, y_b, x_b)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: y_b(n)")
        call put(text, "    real(8), intent(inout) :: x_b(n)")
        call put(text, "    x_b = x_b + 3.0d0*y_b")
        call put(text, "end subroutine thrice_adjoint")
    end function standins_text

    function driver_text() result(text)
        character(len=:), allocatable :: text

        text = ""
        call put(text, "program driver")
        call put(text, "    use evolve_vjp_mod, only: evolve_vjp")
        call put(text, "    use evolve_jvp_mod, only: evolve_jvp")
        call put(text, "    use sometimes_vjp_mod, only: sometimes_vjp")
        call put(text, "    use sometimes_jvp_mod, only: sometimes_jvp")
        call put(text, "    use relaxed_vjp_mod, only: relaxed_vjp")
        call put(text, "    use relaxed_jvp_mod, only: relaxed_jvp")
        call put(text, "    use loads_vjp_mod, only: loads_vjp")
        call put(text, "    use loads_jvp_mod, only: loads_jvp")
        call put(text, "    use chain_vjp_mod, only: chain_vjp")
        call put(text, "    use chain_jvp_mod, only: chain_jvp")
        call put(text, "    use armcall_vjp_mod, only: armcall_vjp")
        call put(text, "    implicit none")
        call put(text, "    real(8), parameter :: h = 1.0d-6")
        call put(text, "    integer, parameter :: n = 6, nnz = 3*n - 2, nt = 5")
        call put(text, "    integer :: failures, d")
        call put(text, "")
        call put(text, "    failures = 0")
        call put(text, "    do d = 1, 3")
        call put(text, "        call case_evolve(d, .false.)")
        call put(text, "        call case_evolve(d, .true.)")
        call put(text, "        call case_sometimes(d)")
        call put(text, "        call case_relaxed(d)")
        call put(text, "        call case_loads(d)")
        call put(text, "    end do")
        call put(text, "    call case_chain(1.5d0)")
        call put(text, "    call case_chain(0.5d0)")
        call put(text, "    call case_chain(-0.5d0)")
        call put(text, "    call case_armcall(1.5d0, 1, 2.0d0)")
        call put(text, "    call case_armcall(0.5d0, 0, 3.0d0)")
        call put(text, "    call case_armcall(-0.5d0, 2, 2.0d0)")
        call put(text, "    if (failures > 0) error stop 1")
        call put(text, "")
        call put(text, "contains")
        call put(text, "")
        call put(text, "    subroutine fill(x, a, b, c)")
        call put(text, "        !! Deterministic values a + b sin(c i + 0.3).")
        call put(text, "        real(8), intent(out) :: x(:)")
        call put(text, "        real(8), intent(in) :: a, b, c")
        call put(text, "        integer :: i")
        call put(text, "        do i = 1, size(x)")
        call put(text, "            x(i) = a + b*sin(c*i + 0.3d0)")
        call put(text, "        end do")
        call put(text, "    end subroutine fill")
        call put(text, "")
        call put(text, "    subroutine compare(label, d, tangent, adjoint, fd)")
        call put(text, "        !! <w, J d> from the JVP, <J^T w, d> from the VJP and the central")
        call put(text, "        !! difference of <w, y> along d.")
        call put(text, "        character(len=*), intent(in) :: label")
        call put(text, "        integer, intent(in) :: d")
        call put(text, "        real(8), intent(in) :: tangent, adjoint, fd")
        call put(text, "        real(8) :: scale")
        call put(text, "        scale = max(1.0d0, abs(adjoint))")
        call put(text, "        if (abs(adjoint - tangent) > 1.0d-12*scale .or. &")
        call put(text, "            abs(adjoint - fd) > 1.0d-6*scale) then")
        call put(text, "            print '(a, a, i0, 3es24.15)', label, ' direction ', d, tangent, &")
        call put(text, "                adjoint, fd")
        call put(text, "            failures = failures + 1")
        call put(text, "        end if")
        call put(text, "    end subroutine compare")
        call put(text, "")
        call put(text, "    subroutine expect_status(label, info, want)")
        call put(text, "        character(len=*), intent(in) :: label")
        call put(text, "        integer, intent(in) :: info, want")
        call put(text, "        if (info /= want) then")
        call put(text, "            print *, label, ' status ', info, ' want ', want")
        call put(text, "            failures = failures + 1")
        call put(text, "        end if")
        call put(text, "    end subroutine expect_status")
        call put(text, "")
        call put(text, "    subroutine case_evolve(d, fail)")
        call put(text, "        !! A time loop: assembly from the parameters and the previous state,")
        call put(text, "        !! then a solve whose rule writes a status in both sweeps.")
        call put(text, "        integer, intent(in) :: d")
        call put(text, "        logical, intent(in) :: fail")
        call put(text, "        real(8) :: k(n + 1), dk(n + 1), kb(n + 1), f(n), df(n), fb(n)")
        call put(text, "        real(8) :: x0(n), dx0(n), x0b(n), x(n), x_d(n), wb(n), seed(n)")
        call put(text, "        real(8) :: xp(n), xm(n), ref(n)")
        call put(text, "        integer :: info, info_ref")
        call put(text, "        call fill(k, 1.0d0, 0.3d0, 0.9d0)")
        call put(text, "        call fill(dk, 0.0d0, 1.0d0, 0.6d0*d)")
        call put(text, "        call fill(f, 0.5d0, 1.0d0, 1.3d0)")
        call put(text, "        call fill(df, 0.0d0, 1.0d0, 0.8d0*d)")
        call put(text, "        call fill(x0, 0.2d0, 0.5d0, 0.7d0)")
        call put(text, "        call fill(dx0, 0.0d0, 1.0d0, 0.5d0*d)")
        call put(text, "        call fill(wb, 0.3d0, 1.0d0, 0.4d0 + d)")
        call put(text, "        seed = wb")
        call put(text, "        if (fail) seed(2) = 2.0d6")
        call put(text, "        info = -1")
        call put(text, "        call evolve_vjp(n, nnz, nt, k, f, x0, x, info, seed, kb, fb, x0b)")
        call put(text, "        call evolve(n, nnz, nt, k, f, x0, ref, info_ref)")
        call put(text, "        if (fail) then")
        call put(text, "            ! The rule's adjoint sets the status in the reverse sweep.")
        call put(text, "            call expect_status('evolve reverse sweep', info, 3)")
        call put(text, "            ! The primal call sets it in the forward sweep.")
        call put(text, "            seed = wb")
        call put(text, "            call evolve_vjp(n, nnz, nt, k, f + 2.0d6, x0, x, info, seed, kb, &")
        call put(text, "                fb, x0b)")
        call put(text, "            call expect_status('evolve forward sweep', info, 2)")
        call put(text, "            return")
        call put(text, "        end if")
        call put(text, "        call expect_status('evolve', info, 0)")
        call put(text, "        if (any(abs(x - ref) > 1.0d-14)) then")
        call put(text, "            print *, 'evolve primal', x - ref")
        call put(text, "            failures = failures + 1")
        call put(text, "        end if")
        call put(text, "        call evolve_jvp(n, nnz, nt, k, dk, f, df, x0, dx0, x, x_d, info)")
        call put(text, "        call evolve(n, nnz, nt, k + h*dk, f + h*df, x0 + h*dx0, xp, info)")
        call put(text, "        call evolve(n, nnz, nt, k - h*dk, f - h*df, x0 - h*dx0, xm, info)")
        call put(text, "        call compare('evolve', d, sum(wb*x_d), &")
        call put(text, "            sum(kb*dk) + sum(fb*df) + sum(x0b*dx0), sum(wb*(xp - xm))/(2*h))")
        call put(text, "    end subroutine case_evolve")
        call put(text, "")
        call put(text, "    subroutine case_sometimes(d)")
        call put(text, "        !! The solve sits in a branch inside the time loop.")
        call put(text, "        integer, intent(in) :: d")
        call put(text, "        real(8) :: k(n + 1), dk(n + 1), kb(n + 1), f(n), df(n), fb(n)")
        call put(text, "        real(8) :: x0(n), dx0(n), x0b(n), x(n), x_d(n), wb(n), seed(n)")
        call put(text, "        real(8) :: xp(n), xm(n)")
        call put(text, "        integer :: info, info_ref")
        call put(text, "        call fill(k, 1.0d0, 0.3d0, 0.9d0)")
        call put(text, "        call fill(dk, 0.0d0, 1.0d0, 0.6d0*d)")
        call put(text, "        call fill(f, 0.5d0, 1.0d0, 1.3d0)")
        call put(text, "        call fill(df, 0.0d0, 1.0d0, 0.8d0*d)")
        call put(text, "        call fill(x0, 0.2d0, 0.5d0, 0.7d0)")
        call put(text, "        call fill(dx0, 0.0d0, 1.0d0, 0.5d0*d)")
        call put(text, "        call fill(wb, 0.3d0, 1.0d0, 0.4d0 + d)")
        call put(text, "        seed = wb")
        call put(text, "        call sometimes_vjp(n, nnz, nt, k, f, x0, x, info, seed, kb, fb, x0b)")
        call put(text, "        call expect_status('sometimes', info, 0)")
        call put(text, "        call sometimes_jvp(n, nnz, nt, k, dk, f, df, x0, dx0, x, x_d, info)")
        call put(text, "        call sometimes(n, nnz, nt, k + h*dk, f + h*df, x0 + h*dx0, xp, info)")
        call put(text, "        call sometimes(n, nnz, nt, k - h*dk, f - h*df, x0 - h*dx0, xm, info)")
        call put(text, "        call compare('sometimes', d, sum(wb*x_d), &")
        call put(text, "            sum(kb*dk) + sum(fb*df) + sum(x0b*dx0), sum(wb*(xp - xm))/(2*h))")
        call put(text, "    end subroutine case_sometimes")
        call put(text, "")
        call put(text, "    subroutine case_relaxed(d)")
        call put(text, "        !! A call whose argument is inout.")
        call put(text, "        integer, intent(in) :: d")
        call put(text, "        real(8) :: a(n), da(n), ab(n), x0(n), dx0(n), x0b(n), x(n), x_d(n)")
        call put(text, "        real(8) :: wb(n), seed(n), xp(n), xm(n)")
        call put(text, "        call fill(a, -0.1d0, 0.3d0, 0.8d0)")
        call put(text, "        call fill(da, 0.0d0, 1.0d0, 0.6d0*d)")
        call put(text, "        call fill(x0, 0.5d0, 0.5d0, 0.7d0)")
        call put(text, "        call fill(dx0, 0.0d0, 1.0d0, 0.5d0*d)")
        call put(text, "        call fill(wb, 0.3d0, 1.0d0, 0.4d0 + d)")
        call put(text, "        seed = wb")
        call put(text, "        call relaxed_vjp(n, nt, a, x0, x, seed, ab, x0b)")
        call put(text, "        call relaxed_jvp(n, nt, a, da, x0, dx0, x, x_d)")
        call put(text, "        call relaxed(n, nt, a + h*da, x0 + h*dx0, xp)")
        call put(text, "        call relaxed(n, nt, a - h*da, x0 - h*dx0, xm)")
        call put(text, "        call compare('relaxed', d, sum(wb*x_d), sum(ab*da) + sum(x0b*dx0), &")
        call put(text, "            sum(wb*(xp - xm))/(2*h))")
        call put(text, "    end subroutine case_relaxed")
        call put(text, "")
        call put(text, "    subroutine case_loads(d)")
        call put(text, "        !! The fortsparse solve of an assembly, once per load case.")
        call put(text, "        integer, intent(in) :: d")
        call put(text, "        real(8) :: k(n + 1), dk(n + 1), kb(n + 1), f(n), df(n), fb(n)")
        call put(text, "        real(8) :: w(nt), dw(nt), wbar(nt), s, s_d, sb, sp, sm")
        call put(text, "        call fill(k, 1.0d0, 0.3d0, 0.9d0)")
        call put(text, "        call fill(dk, 0.0d0, 1.0d0, 0.6d0*d)")
        call put(text, "        call fill(f, 0.5d0, 1.0d0, 1.3d0)")
        call put(text, "        call fill(df, 0.0d0, 1.0d0, 0.8d0*d)")
        call put(text, "        call fill(w, 1.0d0, 0.5d0, 0.5d0)")
        call put(text, "        call fill(dw, 0.0d0, 1.0d0, 0.9d0*d)")
        call put(text, "        sb = 0.7d0")
        call put(text, "        call loads_vjp(n, nnz, nt, k, f, w, s, sb, kb, fb, wbar)")
        call put(text, "        call loads_jvp(n, nnz, nt, k, dk, f, df, w, dw, s, s_d)")
        call put(text, "        call loads(n, nnz, nt, k + h*dk, f + h*df, w + h*dw, sp)")
        call put(text, "        call loads(n, nnz, nt, k - h*dk, f - h*df, w - h*dw, sm)")
        call put(text, "        call compare('loads', d, 0.7d0*s_d, &")
        call put(text, "            sum(kb*dk) + sum(fb*df) + sum(wbar*dw), 0.7d0*(sp - sm)/(2*h))")
        call put(text, "    end subroutine case_loads")
        call put(text, "")
        call put(text, "    subroutine case_chain(x)")
        call put(text, "        !! An else-if chain in the procedure body.")
        call put(text, "        real(8), intent(in) :: x")
        call put(text, "        real(8) :: y, y_d, yb, xb, yp, ym")
        call put(text, "        yb = 1.0d0")
        call put(text, "        call chain_vjp(x, y, yb, xb)")
        call put(text, "        call chain_jvp(x, 1.0d0, y, y_d)")
        call put(text, "        call chain(x + h, yp)")
        call put(text, "        call chain(x - h, ym)")
        call put(text, "        call compare('chain', nint(10*x), y_d, xb, (yp - ym)/(2*h))")
        call put(text, "    end subroutine case_chain")
        call put(text, "")
        call put(text, "    subroutine case_armcall(x1, info_want, factor)")
        call put(text, "        !! Rule calls and status writes in the arms of nested branches.")
        call put(text, "        real(8), intent(in) :: x1, factor")
        call put(text, "        integer, intent(in) :: info_want")
        call put(text, "        real(8) :: x(n), y(n), yb(n), xb(n), wb(n)")
        call put(text, "        integer :: info")
        call put(text, "        call fill(x, 0.3d0, 0.2d0, 0.9d0)")
        call put(text, "        x(1) = x1")
        call put(text, "        call fill(wb, 0.3d0, 1.0d0, 0.4d0)")
        call put(text, "        yb = wb")
        call put(text, "        call armcall_vjp(n, x, y, info, yb, xb)")
        call put(text, "        call expect_status('armcall', info, info_want)")
        call put(text, "        if (any(abs(xb - factor*wb) > 1.0d-14) .or. &")
        call put(text, "            any(abs(y - factor*x) > 1.0d-14)) then")
        call put(text, "            print *, 'armcall', x1, xb, y")
        call put(text, "            failures = failures + 1")
        call put(text, "        end if")
        call put(text, "    end subroutine case_armcall")
        call put(text, "")
        call put(text, "end program driver")
    end function driver_text

end program test_call_rule_loop_oracle
