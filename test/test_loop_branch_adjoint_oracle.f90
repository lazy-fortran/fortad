program test_loop_branch_adjoint_oracle
    !! Reverse mode through branches inside loops, checked on eight OpenMP
    !! threads against central differences and against the forward mode.
    !!
    !! Each case seeds the output with w and the inputs with a direction d and
    !! requires <w, J d> from the JVP, <J^T w, d> from the VJP and the central
    !! difference of <w, y> along d to agree, for three directions:
    !!
    !! - assemble: tridiagonal CSC assembly whose branches depend on the loop
    !!   index only and move an integer entry counter
    !! - piecewise: value-dependent if / else if / else feeding a temporary
    !! - branch_sum: a scalar accumulated in both arms, and a branch on the
    !!   accumulator itself, whose outcome must be taped
    !! - nest_sum: a branch in a loop nest, one condition reading the
    !!   accumulator
    !! - recur: a nonlinear recurrence with else-if, an integer counter and an
    !!   accumulator in the condition, reversed backwards over its tape
    !! - heat: the assembly followed by a sparse solve with a call rule
    !! - clip_twice: a branching loop followed by an opaque call with a rule
    !!
    !! Before reverse mode reversed control flow, every one of these was
    !! refused because the loop contained a branch.
    use fortad, only: fad_vjp, fad_jvp, fad_add_call_rule, fad_clear_rules, &
        fad_result_t
    implicit none

    character(len=1), parameter :: nl = achar(10)
    character(len=*), parameter :: dir = "build/oracle_loop_branch_adjoint"
    character(len=12), parameter :: procs(7) = [character(len=12) :: &
        "assemble", "piecewise", "branch_sum", "nest_sum", "recur", "heat", &
        "clip_twice"]
    character(len=8), parameter :: deps(7) = [character(len=8) :: &
        "val", "r", "s", "s", "y", "u", "y"]
    character(len=:), allocatable :: generated
    type(fad_result_t) :: res
    integer :: stat, unit, i

    call execute_command_line("mkdir -p "//dir, exitstat=stat)
    call fad_clear_rules()
    call fad_add_call_rule("twice", 3, &
        tangent=[character(len=64) :: "call twice($1, $2d, $3d)"], &
        adjoint=[character(len=64) :: "call twice_adjoint($1, $3b, $2b)"], &
        stat=stat)
    if (stat /= 0) error stop "twice rule registration failed"
    call fad_add_call_rule("fortsparse_csc_solve", 7, &
        tangent=[character(len=96) :: "call fortsparse_csc_solve_tangent("// &
        "$1, $2, $3, $4, $5, $7, $5d, $6d, $7d)"], &
        adjoint=[character(len=96) :: "call fortsparse_csc_solve_adjoint("// &
        "$1, $2, $3, $4, $5, $7, $7b, $5b, $6b)"], stat=stat)
    if (stat /= 0) error stop "solve rule registration failed"

    generated = standins_text()
    do i = 1, size(procs)
        res = fad_vjp(primal_text(), independents(i), trim(deps(i)), &
            name=trim(procs(i))//"_vjp", module_name=trim(procs(i))//"_vjp_mod", &
            from=trim(procs(i)))
        if (.not. res%ok) then
            print *, "FAIL: fad_vjp ", trim(procs(i)), ": ", res%message
            error stop 1
        end if
        generated = generated//res%code//nl
        res = fad_jvp(primal_text(), independents(i), &
            name=trim(procs(i))//"_jvp", module_name=trim(procs(i))//"_jvp_mod", &
            from=trim(procs(i)))
        if (.not. res%ok) then
            print *, "FAIL: fad_jvp ", trim(procs(i)), ": ", res%message
            error stop 1
        end if
        generated = generated//res%code//nl
    end do
    call fad_clear_rules()

    call write_file(dir//"/primal.f90", primal_text())
    call write_file(dir//"/generated.f90", generated)
    call write_file(dir//"/driver.f90", driver_text())
    call execute_command_line("cd "//dir//" && gfortran -O2 -fopenmp -o run "// &
        "primal.f90 generated.f90 driver.f90 > build.log 2>&1", exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: generated code did not compile"
        call show_file(dir//"/build.log")
        error stop 1
    end if
    call execute_command_line("cd "//dir//" && OMP_NUM_THREADS=8 ./run > out.txt 2>&1", &
        exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: derivative mismatch"
        call show_file(dir//"/out.txt")
        error stop 1
    end if
    print *, "test_loop_branch_adjoint_oracle: passed"

contains

    function independents(i) result(names)
        integer, intent(in) :: i
        character(len=:), allocatable :: names(:)

        select case (i)
        case (1)
            names = [character(len=1) :: "k", "v"]
        case (2, 7)
            names = [character(len=1) :: "u"]
        case (3)
            names = [character(len=1) :: "u", "w"]
        case (4)
            names = [character(len=1) :: "a", "x"]
        case (5)
            names = [character(len=2) :: "u", "x0"]
        case default
            names = [character(len=1) :: "k", "v", "f"]
        end select
    end function independents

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
        call put(text, "subroutine assemble(n, k, v, val, row_idx, col_ptr)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: k(n + 1), v")
        call put(text, "    real(8), intent(out) :: val(3*n - 2)")
        call put(text, "    integer, intent(out) :: row_idx(3*n - 2), col_ptr(n + 1)")
        call put(text, "    integer :: j, e")
        call put(text, "    e = 0")
        call put(text, "    col_ptr(1) = 1")
        call put(text, "    do j = 1, n")
        call put(text, "        if (j > 1) then")
        call put(text, "            e = e + 1")
        call put(text, "            row_idx(e) = j - 1")
        call put(text, "            val(e) = -k(j) + 0.5d0*v")
        call put(text, "        end if")
        call put(text, "        e = e + 1")
        call put(text, "        row_idx(e) = j")
        call put(text, "        val(e) = k(j) + k(j + 1)")
        call put(text, "        if (j < n) then")
        call put(text, "            e = e + 1")
        call put(text, "            row_idx(e) = j + 1")
        call put(text, "            val(e) = -k(j + 1) - 0.5d0*v")
        call put(text, "        end if")
        call put(text, "        col_ptr(j + 1) = e + 1")
        call put(text, "    end do")
        call put(text, "end subroutine assemble")
        call put(text, "")
        call put(text, "subroutine piecewise(n, u, r)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: u(n)")
        call put(text, "    real(8), intent(out) :: r(n)")
        call put(text, "    integer :: i")
        call put(text, "    real(8) :: t")
        call put(text, "    do i = 1, n")
        call put(text, "        if (u(i) > 0.5d0) then")
        call put(text, "            t = u(i)**2")
        call put(text, "        else if (u(i) > -0.5d0) then")
        call put(text, "            t = sin(u(i))")
        call put(text, "        else")
        call put(text, "            t = -u(i)")
        call put(text, "        end if")
        call put(text, "        r(i) = t*u(i) + t")
        call put(text, "    end do")
        call put(text, "end subroutine piecewise")
        call put(text, "")
        call put(text, "subroutine branch_sum(n, u, w, s)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: u(n), w")
        call put(text, "    real(8), intent(out) :: s")
        call put(text, "    integer :: i")
        call put(text, "    s = 0.0d0")
        call put(text, "    do i = 1, n")
        call put(text, "        if (u(i) > 0.0d0) then")
        call put(text, "            s = s + w*u(i)**2")
        call put(text, "        else")
        call put(text, "            s = s - w*u(i)")
        call put(text, "        end if")
        call put(text, "        if (s > 1.0d0) then")
        call put(text, "            s = s + 0.5d0*u(i)")
        call put(text, "        end if")
        call put(text, "    end do")
        call put(text, "end subroutine branch_sum")
        call put(text, "")
        call put(text, "subroutine nest_sum(n, m, a, x, s)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n, m")
        call put(text, "    real(8), intent(in) :: a(n, m), x(m)")
        call put(text, "    real(8), intent(out) :: s")
        call put(text, "    integer :: i, j")
        call put(text, "    s = 0.0d0")
        call put(text, "    do i = 1, n")
        call put(text, "        do j = 1, m")
        call put(text, "            if (a(i, j) > 0.0d0) then")
        call put(text, "                s = s + a(i, j)*x(j)**2")
        call put(text, "            else if (i == j .or. s > 4.0d0) then")
        call put(text, "                s = s + sin(x(j))*a(i, j)")
        call put(text, "            end if")
        call put(text, "        end do")
        call put(text, "    end do")
        call put(text, "end subroutine nest_sum")
        call put(text, "")
        call put(text, "subroutine recur(n, u, x0, y)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: u(n), x0")
        call put(text, "    real(8), intent(out) :: y")
        call put(text, "    integer :: i, m")
        call put(text, "    real(8) :: x, z")
        call put(text, "    x = x0")
        call put(text, "    m = 0")
        call put(text, "    z = 0.0d0")
        call put(text, "    do i = 1, n")
        call put(text, "        m = m + 1")
        call put(text, "        z = z + u(i)")
        call put(text, "        if (x > 1.0d0) then")
        call put(text, "            x = 0.5d0*x*u(i)")
        call put(text, "        else if (m > 3 .and. z > 2.5d0) then")
        call put(text, "            x = x + sin(x)*u(i)")
        call put(text, "        else")
        call put(text, "            x = x + u(i)**2")
        call put(text, "        end if")
        call put(text, "    end do")
        call put(text, "    y = x")
        call put(text, "end subroutine recur")
        call put(text, "")
        call put(text, "subroutine heat(n, nnz, k, v, f, u)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n, nnz")
        call put(text, "    real(8), intent(in) :: k(n + 1), v, f(n)")
        call put(text, "    real(8), intent(out) :: u(n)")
        call put(text, "    real(8) :: val(nnz)")
        call put(text, "    integer :: row_idx(nnz), col_ptr(n + 1)")
        call put(text, "    integer :: j, e")
        call put(text, "    e = 0")
        call put(text, "    col_ptr(1) = 1")
        call put(text, "    do j = 1, n")
        call put(text, "        if (j > 1) then")
        call put(text, "            e = e + 1")
        call put(text, "            row_idx(e) = j - 1")
        call put(text, "            val(e) = -k(j) + 0.5d0*v")
        call put(text, "        end if")
        call put(text, "        e = e + 1")
        call put(text, "        row_idx(e) = j")
        call put(text, "        val(e) = k(j) + k(j + 1)")
        call put(text, "        if (j < n) then")
        call put(text, "            e = e + 1")
        call put(text, "            row_idx(e) = j + 1")
        call put(text, "            val(e) = -k(j + 1) - 0.5d0*v")
        call put(text, "        end if")
        call put(text, "        col_ptr(j + 1) = e + 1")
        call put(text, "    end do")
        call put(text, "    call fortsparse_csc_solve(n, nnz, col_ptr, row_idx, val, f, u)")
        call put(text, "end subroutine heat")
        call put(text, "")
        call put(text, "subroutine clip_twice(n, u, y)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: u(n)")
        call put(text, "    real(8), intent(out) :: y(n)")
        call put(text, "    real(8) :: r(n)")
        call put(text, "    integer :: i")
        call put(text, "    do i = 1, n")
        call put(text, "        if (u(i) > 0.0d0) then")
        call put(text, "            r(i) = u(i)**2")
        call put(text, "        else")
        call put(text, "            r(i) = 0.1d0*u(i)")
        call put(text, "        end if")
        call put(text, "    end do")
        call put(text, "    call twice(n, r, y)")
        call put(text, "end subroutine clip_twice")
    end function primal_text

    function standins_text() result(text)
        character(len=:), allocatable :: text

        text = ""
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
        call put(text, "subroutine fortsparse_csc_solve(n, nnz, col_ptr, row_idx, val, f, u)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n, nnz, col_ptr(n + 1), row_idx(nnz)")
        call put(text, "    real(8), intent(in) :: val(nnz), f(n)")
        call put(text, "    real(8), intent(out) :: u(n)")
        call put(text, "    real(8) :: a(n, n)")
        call put(text, "    call csc_dense(n, nnz, col_ptr, row_idx, val, a)")
        call put(text, "    call dense_solve(n, a, f, u)")
        call put(text, "end subroutine fortsparse_csc_solve")
        call put(text, "")
        call put(text, "subroutine fortsparse_csc_solve_tangent(n, nnz, col_ptr, row_idx, val, u, &")
        call put(text, "        val_d, f_d, u_d)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n, nnz, col_ptr(n + 1), row_idx(nnz)")
        call put(text, "    real(8), intent(in) :: val(nnz), u(n), val_d(nnz), f_d(n)")
        call put(text, "    real(8), intent(out) :: u_d(n)")
        call put(text, "    real(8) :: a(n, n), a_d(n, n)")
        call put(text, "    call csc_dense(n, nnz, col_ptr, row_idx, val, a)")
        call put(text, "    call csc_dense(n, nnz, col_ptr, row_idx, val_d, a_d)")
        call put(text, "    call dense_solve(n, a, f_d - matmul(a_d, u), u_d)")
        call put(text, "end subroutine fortsparse_csc_solve_tangent")
        call put(text, "")
        call put(text, "subroutine fortsparse_csc_solve_adjoint(n, nnz, col_ptr, row_idx, val, u, &")
        call put(text, "        u_b, val_b, f_b)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n, nnz, col_ptr(n + 1), row_idx(nnz)")
        call put(text, "    real(8), intent(in) :: val(nnz), u(n), u_b(n)")
        call put(text, "    real(8), intent(inout) :: val_b(nnz), f_b(n)")
        call put(text, "    real(8) :: a(n, n), lam(n)")
        call put(text, "    integer :: j, p")
        call put(text, "    call csc_dense(n, nnz, col_ptr, row_idx, val, a)")
        call put(text, "    call dense_solve(n, transpose(a), u_b, lam)")
        call put(text, "    f_b = f_b + lam")
        call put(text, "    do j = 1, n")
        call put(text, "        do p = col_ptr(j), col_ptr(j + 1) - 1")
        call put(text, "            val_b(p) = val_b(p) - lam(row_idx(p))*u(j)")
        call put(text, "        end do")
        call put(text, "    end do")
        call put(text, "end subroutine fortsparse_csc_solve_adjoint")
    end function standins_text

    function driver_text() result(text)
        character(len=:), allocatable :: text

        text = ""
        call put(text, "program driver")
        call put(text, "    use assemble_vjp_mod, only: assemble_vjp")
        call put(text, "    use assemble_jvp_mod, only: assemble_jvp")
        call put(text, "    use piecewise_vjp_mod, only: piecewise_vjp")
        call put(text, "    use piecewise_jvp_mod, only: piecewise_jvp")
        call put(text, "    use branch_sum_vjp_mod, only: branch_sum_vjp")
        call put(text, "    use branch_sum_jvp_mod, only: branch_sum_jvp")
        call put(text, "    use nest_sum_vjp_mod, only: nest_sum_vjp")
        call put(text, "    use nest_sum_jvp_mod, only: nest_sum_jvp")
        call put(text, "    use recur_vjp_mod, only: recur_vjp")
        call put(text, "    use recur_jvp_mod, only: recur_jvp")
        call put(text, "    use heat_vjp_mod, only: heat_vjp")
        call put(text, "    use heat_jvp_mod, only: heat_jvp")
        call put(text, "    use clip_twice_vjp_mod, only: clip_twice_vjp")
        call put(text, "    use clip_twice_jvp_mod, only: clip_twice_jvp")
        call put(text, "    implicit none")
        call put(text, "    real(8), parameter :: h = 1.0d-6")
        call put(text, "    integer :: failures, d")
        call put(text, "")
        call put(text, "    failures = 0")
        call put(text, "    do d = 1, 3")
        call put(text, "        call case_assemble(d)")
        call put(text, "        call case_piecewise(d)")
        call put(text, "        call case_branch_sum(d)")
        call put(text, "        call case_nest_sum(d)")
        call put(text, "        call case_recur(d)")
        call put(text, "        call case_heat(d)")
        call put(text, "        call case_clip_twice(d)")
        call put(text, "    end do")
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
        call put(text, "    subroutine away(x, t)")
        call put(text, "        !! Keep x at least 1e-3 from the branch threshold t.")
        call put(text, "        real(8), intent(inout) :: x(:)")
        call put(text, "        real(8), intent(in) :: t")
        call put(text, "        where (abs(x - t) < 1.0d-3) x = t + 1.0d-2")
        call put(text, "    end subroutine away")
        call put(text, "")
        call put(text, "    subroutine compare(label, d, tangent, adjoint, fd)")
        call put(text, "        !! <ybar, J dx> from the JVP, <J^T ybar, dx> from the VJP and the")
        call put(text, "        !! central difference of <ybar, y> along dx.")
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
        call put(text, "    subroutine case_assemble(d)")
        call put(text, "        integer, intent(in) :: d")
        call put(text, "        integer, parameter :: n = 7, nz = 3*n - 2")
        call put(text, "        real(8) :: k(n + 1), dk(n + 1), kb(n + 1), v, dv, vb")
        call put(text, "        real(8) :: val(nz), val_d(nz), wb(nz), seed(nz), vp(nz), vm(nz), ref(nz)")
        call put(text, "        integer :: ri(nz), cp(n + 1), ri_ref(nz), cp_ref(n + 1)")
        call put(text, "        call fill(k, 1.5d0, 0.4d0, 0.7d0)")
        call put(text, "        call fill(dk, 0.0d0, 1.0d0, 1.1d0*d)")
        call put(text, "        call fill(wb, 0.2d0, 1.0d0, 0.9d0 + d)")
        call put(text, "        v = 0.4d0")
        call put(text, "        dv = 0.3d0*d")
        call put(text, "        seed = wb")
        call put(text, "        call assemble_vjp(n, k, v, val, ri, cp, seed, kb, vb)")
        call put(text, "        call assemble(n, k, v, ref, ri_ref, cp_ref)")
        call put(text, "        if (any(val /= ref) .or. any(ri /= ri_ref) .or. any(cp /= cp_ref)) then")
        call put(text, "            print *, 'assemble primal'")
        call put(text, "            failures = failures + 1")
        call put(text, "        end if")
        call put(text, "        call assemble_jvp(n, k, dk, v, dv, val, val_d, ri, cp)")
        call put(text, "        call assemble(n, k + h*dk, v + h*dv, vp, ri, cp)")
        call put(text, "        call assemble(n, k - h*dk, v - h*dv, vm, ri, cp)")
        call put(text, "        call compare('assemble', d, sum(wb*val_d), sum(kb*dk) + vb*dv, &")
        call put(text, "            sum(wb*(vp - vm))/(2*h))")
        call put(text, "    end subroutine case_assemble")
        call put(text, "")
        call put(text, "    subroutine case_piecewise(d)")
        call put(text, "        integer, intent(in) :: d")
        call put(text, "        integer, parameter :: n = 20000")
        call put(text, "        real(8), allocatable :: u(:), du(:), ub(:), r(:), r_d(:), wb(:), seed(:)")
        call put(text, "        real(8), allocatable :: rp(:), rm(:)")
        call put(text, "        allocate (u(n), du(n), ub(n), r(n), r_d(n), wb(n), seed(n), rp(n), rm(n))")
        call put(text, "        call fill(u, 0.0d0, 1.5d0, 0.37d0)")
        call put(text, "        call away(u, 0.5d0)")
        call put(text, "        call away(u, -0.5d0)")
        call put(text, "        call fill(du, 0.0d0, 1.0d0, 0.5d0*d)")
        call put(text, "        call fill(wb, 0.1d0, 1.0d0, 0.23d0 + d)")
        call put(text, "        seed = wb")
        call put(text, "        call piecewise_vjp(n, u, r, seed, ub)")
        call put(text, "        call piecewise_jvp(n, u, du, r, r_d)")
        call put(text, "        call piecewise(n, u + h*du, rp)")
        call put(text, "        call piecewise(n, u - h*du, rm)")
        call put(text, "        call compare('piecewise', d, sum(wb*r_d), sum(ub*du), &")
        call put(text, "            sum(wb*(rp - rm))/(2*h))")
        call put(text, "    end subroutine case_piecewise")
        call put(text, "")
        call put(text, "    subroutine case_branch_sum(d)")
        call put(text, "        integer, intent(in) :: d")
        call put(text, "        integer, parameter :: n = 50")
        call put(text, "        real(8) :: u(n), du(n), ub(n), w, dw, wb, s, s_d, sb, sp, sm")
        call put(text, "        call fill(u, 0.1d0, 0.8d0, 0.61d0)")
        call put(text, "        call away(u, 0.0d0)")
        call put(text, "        call fill(du, 0.0d0, 1.0d0, 0.7d0*d)")
        call put(text, "        w = 0.8d0")
        call put(text, "        dw = 0.5d0*d")
        call put(text, "        sb = 1.3d0")
        call put(text, "        call branch_sum_vjp(n, u, w, s, sb, ub, wb)")
        call put(text, "        call branch_sum_jvp(n, u, du, w, dw, s, s_d)")
        call put(text, "        call branch_sum(n, u + h*du, w + h*dw, sp)")
        call put(text, "        call branch_sum(n, u - h*du, w - h*dw, sm)")
        call put(text, "        call compare('branch_sum', d, 1.3d0*s_d, sum(ub*du) + wb*dw, &")
        call put(text, "            1.3d0*(sp - sm)/(2*h))")
        call put(text, "    end subroutine case_branch_sum")
        call put(text, "")
        call put(text, "    subroutine case_nest_sum(d)")
        call put(text, "        integer, intent(in) :: d")
        call put(text, "        integer, parameter :: n = 5, m = 6")
        call put(text, "        real(8) :: a(n, m), da(n, m), ab(n, m), x(m), dx(m), xb(m)")
        call put(text, "        real(8) :: s, s_d, sb, sp, sm")
        call put(text, "        integer :: k")
        call put(text, "        a = reshape([(0.9d0*sin(1.7d0*k + 0.2d0), k = 1, n*m)], [n, m])")
        call put(text, "        call away_matrix(a)")
        call put(text, "        da = reshape([(cos(0.3d0*d*k), k = 1, n*m)], [n, m])")
        call put(text, "        call fill(x, 0.3d0, 1.0d0, 0.9d0)")
        call put(text, "        call fill(dx, 0.0d0, 1.0d0, 0.4d0*d)")
        call put(text, "        sb = 0.7d0")
        call put(text, "        call nest_sum_vjp(n, m, a, x, s, sb, ab, xb)")
        call put(text, "        call nest_sum_jvp(n, m, a, da, x, dx, s, s_d)")
        call put(text, "        call nest_sum(n, m, a + h*da, x + h*dx, sp)")
        call put(text, "        call nest_sum(n, m, a - h*da, x - h*dx, sm)")
        call put(text, "        call compare('nest_sum', d, 0.7d0*s_d, sum(ab*da) + sum(xb*dx), &")
        call put(text, "            0.7d0*(sp - sm)/(2*h))")
        call put(text, "    end subroutine case_nest_sum")
        call put(text, "")
        call put(text, "    subroutine away_matrix(a)")
        call put(text, "        real(8), intent(inout) :: a(:, :)")
        call put(text, "        where (abs(a) < 1.0d-3) a = 1.0d-2")
        call put(text, "    end subroutine away_matrix")
        call put(text, "")
        call put(text, "    subroutine case_recur(d)")
        call put(text, "        integer, intent(in) :: d")
        call put(text, "        integer, parameter :: n = 12")
        call put(text, "        real(8) :: u(n), du(n), ub(n), x0, dx0, x0b, y, y_d, yb, yp, ym")
        call put(text, "        call fill(u, 0.9d0, 0.5d0, 0.83d0)")
        call put(text, "        call fill(du, 0.0d0, 1.0d0, 0.3d0*d)")
        call put(text, "        x0 = 0.4d0")
        call put(text, "        dx0 = 0.2d0*d")
        call put(text, "        yb = 0.9d0")
        call put(text, "        call recur_vjp(n, u, x0, y, yb, ub, x0b)")
        call put(text, "        call recur_jvp(n, u, du, x0, dx0, y, y_d)")
        call put(text, "        call recur(n, u + h*du, x0 + h*dx0, yp)")
        call put(text, "        call recur(n, u - h*du, x0 - h*dx0, ym)")
        call put(text, "        call compare('recur', d, 0.9d0*y_d, sum(ub*du) + x0b*dx0, &")
        call put(text, "            0.9d0*(yp - ym)/(2*h))")
        call put(text, "    end subroutine case_recur")
        call put(text, "")
        call put(text, "    subroutine case_heat(d)")
        call put(text, "        integer, intent(in) :: d")
        call put(text, "        integer, parameter :: n = 6, nnz = 3*n - 2")
        call put(text, "        real(8) :: k(n + 1), dk(n + 1), kb(n + 1), v, dv, vb, f(n), df(n), fb(n)")
        call put(text, "        real(8) :: u(n), u_d(n), wb(n), seed(n), up(n), um(n)")
        call put(text, "        call fill(k, 2.0d0, 0.5d0, 0.9d0)")
        call put(text, "        call fill(dk, 0.0d0, 1.0d0, 0.6d0*d)")
        call put(text, "        call fill(f, 0.5d0, 1.0d0, 1.3d0)")
        call put(text, "        call fill(df, 0.0d0, 1.0d0, 0.8d0*d)")
        call put(text, "        call fill(wb, 0.3d0, 1.0d0, 0.4d0 + d)")
        call put(text, "        v = 0.3d0")
        call put(text, "        dv = 0.4d0*d")
        call put(text, "        seed = wb")
        call put(text, "        call heat_vjp(n, nnz, k, v, f, u, seed, kb, vb, fb)")
        call put(text, "        call heat_jvp(n, nnz, k, dk, v, dv, f, df, u, u_d)")
        call put(text, "        call heat(n, nnz, k + h*dk, v + h*dv, f + h*df, up)")
        call put(text, "        call heat(n, nnz, k - h*dk, v - h*dv, f - h*df, um)")
        call put(text, "        call compare('heat', d, sum(wb*u_d), sum(kb*dk) + vb*dv + sum(fb*df), &")
        call put(text, "            sum(wb*(up - um))/(2*h))")
        call put(text, "    end subroutine case_heat")
        call put(text, "")
        call put(text, "    subroutine case_clip_twice(d)")
        call put(text, "        integer, intent(in) :: d")
        call put(text, "        integer, parameter :: n = 40")
        call put(text, "        real(8) :: u(n), du(n), ub(n), y(n), y_d(n), wb(n), seed(n), yp(n), ym(n)")
        call put(text, "        call fill(u, 0.0d0, 1.0d0, 0.77d0)")
        call put(text, "        call away(u, 0.0d0)")
        call put(text, "        call fill(du, 0.0d0, 1.0d0, 0.5d0*d)")
        call put(text, "        call fill(wb, 0.2d0, 1.0d0, 0.3d0 + d)")
        call put(text, "        seed = wb")
        call put(text, "        call clip_twice_vjp(n, u, y, seed, ub)")
        call put(text, "        call clip_twice_jvp(n, u, du, y, y_d)")
        call put(text, "        call clip_twice(n, u + h*du, yp)")
        call put(text, "        call clip_twice(n, u - h*du, ym)")
        call put(text, "        call compare('clip_twice', d, sum(wb*y_d), sum(ub*du), &")
        call put(text, "            sum(wb*(yp - ym))/(2*h))")
        call put(text, "    end subroutine case_clip_twice")
        call put(text, "")
        call put(text, "end program driver")
    end function driver_text

end program test_loop_branch_adjoint_oracle
