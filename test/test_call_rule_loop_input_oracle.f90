program test_call_rule_loop_input_oracle
    !! Rule calls in loops whose adjoint reads an input that every iteration
    !! overwrites, checked on eight OpenMP threads against central
    !! differences and against the forward mode.
    !!
    !! In `xi = x(i); call warp_grad(xi, y, g, h)` the rule's adjoint reads
    !! `xi`. The reverse loop restored the stored `xi` of each iteration, but
    !! the loop optimiser renamed that store and moved the copy behind the
    !! rule's statement, whose reads it cannot see. Every iteration then used
    !! the last iteration's `xi`, and the gradient was off by 75 %. The rule
    !! `warp_grad` is fortgen output. `wobble` also reads its output `h`, in a
    !! branch, in a nest, and with array elements as actuals.
    use fortad, only: fad_vjp, fad_jvp, fad_add_call_rule, fad_clear_rules, &
        fad_result_t
    implicit none

    character(len=1), parameter :: nl = achar(10)
    character(len=*), parameter :: dir = "build/oracle_call_rule_loop_input"
    character(len=8), parameter :: procs(4) = [character(len=8) :: &
        "model", "elements", "branched", "nested"]
    character(len=:), allocatable :: generated
    type(fad_result_t) :: res
    integer :: stat, i, s(2)

    call execute_command_line("mkdir -p "//dir, exitstat=stat)
    call fad_clear_rules()
    call fad_add_call_rule("warp_grad", intents="in,in,out,out", &
        tangent=[character(len=64) :: "call warp_grad_jvp($1, $2, $1d, $2d, $3d, $4d)"], &
        adjoint=[character(len=64) :: &
        "call warp_grad_adjoint($1, $2, $3b, $4b, $1b, $2b)"], stat=s(1))
    call fad_add_call_rule("wobble", intents="in,in,out,out", &
        tangent=[character(len=64) :: &
        "call wobble_tangent($1, $2, $4, $1d, $2d, $3d, $4d)"], &
        adjoint=[character(len=64) :: &
        "call wobble_adjoint($1, $2, $4, $3b, $4b, $1b, $2b)"], stat=s(2))
    if (any(s /= 0)) error stop "rule registration failed"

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
    call execute_command_line("cd "//dir//" && gfortran -O2 -fopenmp -o run "// &
        "rules.f90 primal.f90 generated.f90 driver.f90 > build.log 2>&1", &
        exitstat=stat)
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
    print *, "test_call_rule_loop_input_oracle: passed"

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
        call put(text, "subroutine model(n, x, y, z)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: x(n), y")
        call put(text, "    real(8), intent(out) :: z")
        call put(text, "    real(8) :: g, h, xi")
        call put(text, "    integer :: i")
        call put(text, "    z = 0.0d0")
        call put(text, "    do i = 1, n")
        call put(text, "        xi = x(i)")
        call put(text, "        call warp_grad(xi, y, g, h)")
        call put(text, "        z = z + g*h")
        call put(text, "    end do")
        call put(text, "end subroutine model")
        call put(text, "")
        call put(text, "subroutine elements(n, x, y, z)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: x(n), y")
        call put(text, "    real(8), intent(out) :: z")
        call put(text, "    real(8) :: g(n), h")
        call put(text, "    integer :: i")
        call put(text, "    z = 0.0d0")
        call put(text, "    do i = 1, n")
        call put(text, "        call wobble(x(i), y, g(i), h)")
        call put(text, "        z = z + g(i)*h")
        call put(text, "    end do")
        call put(text, "end subroutine elements")
        call put(text, "")
        call put(text, "subroutine branched(n, x, y, z)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n")
        call put(text, "    real(8), intent(in) :: x(n), y")
        call put(text, "    real(8), intent(out) :: z")
        call put(text, "    real(8) :: g, h, xi")
        call put(text, "    integer :: i")
        call put(text, "    z = 0.0d0")
        call put(text, "    do i = 1, n")
        call put(text, "        xi = 0.5d0*x(i)")
        call put(text, "        if (x(i) > 0.0d0) then")
        call put(text, "            call wobble(xi, y, g, h)")
        call put(text, "            z = z + g*h")
        call put(text, "        else")
        call put(text, "            z = z + xi**2")
        call put(text, "        end if")
        call put(text, "    end do")
        call put(text, "end subroutine branched")
        call put(text, "")
        call put(text, "subroutine nested(n, m, x, w, y, z)")
        call put(text, "    implicit none")
        call put(text, "    integer, intent(in) :: n, m")
        call put(text, "    real(8), intent(in) :: x(n), w(m), y")
        call put(text, "    real(8), intent(out) :: z")
        call put(text, "    real(8) :: g, h, xi")
        call put(text, "    integer :: i, j")
        call put(text, "    z = 0.0d0")
        call put(text, "    do i = 1, n")
        call put(text, "        do j = 1, m")
        call put(text, "            xi = x(i)*w(j)")
        call put(text, "            call wobble(xi, y, g, h)")
        call put(text, "            z = z + g*h")
        call put(text, "        end do")
        call put(text, "    end do")
        call put(text, "end subroutine nested")
    end function primal_text

    function rules_text() result(text)
        character(len=:), allocatable :: text

        text = ""
        call put(text, "")
        call put(text, "subroutine warp_grad(x, y, g, h)")
        call put(text, "    use, intrinsic :: iso_fortran_env, only: real64")
        call put(text, "    implicit none")
        call put(text, "    real(real64), intent(in) :: x, y")
        call put(text, "    real(real64), intent(out) :: g, h")
        call put(text, "    real(real64) :: x_sq, one_p_x_sq, inv_one_p_x_sq, x_y, sin_x_y, &")
        call put(text, "        inv_one_p_x_sq_sin_x_y, x_cube, neg_y, exp_neg_y, atan2_y_x, h_total")
        call put(text, "")
        call put(text, "    x_sq = x * x")
        call put(text, "    one_p_x_sq = 1.0_real64 + x_sq")
        call put(text, "    inv_one_p_x_sq = 1.0_real64 / one_p_x_sq")
        call put(text, "    x_y = x * y")
        call put(text, "    sin_x_y = sin(x_y)")
        call put(text, "    inv_one_p_x_sq_sin_x_y = inv_one_p_x_sq * sin_x_y")
        call put(text, "    x_cube = x * x * x")
        call put(text, "    neg_y = (-1.0_real64) * y")
        call put(text, "    exp_neg_y = exp(neg_y)")
        call put(text, "    atan2_y_x = atan2(y, x)")
        call put(text, "    h_total = (x_cube * exp_neg_y) + atan2_y_x")
        call put(text, "    g = inv_one_p_x_sq_sin_x_y")
        call put(text, "    h = h_total")
        call put(text, "end subroutine warp_grad")
        call put(text, "")
        call put(text, "")
        call put(text, "")
        call put(text, "subroutine warp_grad_jvp(x, y, x_d, y_d, g_d, h_d)")
        call put(text, "    use, intrinsic :: iso_fortran_env, only: real64")
        call put(text, "    implicit none")
        call put(text, "    real(real64), intent(in) :: x, y, x_d, y_d")
        call put(text, "    real(real64), intent(out) :: g_d, h_d")
        call put(text, "    real(real64) :: x_sq, one_p_x_sq, inv_one_p_x_sq, x_y, cos_x_y, inv_one_p_x_sq_sq, &")
        call put(text, "        sin_x_y, g_d_total, x_d_g_d_total_p_prod, y_sq, norm_sq_x_y, inv_norm_x_y_sq, &")
        call put(text, "        neg_y, exp_neg_y, h_d_total, x_cube, h_d_total_2, h_d_total_3")
        call put(text, "")
        call put(text, "    x_sq = x * x")
        call put(text, "    one_p_x_sq = 1.0_real64 + x_sq")
        call put(text, "    inv_one_p_x_sq = 1.0_real64 / one_p_x_sq")
        call put(text, "    x_y = x * y")
        call put(text, "    cos_x_y = cos(x_y)")
        call put(text, "    inv_one_p_x_sq_sq = inv_one_p_x_sq * inv_one_p_x_sq")
        call put(text, "    sin_x_y = sin(x_y)")
        call put(text, "    g_d_total = (y * inv_one_p_x_sq * cos_x_y) + ((-2.0_real64) * x * &")
        call put(text, "        inv_one_p_x_sq_sq * sin_x_y)")
        call put(text, "    x_d_g_d_total_p_prod = (x_d * g_d_total) + (x * y_d * inv_one_p_x_sq * cos_x_y)")
        call put(text, "    y_sq = y * y")
        call put(text, "    norm_sq_x_y = x_sq + y_sq")
        call put(text, "    inv_norm_x_y_sq = 1.0_real64 / norm_sq_x_y")
        call put(text, "    neg_y = (-1.0_real64) * y")
        call put(text, "    exp_neg_y = exp(neg_y)")
        call put(text, "    h_d_total = ((-1.0_real64) * y * inv_norm_x_y_sq) + (3.0_real64 * x_sq * exp_neg_y)")
        call put(text, "    x_cube = x * x * x")
        call put(text, "    h_d_total_2 = (x * inv_norm_x_y_sq) + ((-1.0_real64) * x_cube * exp_neg_y)")
        call put(text, "    h_d_total_3 = (x_d * h_d_total) + (y_d * h_d_total_2)")
        call put(text, "    g_d = x_d_g_d_total_p_prod")
        call put(text, "    h_d = h_d_total_3")
        call put(text, "end subroutine warp_grad_jvp")
        call put(text, "")
        call put(text, "")
        call put(text, "subroutine warp_grad_vjp(x, y, adj_g, adj_h, adj_x, adj_y)")
        call put(text, "    use, intrinsic :: iso_fortran_env, only: real64")
        call put(text, "    implicit none")
        call put(text, "    real(real64), intent(in) :: x, y, adj_g, adj_h")
        call put(text, "    real(real64), intent(out) :: adj_x, adj_y")
        call put(text, "    real(real64) :: x_sq, one_p_x_sq, inv_one_p_x_sq, x_y, cos_x_y, inv_one_p_x_sq_sq, &")
        call put(text, "        sin_x_y, adj_x_total, y_sq, norm_sq_x_y, inv_norm_x_y_sq, neg_y, exp_neg_y, &")
        call put(text, "        adj_x_total_2, adj_x_total_3, x_cube, adj_y_total, adj_h_adj_y_total_p_prod")
        call put(text, "")
        call put(text, "    x_sq = x * x")
        call put(text, "    one_p_x_sq = 1.0_real64 + x_sq")
        call put(text, "    inv_one_p_x_sq = 1.0_real64 / one_p_x_sq")
        call put(text, "    x_y = x * y")
        call put(text, "    cos_x_y = cos(x_y)")
        call put(text, "    inv_one_p_x_sq_sq = inv_one_p_x_sq * inv_one_p_x_sq")
        call put(text, "    sin_x_y = sin(x_y)")
        call put(text, "    adj_x_total = (y * inv_one_p_x_sq * cos_x_y) + ((-2.0_real64) * x * &")
        call put(text, "        inv_one_p_x_sq_sq * sin_x_y)")
        call put(text, "    y_sq = y * y")
        call put(text, "    norm_sq_x_y = x_sq + y_sq")
        call put(text, "    inv_norm_x_y_sq = 1.0_real64 / norm_sq_x_y")
        call put(text, "    neg_y = (-1.0_real64) * y")
        call put(text, "    exp_neg_y = exp(neg_y)")
        call put(text, "    adj_x_total_2 = ((-1.0_real64) * y * inv_norm_x_y_sq) + (3.0_real64 * x_sq * &")
        call put(text, "        exp_neg_y)")
        call put(text, "    adj_x_total_3 = (adj_g * adj_x_total) + (adj_h * adj_x_total_2)")
        call put(text, "    x_cube = x * x * x")
        call put(text, "    adj_y_total = (x * inv_norm_x_y_sq) + ((-1.0_real64) * x_cube * exp_neg_y)")
        call put(text, "    adj_h_adj_y_total_p_prod = (adj_h * adj_y_total) + (adj_g * x * inv_one_p_x_sq * &")
        call put(text, "        cos_x_y)")
        call put(text, "    adj_x = adj_x_total_3")
        call put(text, "    adj_y = adj_h_adj_y_total_p_prod")
        call put(text, "end subroutine warp_grad_vjp")
        call put(text, "")
        call put(text, "subroutine warp_grad_adjoint(x, y, adj_g, adj_h, adj_x, adj_y)")
        call put(text, "    use, intrinsic :: iso_fortran_env, only: real64")
        call put(text, "    implicit none")
        call put(text, "    real(real64), intent(in) :: x, y, adj_g, adj_h")
        call put(text, "    real(real64), intent(inout) :: adj_x, adj_y")
        call put(text, "    real(real64) :: fortgen_increment(2)")
        call put(text, "    call warp_grad_vjp(x, y, adj_g, adj_h, fortgen_increment(1), fortgen_increment(2))")
        call put(text, "    adj_x = adj_x + fortgen_increment(1)")
        call put(text, "    adj_y = adj_y + fortgen_increment(2)")
        call put(text, "end subroutine warp_grad_adjoint")
        call put(text, "")
        call put(text, "subroutine wobble(x, y, g, h)")
        call put(text, "    implicit none")
        call put(text, "    real(8), intent(in) :: x, y")
        call put(text, "    real(8), intent(out) :: g, h")
        call put(text, "    g = sin(x*y)")
        call put(text, "    h = x*x*y")
        call put(text, "end subroutine wobble")
        call put(text, "")
        call put(text, "subroutine wobble_tangent(x, y, h, x_d, y_d, g_d, h_d)")
        call put(text, "    implicit none")
        call put(text, "    real(8), intent(in) :: x, y, h, x_d, y_d")
        call put(text, "    real(8), intent(out) :: g_d, h_d")
        call put(text, "    g_d = cos(x*y)*(y*x_d + x*y_d)")
        call put(text, "    h_d = 2.0d0*h/x*x_d + h/y*y_d")
        call put(text, "end subroutine wobble_tangent")
        call put(text, "")
        call put(text, "subroutine wobble_adjoint(x, y, h, g_b, h_b, x_b, y_b)")
        call put(text, "    implicit none")
        call put(text, "    real(8), intent(in) :: x, y, h, g_b, h_b")
        call put(text, "    real(8), intent(inout) :: x_b, y_b")
        call put(text, "    x_b = x_b + g_b*y*cos(x*y) + h_b*2.0d0*h/x")
        call put(text, "    y_b = y_b + g_b*x*cos(x*y) + h_b*h/y")
        call put(text, "end subroutine wobble_adjoint")
    end function rules_text

    function driver_text() result(text)
        character(len=:), allocatable :: text

        text = ""
        call put(text, "program driver")
        call put(text, "    use model_vjp_mod, only: model_vjp")
        call put(text, "    use model_jvp_mod, only: model_jvp")
        call put(text, "    use elements_vjp_mod, only: elements_vjp")
        call put(text, "    use elements_jvp_mod, only: elements_jvp")
        call put(text, "    use branched_vjp_mod, only: branched_vjp")
        call put(text, "    use branched_jvp_mod, only: branched_jvp")
        call put(text, "    use nested_vjp_mod, only: nested_vjp")
        call put(text, "    use nested_jvp_mod, only: nested_jvp")
        call put(text, "    implicit none")
        call put(text, "    integer, parameter :: n = 5, m = 3")
        call put(text, "    real(8), parameter :: h = 1.0d-6")
        call put(text, "    real(8) :: x(n), dx(n), xb(n), w(m), y, dy, yb, z, z_d, zb, zp, zm")
        call put(text, "    integer :: i, failures")
        call put(text, "")
        call put(text, "    failures = 0")
        call put(text, "    do i = 1, n")
        call put(text, "        x(i) = -1.0d0 + 0.45d0*i")
        call put(text, "        dx(i) = cos(1.0d0*i)")
        call put(text, "    end do")
        call put(text, "    w = [0.5d0, -0.8d0, 1.2d0]")
        call put(text, "    y = 0.7d0")
        call put(text, "    dy = 0.6d0")
        call put(text, "")
        call put(text, "    zb = 1.0d0")
        call put(text, "    call model_vjp(n, x, y, z, zb, xb, yb)")
        call put(text, "    call model_jvp(n, x, dx, y, dy, z, z_d)")
        call put(text, "    call model(n, x + h*dx, y + h*dy, zp)")
        call put(text, "    call model(n, x - h*dx, y - h*dy, zm)")
        call put(text, "    call compare('model')")
        call put(text, "")
        call put(text, "    zb = 1.0d0")
        call put(text, "    call elements_vjp(n, x, y, z, zb, xb, yb)")
        call put(text, "    call elements_jvp(n, x, dx, y, dy, z, z_d)")
        call put(text, "    call elements(n, x + h*dx, y + h*dy, zp)")
        call put(text, "    call elements(n, x - h*dx, y - h*dy, zm)")
        call put(text, "    call compare('elements')")
        call put(text, "")
        call put(text, "    zb = 1.0d0")
        call put(text, "    call branched_vjp(n, x, y, z, zb, xb, yb)")
        call put(text, "    call branched_jvp(n, x, dx, y, dy, z, z_d)")
        call put(text, "    call branched(n, x + h*dx, y + h*dy, zp)")
        call put(text, "    call branched(n, x - h*dx, y - h*dy, zm)")
        call put(text, "    call compare('branched')")
        call put(text, "")
        call put(text, "    zb = 1.0d0")
        call put(text, "    call nested_vjp(n, m, x, w, y, z, zb, xb, yb)")
        call put(text, "    call nested_jvp(n, m, x, dx, w, y, dy, z, z_d)")
        call put(text, "    call nested(n, m, x + h*dx, w, y + h*dy, zp)")
        call put(text, "    call nested(n, m, x - h*dx, w, y - h*dy, zm)")
        call put(text, "    call compare('nested')")
        call put(text, "")
        call put(text, "    if (failures > 0) error stop 1")
        call put(text, "")
        call put(text, "contains")
        call put(text, "")
        call put(text, "    subroutine compare(label)")
        call put(text, "        !! <J^T zb, d> from the VJP against J d from the JVP and against the")
        call put(text, "        !! central difference along d.")
        call put(text, "        character(len=*), intent(in) :: label")
        call put(text, "        real(8) :: adjoint, fd, scale")
        call put(text, "        adjoint = sum(xb*dx) + yb*dy")
        call put(text, "        fd = (zp - zm)/(2*h)")
        call put(text, "        scale = max(1.0d0, abs(adjoint))")
        call put(text, "        if (abs(adjoint - z_d) > 1.0d-12*scale .or. &")
        call put(text, "            abs(adjoint - fd) > 1.0d-6*scale) then")
        call put(text, "            print '(a, 3es24.15)', label, z_d, adjoint, fd")
        call put(text, "            failures = failures + 1")
        call put(text, "        end if")
        call put(text, "    end subroutine compare")
        call put(text, "")
        call put(text, "end program driver")
    end function driver_text

end program test_call_rule_loop_input_oracle
