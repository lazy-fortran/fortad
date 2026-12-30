program test_type_bound_array_component_oracle
    !! Independent oracle for an array-valued component reached through an
    !! inlined type-bound receiver, as models(2)%coeffs with coeffs(3).
    !! Hand values, central differences, and the adjoint identity check the
    !! generated derivative products.
    use fortad, only: fad_jvp, fad_vjp, fad_result_t
    implicit none

    character(len=1), parameter :: nl = achar(10)
    character(len=*), parameter :: source = &
        "module type_bound_array_component_case"//nl// &
        "    implicit none"//nl// &
        "    type :: poly_t"//nl// &
        "        real(8) :: coeffs(3)"//nl// &
        "    contains"//nl// &
        "        procedure :: value"//nl// &
        "    end type poly_t"//nl// &
        "contains"//nl// &
        "    pure real(8) function value(self, x) result(y)"//nl// &
        "        class(poly_t), intent(in) :: self"//nl// &
        "        real(8), intent(in) :: x"//nl// &
        "        y = sum(exp(self%coeffs*x)) + dot_product(self%coeffs, self%coeffs)*x"//nl// &
        "    end function value"//nl// &
        "    pure real(8) function top(models, x) result(y)"//nl// &
        "        type(poly_t), intent(in) :: models(2)"//nl// &
        "        real(8), intent(in) :: x"//nl// &
        "        y = models(2)%value(x)"//nl// &
        "    end function top"//nl// &
        "end module type_bound_array_component_case"//nl

    character(len=32) :: independent_paths(2)
    type(fad_result_t) :: jvp, vjp
    character(len=:), allocatable :: dir, driver
    integer :: unit, stat

    independent_paths = [character(len=32) :: "models(2)%coeffs", "x"]
    jvp = fad_jvp(source, independent_paths, from="top", name="top_jvp")
    if (.not. jvp%ok) then
        print *, "FAIL array component JVP generation: ", jvp%message
        error stop 1
    end if
    vjp = fad_vjp(source, independent_paths, dependent="y", from="top", &
        name="top_vjp")
    if (.not. vjp%ok) then
        print *, "FAIL array component VJP generation: ", vjp%message
        error stop 1
    end if

    dir = "build/oracle/type_bound_array_component"
    call execute_command_line("mkdir -p "//dir, exitstat=stat)
    if (stat /= 0) error stop "could not create array component oracle directory"

    open (newunit=unit, file=dir//"/primal.f90", status="replace", action="write")
    write (unit, '(a)') source
    close (unit)
    open (newunit=unit, file=dir//"/derivatives.f90", status="replace", &
        action="write")
    write (unit, '(a)') "module type_bound_array_component_derivatives"
    write (unit, '(a)') "    use type_bound_array_component_case, only: poly_t"
    write (unit, '(a)') "contains"
    write (unit, '(a)') jvp%code
    write (unit, '(a)') vjp%code
    write (unit, '(a)') "end module type_bound_array_component_derivatives"
    close (unit)

    ! y = sum(exp(c*x)) + x*c.c, so
    ! dy = sum(exp(c*x)*(x*c_d + c*x_d)) + 2*x*c.c_d + c.c*x_d,
    ! c_b = (x*exp(c*x) + 2*x*c)*y_b and x_b = (sum(c*exp(c*x)) + c.c)*y_b.
    ! Values are O(10),
    ! so 1e-12 bounds the rounding of these few-term sums.
    driver = &
        "program driver"//nl// &
        "    use type_bound_array_component_case, only: poly_t, top"//nl// &
        "    use type_bound_array_component_derivatives, only: top_jvp, top_vjp"//nl// &
        "    implicit none"//nl// &
        "    type(poly_t) :: models(2), models_d(2), models_b(2), plus(2), minus(2)"//nl// &
        "    real(8) :: x, x_d, y, y_d, y_b, x_b, h, fd, dot_forward, dot_reverse"//nl// &
        "    real(8) :: c(3), cd(3)"//nl// &
        "    c = [1.0d0, -2.0d0, 0.5d0]"//nl// &
        "    cd = [0.3d0, 0.1d0, -0.7d0]"//nl// &
        "    models(1)%coeffs = 0.0d0"//nl// &
        "    models(2)%coeffs = c"//nl// &
        "    models_d(1)%coeffs = 0.0d0"//nl// &
        "    models_d(2)%coeffs = cd"//nl// &
        "    x = 2.0d0"//nl// &
        "    x_d = 0.4d0"//nl// &
        "    y_b = 1.3d0"//nl// &
        "    call top_jvp(models, models_d, x, x_d, y, y_d)"//nl// &
        "    if (abs(y - sum(exp(c*x)) - x*sum(c*c)) > 1.0d-12) error stop 2"//nl// &
        "    if (abs(y_d - sum(exp(c*x)*(x*cd + c*x_d)) - 2.0d0*x*sum(c*cd) &"//nl// &
        "        - sum(c*c)*x_d) > 1.0d-12) error stop 3"//nl// &
        "    h = 1.0d-6"//nl// &
        "    plus = models"//nl// &
        "    plus(2)%coeffs = c + h*cd"//nl// &
        "    minus = models"//nl// &
        "    minus(2)%coeffs = c - h*cd"//nl// &
        "    fd = (top(plus, x + h*x_d) - top(minus, x - h*x_d))/(2.0d0*h)"//nl// &
        "    if (abs(y_d - fd) > 1.0d-7) error stop 4"//nl// &
        "    models_b(1)%coeffs = 0.0d0"//nl// &
        "    models_b(2)%coeffs = 0.0d0"//nl// &
        "    call top_vjp(models, x, y, y_b, models_b, x_b)"//nl// &
        "    if (maxval(abs(models_b(2)%coeffs - (x*exp(c*x) + 2.0d0*x*c)*y_b)) &"//nl// &
        "        > 1.0d-12) error stop 5"//nl// &
        "    if (abs(x_b - (sum(c*exp(c*x)) + sum(c*c))*y_b) > 1.0d-12) error stop 6"//nl// &
        "    dot_forward = y_b*y_d"//nl// &
        "    dot_reverse = sum(models_b(2)%coeffs*cd) + x_b*x_d"//nl// &
        "    if (abs(dot_forward - dot_reverse) > 1.0d-12) error stop 7"//nl// &
        "    print *, 'type-bound array component oracle pass'"//nl// &
        "end program driver"//nl
    open (newunit=unit, file=dir//"/driver.f90", status="replace", action="write")
    write (unit, '(a)') driver
    close (unit)

    call execute_command_line("gfortran -J"//dir//" -std=f2018 -O2 -o "//dir//"/run "// &
        dir//"/primal.f90 "//dir//"/derivatives.f90 "//dir//"/driver.f90 > "// &
        dir//"/build.log 2>&1", exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL array component: generated code did not compile"
        call show_file(dir//"/build.log")
        call show_file(dir//"/derivatives.f90")
        error stop 1
    end if
    call execute_command_line("./"//dir//"/run > "//dir//"/out.txt 2>&1", &
        exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL array component: independent oracle failed"
        call show_file(dir//"/out.txt")
        error stop 1
    end if
    print *, "test_type_bound_array_component_oracle: all cases passed"

contains

    subroutine show_file(path)
        character(len=*), intent(in) :: path
        character(len=512) :: line
        integer :: ios, file_unit

        open (newunit=file_unit, file=path, status="old", action="read", &
            iostat=ios)
        if (ios /= 0) return
        do
            read (file_unit, '(a)', iostat=ios) line
            if (ios /= 0) exit
            print *, "    ", trim(line)
        end do
        close (file_unit)
    end subroutine show_file

end program test_type_bound_array_component_oracle
