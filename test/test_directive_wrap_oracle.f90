program test_directive_wrap_oracle
    !! Long OpenMP and OpenACC directives wrap into directive continuations.
    !!
    !! The reverse sweep of a loop that reads ten arrays and writes five
    !! carries a map(tofrom:...) clause of more than one line without a blank.
    !! Every continuation of a directive must keep its sentinel, fortad must
    !! read its own output again (fad_op does), and gfortran -fopenmp must
    !! compile it.
    use fortad, only: fad_vjp, fad_result_t
    use fortad_op, only: fad_op
    implicit none

    character(len=1), parameter :: nl = achar(10)
    character(len=:), allocatable :: source, dir, sentinel, line
    type(fad_result_t) :: vjp, op
    integer :: first, last, stat, unit
    logical :: continued

    source = &
        "subroutine five(n, a, b, c, d, f, g, h, j, k, x, det2, det3, dawson, erfv, erfcv)"//nl// &
        "    implicit none"//nl// &
        "    integer, intent(in) :: n"//nl// &
        "    real(8), intent(in) :: a(n), b(n), c(n), d(n), f(n), g(n), h(n), j(n), k(n), x(n)"//nl// &
        "    real(8), intent(out) :: det2(n), det3(n), dawson(n), erfv(n), erfcv(n)"//nl// &
        "    integer :: i"//nl// &
        "    do i = 1, n"//nl// &
        "        det2(i) = a(i)*d(i) - c(i)*b(i)"//nl// &
        "        det3(i) = a(i)*(f(i)*k(i) - j(i)*g(i)) - d(i)*(b(i)*k(i) - j(i)*c(i)) &"//nl// &
        "            + h(i)*(b(i)*g(i) - f(i)*c(i))"//nl// &
        "        dawson(i) = sin(f(i)) + f(i)**2"//nl// &
        "        erfv(i) = erf(x(i))"//nl// &
        "        erfcv(i) = erfc(x(i))"//nl// &
        "    end do"//nl// &
        "end subroutine five"//nl
    vjp = fad_vjp(source, ["a", "b", "c", "d", "f", "g", "h", "j", "k", "x"], &
        dependent="det3", name="five_vjp")
    if (.not. vjp%ok) then
        print *, "FAIL: fad_vjp: ", vjp%message
        error stop 1
    end if
    if (index(vjp%code, "map(tofrom:") == 0) then
        print *, "FAIL: the reverse loop has no map(tofrom:) clause to wrap"
        error stop 1
    end if

    continued = .false.
    sentinel = ""
    first = 1
    do while (first <= len(vjp%code))
        last = index(vjp%code(first:), nl) + first - 2
        if (last < first - 1) last = len(vjp%code)
        line = adjustl(vjp%code(first:last))
        if (continued .and. index(line, sentinel//"&") /= 1) then
            print *, "FAIL: directive continuation without ", sentinel//"&", ": ", line
            error stop 1
        end if
        if (index(line, "!$omp") == 1) sentinel = "!$omp"
        if (index(line, "!$acc") == 1) sentinel = "!$acc"
        continued = index(line, "!$") == 1 .and. len_trim(line) > 0
        if (continued) continued = line(len_trim(line):len_trim(line)) == "&"
        first = last + 2
    end do

    op = fad_op(source)
    if (.not. op%ok) then
        print *, "FAIL: fad_op cannot read its own derivatives: ", op%message
        error stop 1
    end if
    dir = "build/oracle_directive_wrap"
    call execute_command_line("mkdir -p "//dir, exitstat=stat)
    open (newunit=unit, file=dir//"/five_op.f90", status="replace", action="write")
    write (unit, '(a)') op%code
    close (unit)
    call execute_command_line("cd "//dir//" && gfortran -fopenmp -c five_op.f90 "// &
        "> build.log 2>&1", exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: the operation does not compile with -fopenmp"
        error stop 1
    end if
    print *, "test_directive_wrap_oracle: passed"
end program test_directive_wrap_oracle
