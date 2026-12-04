program check_rosenbrock
    use rosenbrock_jvp_mod, only: rosenbrock_jvp
    use rosenbrock_vjp_mod, only: rosenbrock_vjp
    implicit none

    integer, parameter :: dp = kind(1.0d0)
    real(dp), parameter :: grad_exact(2) = [-215.6_dp, -88.0_dp]
    real(dp) :: x(2), v(2), f, f_d, f_b, x_b(2), fp, fm, h, fd, err, best
    integer :: j, unit

    x = [-1.2_dp, 1.0_dp]
    v = [0.6_dp, 0.8_dp]

    call rosenbrock_jvp(x, v, f, f_d)
    f_b = 1.0_dp
    call rosenbrock_vjp(x, f, f_b, x_b)

    print '(a, f8.2)', "f               = ", f
    print '(a, 2f10.4)', "gradient (VJP)  = ", x_b
    print '(a, f10.4)', "J v      (JVP)  = ", f_d
    print '(a, f10.4)', "gradient . v    = ", dot_product(x_b, v)

    ! Central differences of the primal value along v. The primal comes from
    ! the JVP routine, so the check needs no other module.
    open (newunit=unit, file="fd_error.dat", status="replace")
    print '(/, a)', "       h    |FD - JVP|"
    best = huge(1.0_dp)
    do j = 2, 24
        h = 10.0_dp**(-0.5_dp*j)
        call rosenbrock_jvp(x + h*v, v, fp, fd)
        call rosenbrock_jvp(x - h*v, v, fm, fd)
        fd = (fp - fm)/(2*h)
        err = abs(fd - f_d)
        best = min(best, err)
        write (unit, '(2es12.4)') h, err
        if (mod(j, 2) == 0) print '(es9.1, es12.2)', h, err
    end do
    close (unit)

    if (maxval(abs(x_b - grad_exact)) > 1.0e-12_dp) error stop "wrong gradient"
    if (abs(f_d - dot_product(x_b, v)) > 1.0e-12_dp) error stop "JVP and VJP disagree"
    if (best > 1.0e-6_dp) error stop "JVP disagrees with finite differences"
end program check_rosenbrock
