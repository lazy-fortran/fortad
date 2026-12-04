program check_rosenbrock_hvp
    use rosenbrock_hvp_mod, only: rosenbrock_hvp
    implicit none

    integer, parameter :: dp = kind(1.0d0)
    real(dp) :: x(2), v(2), f, f_d, f_b, x_b(2), hv(2), hessian(2, 2)

    x = [-1.2_dp, 1.0_dp]
    v = [0.6_dp, 0.8_dp]
    f_b = 1.0_dp
    call rosenbrock_hvp(x, v, f, f_d, f_b, x_b, hv)

    hessian(1, :) = [2 - 400*(x(2) - 3*x(1)**2), -400*x(1)]
    hessian(2, :) = [-400*x(1), 200.0_dp]

    print '(a, 2f10.4)', "H v (HVP)       = ", hv
    print '(a, 2f10.4)', "H v (analytic)  = ", matmul(hessian, v)
    if (maxval(abs(hv - matmul(hessian, v))) > 1.0e-10_dp) error stop "wrong HVP"
end program check_rosenbrock_hvp
