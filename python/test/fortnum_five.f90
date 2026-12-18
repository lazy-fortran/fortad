subroutine fortnum_five(n, a, b, c, d, f, g, h, j, k, x, det2, det3, dawson, erfv, erfcv)
    ! The five fortnum kernels of fortad#20, per element: det2, det3,
    ! dawson_outer_value, erf and erfc.
    implicit none
    integer, intent(in) :: n
    real(8), intent(in) :: a(n), b(n), c(n), d(n), f(n), g(n), h(n), j(n), k(n), x(n)
    real(8), intent(out) :: det2(n), det3(n), dawson(n), erfv(n), erfcv(n)
    integer :: i
    do i = 1, n
        det2(i) = a(i)*d(i) - c(i)*b(i)
        det3(i) = a(i)*(f(i)*k(i) - j(i)*g(i)) - d(i)*(b(i)*k(i) - j(i)*c(i)) &
            + h(i)*(b(i)*g(i) - f(i)*c(i))
        dawson(i) = sin(f(i)) + f(i)**2
        erfv(i) = erf(x(i))
        erfcv(i) = erfc(x(i))
    end do
end subroutine fortnum_five
