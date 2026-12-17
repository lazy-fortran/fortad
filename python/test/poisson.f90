subroutine poisson(n, k, f, u)
    !! -(k u')' = f on n interior points with u = 0 at both ends; k(i) is the
    !! conductivity between points i - 1 and i.
    implicit none
    integer, intent(in) :: n
    real(8), intent(in) :: k(n + 1), f(n)
    real(8), intent(out) :: u(n)
    real(8) :: lower(n), diag(n), upper(n)
    integer :: i
    do i = 1, n
        lower(i) = -k(i)
        diag(i) = k(i) + k(i + 1)
        upper(i) = -k(i + 1)
    end do
    call tridiag_solve(n, lower, diag, upper, f, u)
end subroutine poisson
