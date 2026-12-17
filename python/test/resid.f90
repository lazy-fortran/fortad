subroutine resid(n, u, p, r)
    implicit none
    integer, intent(in) :: n
    real(8), intent(in) :: u(n), p
    real(8), intent(out) :: r(n)
    integer :: i
    do i = 1, n
        r(i) = p*u(i)**2 - sin(u(i))
    end do
end subroutine resid
