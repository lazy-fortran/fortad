subroutine pair(n, a, b, s, t, x, y)
    implicit none
    integer, intent(in) :: n
    real(8), intent(in) :: a(n), b(n), s, t
    real(8), intent(out) :: x(n), y(n)
    real(8) :: w
    integer :: i
    do i = 1, n
        w = exp(-s*a(i))
        x(i) = w*b(i) + t
        y(i) = sqrt(a(i)**2 + b(i)**2)/t
    end do
end subroutine pair
