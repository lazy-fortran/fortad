subroutine field(n, m, a, s, b, e)
    implicit none
    integer, intent(in) :: n, m
    real(8), intent(in) :: a(n, m), s
    real(8), intent(out) :: b(n, m), e
    integer :: i, j
    do j = 1, m
        do i = 1, n
            b(i, j) = s*a(i, j)**2
        end do
    end do
    e = s*s
end subroutine field
