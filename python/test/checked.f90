subroutine checked(n, x, y, info)
    implicit none
    integer, intent(in) :: n
    real(8), intent(in) :: x(n)
    real(8), intent(out) :: y(n)
    integer, intent(out) :: info
    integer :: i
    info = 0
    if (x(1) < 0.0d0) then
        info = 1
    end if
    do i = 1, n
        y(i) = sqrt(abs(x(i)))
    end do
end subroutine checked
