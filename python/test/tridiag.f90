! A solver library with the derivative routines its fortad call rule names.

subroutine tridiag_solve(n, a, b, c, f, u)
    !! Thomas algorithm for a(i) u(i-1) + b(i) u(i) + c(i) u(i+1) = f(i).
    implicit none
    integer, intent(in) :: n
    real(8), intent(in) :: a(n), b(n), c(n), f(n)
    real(8), intent(out) :: u(n)
    real(8) :: cp(n), fp(n), m
    integer :: i
    cp(1) = c(1)/b(1)
    fp(1) = f(1)/b(1)
    do i = 2, n
        m = b(i) - a(i)*cp(i - 1)
        cp(i) = c(i)/m
        fp(i) = (f(i) - a(i)*fp(i - 1))/m
    end do
    u(n) = fp(n)
    do i = n - 1, 1, -1
        u(i) = fp(i) - cp(i)*u(i + 1)
    end do
end subroutine tridiag_solve

subroutine tridiag_solve_tangent(n, a, b, c, u, ad, bd, cd, fd, ud)
    !! A ud = fd - (dA) u: the derivative of the solution, one more solve.
    implicit none
    integer, intent(in) :: n
    real(8), intent(in) :: a(n), b(n), c(n), u(n), ad(n), bd(n), cd(n), fd(n)
    real(8), intent(out) :: ud(n)
    real(8) :: r(n)
    integer :: i
    do i = 1, n
        r(i) = fd(i) - bd(i)*u(i)
        if (i > 1) r(i) = r(i) - ad(i)*u(i - 1)
        if (i < n) r(i) = r(i) - cd(i)*u(i + 1)
    end do
    call tridiag_solve(n, a, b, c, r, ud)
end subroutine tridiag_solve_tangent

subroutine tridiag_solve_adjoint(n, a, b, c, u, ub, ab, bb, cb, fb)
    !! A^T lambda = ub, then fb += lambda and dA_b -= lambda u^T on the
    !! three diagonals: the adjoint is one transposed solve.
    implicit none
    integer, intent(in) :: n
    real(8), intent(in) :: a(n), b(n), c(n), u(n), ub(n)
    real(8), intent(inout) :: ab(n), bb(n), cb(n), fb(n)
    real(8) :: at(n), ct(n), lambda(n)
    integer :: i
    ! The transpose swaps the sub- and superdiagonal.
    at(1) = 0.0d0
    ct(n) = 0.0d0
    do i = 2, n
        at(i) = c(i - 1)
    end do
    do i = 1, n - 1
        ct(i) = a(i + 1)
    end do
    call tridiag_solve(n, at, b, ct, ub, lambda)
    do i = 1, n
        fb(i) = fb(i) + lambda(i)
        bb(i) = bb(i) - lambda(i)*u(i)
        if (i > 1) ab(i) = ab(i) - lambda(i)*u(i - 1)
        if (i < n) cb(i) = cb(i) - lambda(i)*u(i + 1)
    end do
end subroutine tridiag_solve_adjoint
