! Hand-written operation with a fixed input: y(i) = c(i) x(i)^2, where the
! coefficients c have no derivative.
module scaled_op
    use, intrinsic :: iso_c_binding, only: c_int, c_int64_t, c_size_t, c_ptr, &
        c_char, c_null_char, c_f_pointer
    implicit none
contains
    integer(c_int) function scaled_value(ints, inputs, outputs, message, capacity) &
            bind(c, name="scaled_value") result(status)
        integer(c_int64_t), intent(in) :: ints(*)
        type(c_ptr), intent(in) :: inputs(*), outputs(*)
        character(kind=c_char), intent(out) :: message(*)
        integer(c_size_t), value :: capacity
        real(8), pointer :: c(:), x(:), y(:)
        call c_f_pointer(inputs(1), c, [ints(1)])
        call c_f_pointer(inputs(2), x, [ints(1)])
        call c_f_pointer(outputs(1), y, [ints(1)])
        y = c*x**2
        status = 0
    end function scaled_value

    integer(c_int) function scaled_jvp(ints, inputs, tangents, outputs, &
            output_tangents, message, capacity) bind(c, name="scaled_jvp") result(status)
        integer(c_int64_t), intent(in) :: ints(*)
        type(c_ptr), intent(in) :: inputs(*), tangents(*), outputs(*), output_tangents(*)
        character(kind=c_char), intent(out) :: message(*)
        integer(c_size_t), value :: capacity
        real(8), pointer :: c(:), x(:), dc(:), dx(:), y(:), dy(:)
        character(len=*), parameter :: text = "scaled: c is fixed"
        integer :: k
        call c_f_pointer(inputs(1), c, [ints(1)])
        call c_f_pointer(inputs(2), x, [ints(1)])
        call c_f_pointer(tangents(1), dc, [ints(1)])
        call c_f_pointer(tangents(2), dx, [ints(1)])
        call c_f_pointer(outputs(1), y, [ints(1)])
        call c_f_pointer(output_tangents(1), dy, [ints(1)])
        y = c*x**2
        dy = 2*c*x*dx
        status = 0
        if (all(dc == 0)) return
        status = 4
        do k = 1, min(len(text), int(capacity) - 1)
            message(k) = text(k:k)
        end do
        if (capacity > 0) message(min(len(text), int(capacity) - 1) + 1) = c_null_char
    end function scaled_jvp

    integer(c_int) function scaled_vjp(ints, inputs, cotangents, input_cotangents, &
            message, capacity) bind(c, name="scaled_vjp") result(status)
        integer(c_int64_t), intent(in) :: ints(*)
        type(c_ptr), intent(in) :: inputs(*), cotangents(*), input_cotangents(*)
        character(kind=c_char), intent(out) :: message(*)
        integer(c_size_t), value :: capacity
        real(8), pointer :: c(:), x(:), yb(:), cb(:), xb(:)
        call c_f_pointer(inputs(1), c, [ints(1)])
        call c_f_pointer(inputs(2), x, [ints(1)])
        call c_f_pointer(cotangents(1), yb, [ints(1)])
        call c_f_pointer(input_cotangents(1), cb, [ints(1)])
        call c_f_pointer(input_cotangents(2), xb, [ints(1)])
        cb = 0
        xb = 2*c*x*yb
        status = 0
    end function scaled_vjp

    integer(c_int) function scaled_describe(buffer, capacity, required) &
            bind(c, name="scaled_describe") result(status)
        character(kind=c_char), intent(out) :: buffer(*)
        integer(c_size_t), value :: capacity
        integer(c_size_t), intent(out) :: required
        character(len=*), parameter :: nl = achar(10)
        character(len=*), parameter :: text = "fortad.op.v1"//nl//"op scaled"//nl// &
            "version 1"//nl//"int n"//nl//"in c real64 n"//nl//"fixed c"//nl// &
            "in x real64 n"//nl//"out y real64 n"//nl//"end"//nl
        integer :: k
        required = len(text) + 1
        status = 1
        if (capacity < required) return
        do k = 1, len(text)
            buffer(k) = text(k:k)
        end do
        buffer(len(text) + 1) = c_null_char
        status = 0
    end function scaled_describe
end module scaled_op
