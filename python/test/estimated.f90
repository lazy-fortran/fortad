! Hand-written operation with a fixed output: y(i) = x(i)^2 and an estimate
! e = 1e-3 sum(x) without derivative. The JVP leaves NaN in the tangent of e
! and the VJP ignores its cotangent, which the bindings must make harmless.
module estimated_op
    use, intrinsic :: iso_c_binding, only: c_int, c_int64_t, c_size_t, c_ptr, &
        c_char, c_null_char, c_f_pointer
    use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
    implicit none
contains
    integer(c_int) function estimated_value(ints, inputs, outputs, message, capacity) &
            bind(c, name="estimated_value") result(status)
        integer(c_int64_t), intent(in) :: ints(*)
        type(c_ptr), intent(in) :: inputs(*), outputs(*)
        character(kind=c_char), intent(out) :: message(*)
        integer(c_size_t), value :: capacity
        real(8), pointer :: x(:), y(:), e
        call c_f_pointer(inputs(1), x, [ints(1)])
        call c_f_pointer(outputs(1), y, [ints(1)])
        call c_f_pointer(outputs(2), e)
        y = x**2
        e = 1.0d-3*sum(x)
        status = 0
    end function estimated_value

    integer(c_int) function estimated_jvp(ints, inputs, tangents, outputs, &
            output_tangents, message, capacity) bind(c, name="estimated_jvp") result(status)
        integer(c_int64_t), intent(in) :: ints(*)
        type(c_ptr), intent(in) :: inputs(*), tangents(*), outputs(*), output_tangents(*)
        character(kind=c_char), intent(out) :: message(*)
        integer(c_size_t), value :: capacity
        real(8), pointer :: x(:), dx(:), y(:), dy(:), e, de
        call c_f_pointer(inputs(1), x, [ints(1)])
        call c_f_pointer(tangents(1), dx, [ints(1)])
        call c_f_pointer(outputs(1), y, [ints(1)])
        call c_f_pointer(output_tangents(1), dy, [ints(1)])
        call c_f_pointer(outputs(2), e)
        call c_f_pointer(output_tangents(2), de)
        y = x**2
        e = 1.0d-3*sum(x)
        dy = 2*x*dx
        de = ieee_value(de, ieee_quiet_nan)
        status = 0
    end function estimated_jvp

    integer(c_int) function estimated_vjp(ints, inputs, cotangents, input_cotangents, &
            message, capacity) bind(c, name="estimated_vjp") result(status)
        integer(c_int64_t), intent(in) :: ints(*)
        type(c_ptr), intent(in) :: inputs(*), cotangents(*), input_cotangents(*)
        character(kind=c_char), intent(out) :: message(*)
        integer(c_size_t), value :: capacity
        real(8), pointer :: x(:), yb(:), xb(:)
        call c_f_pointer(inputs(1), x, [ints(1)])
        call c_f_pointer(cotangents(1), yb, [ints(1)])
        call c_f_pointer(input_cotangents(1), xb, [ints(1)])
        xb = 2*x*yb
        status = 0
    end function estimated_vjp

    integer(c_int) function estimated_describe(buffer, capacity, required) &
            bind(c, name="estimated_describe") result(status)
        character(kind=c_char), intent(out) :: buffer(*)
        integer(c_size_t), value :: capacity
        integer(c_size_t), intent(out) :: required
        character(len=*), parameter :: nl = achar(10)
        character(len=*), parameter :: text = "fortad.op.v1"//nl//"op estimated"//nl// &
            "version 1"//nl//"int n"//nl//"in x real64 n"//nl//"out y real64 n"//nl// &
            "out e real64"//nl//"fixed e"//nl//"end"//nl
        integer :: k
        required = len(text) + 1
        status = 1
        if (capacity < required) return
        do k = 1, len(text)
            buffer(k) = text(k:k)
        end do
        buffer(len(text) + 1) = c_null_char
        status = 0
    end function estimated_describe
end module estimated_op
