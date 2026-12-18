module fortad_op
    !! A differentiable operation with C entry points, for Python frameworks.
    !!
    !! `fad_op` takes a subroutine whose arguments are integer scalars with
    !! intent(in), real(8) scalars and explicit-shape arrays with intent(in)
    !! or intent(out), and optionally, as the last argument, an integer
    !! intent(out) status: 0 on success, otherwise one of the fortad codes
    !! (1 invalid input, 2 not converged, 3 singular, 4 derivative
    !! unavailable, 5 internal). Routines that set it do so only on failure,
    !! so a failure stays set through later calls. It returns standard Fortran holding the subroutine, its
    !! tangent and one adjoint per output, and these `bind(c)` entry points:
    !!
    !!     int <op>_value(const int64_t ints[], void *inputs[], void *outputs[],
    !!                    char *message, size_t capacity)
    !!     int <op>_jvp(ints, inputs, input_tangents, outputs, output_tangents,
    !!                  message, capacity)
    !!     int <op>_vjp(ints, inputs, output_cotangents, input_cotangents,
    !!                  message, capacity)
    !!     int <op>_describe(char *buffer, size_t capacity, size_t *required)
    !!
    !! Arguments are in declaration order within each class: integers, inputs,
    !! outputs. Every real pointer addresses contiguous storage in Fortran order.
    !! Entry points never modify an input, a tangent or a cotangent, overwrite
    !! their outputs, keep no state between calls and return 0 on success, or
    !! the operation's status with a message.
    !! `<op>_vjp` returns the sum over outputs of each output's adjoint.
    !!
    !! `<op>_describe` writes this description, one item per line:
    !!
    !!     fortad.op.v1
    !!     op <name>
    !!     version <version>
    !!     int <name>
    !!     in <name> real64 [<dims>]
    !!     out <name> real64 [<dims>]
    !!     status <name>
    !!     end
    !!
    !! where `<dims>` is the declared extent list, for example `n` or `n, m`,
    !! written in terms of the integer arguments.
    use fortad, only: fad_jvp, fad_vjp, fad_result_t
    use fortad_ir, only: fad_proc_t, fad_decl_t, FAD_INTENT_IN, FAD_INTENT_OUT
    use fortad_lower, only: lower_source, lower_status_t
    use fortgen_layout, only: wrap_fortran_source
    implicit none
    private

    public :: fad_op
    ! For the CUDA operations of fortad_op_cuda.
    public :: arg_t, classify
    public :: ARG_INT, ARG_IN, ARG_OUT, ARG_STATUS

    integer, parameter :: ARG_INT = 1, ARG_IN = 2, ARG_OUT = 3, ARG_STATUS = 4
    character(len=1), parameter :: nl = achar(10)

    type :: arg_t
        character(len=:), allocatable :: name, type_name, dims
        integer :: role = 0
        logical :: is_array = .false.
    end type arg_t

contains

    function fad_op(source, from, version) result(res)
        !! The operation of the subroutine `from` (default: the first one) in
        !! `source`, with entry points named after it.
        character(len=*), intent(in) :: source
        !> Which procedure of a multi-procedure source becomes the operation.
        character(len=*), intent(in), optional :: from
        !> Version reported by `<op>_describe`. Defaults to `0`.
        character(len=*), intent(in), optional :: version
        type(fad_result_t) :: res
        type(fad_proc_t) :: primal
        type(lower_status_t) :: lstat
        type(arg_t), allocatable :: args(:)
        type(fad_result_t) :: jvp
        type(fad_result_t), allocatable :: vjps(:)
        character(len=:), allocatable :: op, tag, message, code
        character(len=:), allocatable :: jvp_params(:)
        character(len=64), allocatable :: inputs(:)
        integer :: i, k, n_in, n_out

        res%ok = .false.
        call lower_source(source, primal, lstat, from)
        if (.not. lstat%ok) then
            res%message = lstat%message
            return
        end if
        if (primal%is_function) then
            res%message = "fortad op: "//primal%name//" must be a subroutine"
            return
        end if
        op = primal%name
        tag = "0"
        if (present(version)) then
            if (len_trim(version) > 0) tag = trim(version)
        end if
        call classify(primal, args, message)
        if (len(message) > 0) then
            res%message = message
            return
        end if
        n_in = count(args%role == ARG_IN)
        n_out = count(args%role == ARG_OUT)
        if (n_in == 0 .or. n_out == 0) then
            res%message = "fortad op: "//op//" needs a real(8) intent(in) and "// &
                "a real(8) intent(out) argument"
            return
        end if
        allocate (inputs(n_in))
        k = 0
        do i = 1, size(args)
            if (args(i)%role /= ARG_IN) cycle
            k = k + 1
            inputs(k) = args(i)%name
        end do

        jvp = fad_jvp(source, inputs, name=op//"_fad_jvp", &
            module_name=op//"_fad_jvp_mod", from=from)
        if (.not. jvp%ok) then
            res%message = jvp%message
            return
        end if
        call generated_params(jvp%code, op//"_fad_jvp", jvp_params, message)
        if (len(message) > 0) then
            res%message = message
            return
        end if
        if (.not. known_params(jvp_params, args, "_d", message)) then
            res%message = message
            return
        end if

        allocate (vjps(n_out))
        k = 0
        do i = 1, size(args)
            if (args(i)%role /= ARG_OUT) cycle
            k = k + 1
            vjps(k) = fad_vjp(source, inputs, dependent=args(i)%name, &
                name=op//"_fad_vjp_"//args(i)%name, &
                module_name=op//"_fad_vjp_"//args(i)%name//"_mod", from=from)
            if (.not. vjps(k)%ok) then
                res%message = vjps(k)%message
                return
            end if
        end do

        ! The source stays external, so that rule routines it defines link from
        ! the derivative modules as they would from any caller.
        code = "! Generated by fortad op. Do not edit."//nl//nl//indented(source)//nl
        code = code//jvp%code//nl
        do k = 1, n_out
            code = code//vjps(k)%code//nl
        end do
        code = code//wrap_fortran_source(op_module(source, op, tag, args, jvp_params, &
            vjps, message))
        if (len(message) > 0) then
            res%message = message
            return
        end if
        res%code = code
        res%ok = .true.
    end function fad_op

    subroutine classify(primal, args, message)
        !! The role of each dummy argument, refusing what the C entry points
        !! cannot pass.
        type(fad_proc_t), intent(in) :: primal
        type(arg_t), allocatable, intent(out) :: args(:)
        character(len=:), allocatable, intent(out) :: message
        type(fad_decl_t) :: d
        character(len=:), allocatable :: what
        integer :: i, di

        message = ""
        allocate (args(0))
        if (.not. allocated(primal%params)) return
        deallocate (args)
        allocate (args(size(primal%params)))
        do i = 1, size(primal%params)
            di = primal%decl_index(trim(primal%params(i)))
            if (di <= 0) then
                message = "fortad op: argument "//trim(primal%params(i))// &
                    " has no declaration"
                return
            end if
            d = primal%decls(di)
            what = "fortad op: argument "//d%name//" of "//primal%name//" "
            if (d%is_optional .or. d%is_value .or. d%is_allocatable) then
                message = what//"is optional, value or allocatable"
                return
            end if
            args(i)%name = d%name
            args(i)%type_name = d%type_name
            args(i)%is_array = d%is_array
            args(i)%dims = ""
            if (d%is_array) then
                if (.not. allocated(d%dims)) then
                    message = what//"needs explicit extents"
                    return
                end if
                if (index(d%dims, ":") > 0 .or. index(d%dims, "*") > 0) then
                    message = what//"needs explicit extents, not ("//d%dims//")"
                    return
                end if
                args(i)%dims = d%dims
            end if
            if (is_integer(d%type_name)) then
                ! The last dummy may be an integer intent(out) status, 0 on
                ! success, which the entry points return.
                if (.not. d%is_array .and. d%intent == FAD_INTENT_OUT .and. &
                    i == size(primal%params)) then
                    args(i)%role = ARG_STATUS
                    cycle
                end if
                if (d%is_array .or. d%intent /= FAD_INTENT_IN) then
                    message = what//"is an integer that is not an intent(in) scalar "// &
                        "or the trailing intent(out) status"
                    return
                end if
                args(i)%role = ARG_INT
            else if (is_real64(d%type_name)) then
                select case (d%intent)
                case (FAD_INTENT_IN)
                    args(i)%role = ARG_IN
                case (FAD_INTENT_OUT)
                    args(i)%role = ARG_OUT
                case default
                    message = what//"must be intent(in) or intent(out)"
                    return
                end select
            else
                message = what//"has type "//d%type_name// &
                    "; only integer and real(8) are passed"
                return
            end if
        end do
    end subroutine classify

    pure logical function is_integer(type_name)
        !! Integer spellings that need no module in the generated interface.
        character(len=*), intent(in) :: type_name
        select case (lower(type_name))
        case ("integer", "integer(4)", "integer(8)", "integer(kind=4)", "integer(kind=8)")
            is_integer = .true.
        case default
            is_integer = .false.
        end select
    end function is_integer

    pure logical function is_real64(type_name)
        character(len=*), intent(in) :: type_name
        select case (lower(type_name))
        case ("real(8)", "real(kind=8)", "real(real64)", "real(kind=real64)", &
                "real(dp)", "real(kind=dp)", "double precision", "real(c_double)")
            is_real64 = .true.
        case default
            is_real64 = .false.
        end select
    end function is_real64

    subroutine generated_params(code, name, params, message)
        !! The dummy argument list of procedure `name` in generated `code`.
        character(len=*), intent(in) :: code, name
        character(len=:), allocatable, intent(out) :: params(:)
        character(len=:), allocatable, intent(out) :: message
        type(fad_proc_t) :: proc
        type(lower_status_t) :: lstat
        integer :: i, width

        message = ""
        call lower_source(code, proc, lstat, name)
        if (.not. lstat%ok) then
            message = "fortad op: cannot read the generated "//name//": "// &
                lstat%message
            return
        end if
        width = 1
        do i = 1, size(proc%params)
            width = max(width, len_trim(proc%params(i)))
        end do
        allocate (character(len=width) :: params(size(proc%params)))
        do i = 1, size(proc%params)
            params(i) = trim(proc%params(i))
        end do
    end subroutine generated_params

    logical function known_params(params, args, suffix, message) result(ok)
        !! Every generated dummy is a primal argument or the derivative of an
        !! input or output, so the wrapper has a local of that name.
        character(len=*), intent(in) :: params(:), suffix
        type(arg_t), intent(in) :: args(:)
        character(len=:), allocatable, intent(out) :: message
        integer :: i, j

        message = ""
        ok = .true.
        do i = 1, size(params)
            do j = 1, size(args)
                if (trim(params(i)) == args(j)%name) exit
                if (args(j)%role /= ARG_INT .and. &
                    trim(params(i)) == args(j)%name//suffix) exit
            end do
            if (j > size(args)) then
                ok = .false.
                message = "fortad op: generated argument "//trim(params(i))// &
                    " has no counterpart"
                return
            end if
        end do
    end function known_params

    function op_module(source, op, tag, args, jvp_params, vjps, message) result(code)
        character(len=*), intent(in) :: source, op, tag
        type(arg_t), intent(in) :: args(:)
        character(len=*), intent(in) :: jvp_params(:)
        type(fad_result_t), intent(in) :: vjps(:)
        character(len=:), allocatable, intent(out) :: message
        character(len=:), allocatable :: code, uses, describe, vjp_name
        character(len=:), allocatable :: params(:)
        integer :: i, k

        message = ""
        uses = "    use "//op//"_fad_jvp_mod, only: "//op//"_fad_jvp"//nl
        do i = 1, size(args)
            if (args(i)%role /= ARG_OUT) cycle
            vjp_name = op//"_fad_vjp_"//args(i)%name
            uses = uses//"    use "//vjp_name//"_mod, only: "//vjp_name//nl
        end do
        describe = "fortad.op.v1"//nl//"op "//op//nl//"version "//tag//nl
        do i = 1, size(args)
            select case (args(i)%role)
            case (ARG_INT)
                describe = describe//"int "//args(i)%name//nl
            case (ARG_IN)
                describe = describe//"in "//args(i)%name//" real64 "//args(i)%dims//nl
            case (ARG_OUT)
                describe = describe//"out "//args(i)%name//" real64 "//args(i)%dims//nl
            case (ARG_STATUS)
                describe = describe//"status "//args(i)%name//nl
            end select
        end do
        describe = describe//"end"//nl

        code = "module "//op//"_op"//nl// &
            "    use, intrinsic :: iso_c_binding, only: c_int, c_int64_t, c_size_t, "// &
            "c_ptr, c_double, c_char, c_null_char, c_f_pointer"//nl// &
            uses// &
            "    implicit none"//nl// &
            "    private"//nl// &
            primal_interface(op, args)// &
            "    public :: "//op//"_value, "//op//"_jvp, "//op//"_vjp, "//op//"_describe"//nl// &
            nl//"contains"//nl//nl

        ! value
        code = code//entry_head(op//"_value", "ints, inputs, outputs", &
            "    type(c_ptr), intent(in) :: inputs(*), outputs(*)"//nl)
        code = code//int_locals(args)
        code = code//view_decls(args, ARG_IN, "")//view_decls(args, ARG_OUT, "")
        code = code//int_assign(args)
        code = code//views(args, ARG_IN, "", "inputs")//views(args, ARG_OUT, "", "outputs")
        code = code//status_reset(args)
        code = code//"        call "//op//"("//joined_names(args)//")"//nl
        code = code//status_return(op, args)
        code = code//entry_tail(op//"_value")

        ! jvp
        code = code//entry_head(op//"_jvp", &
            "ints, inputs, input_tangents, outputs, output_tangents", &
            "    type(c_ptr), intent(in) :: inputs(*), input_tangents(*), outputs(*), "// &
            "output_tangents(*)"//nl)
        code = code//int_locals(args)
        code = code//view_decls(args, ARG_IN, "")//view_decls(args, ARG_IN, "_d")
        code = code//view_decls(args, ARG_OUT, "")//view_decls(args, ARG_OUT, "_d")
        code = code//int_assign(args)
        code = code//views(args, ARG_IN, "", "inputs")// &
            views(args, ARG_IN, "_d", "input_tangents")
        code = code//views(args, ARG_OUT, "", "outputs")// &
            views(args, ARG_OUT, "_d", "output_tangents")
        code = code//status_reset(args)
        code = code//"        call "//op//"_fad_jvp("//joined(jvp_params)//")"//nl
        code = code//status_return(op, args)
        code = code//entry_tail(op//"_jvp")

        ! vjp: per output, a fresh seed copy, scratch primal outputs, summed adjoints
        code = code//entry_head(op//"_vjp", &
            "ints, inputs, output_cotangents, input_cotangents", &
            "    type(c_ptr), intent(in) :: inputs(*), output_cotangents(*), "// &
            "input_cotangents(*)"//nl)
        code = code//int_locals(args)
        code = code//view_decls(args, ARG_IN, "")//view_decls(args, ARG_OUT, "fad_seed_")
        code = code//view_decls(args, ARG_IN, "fad_total_")
        code = code//owned_decls(args, ARG_OUT, "")//owned_decls(args, ARG_OUT, "_b")
        code = code//owned_decls(args, ARG_IN, "_b")
        code = code//int_assign(args)
        code = code//views(args, ARG_IN, "", "inputs")// &
            views(args, ARG_OUT, "fad_seed_", "output_cotangents")// &
            views(args, ARG_IN, "fad_total_", "input_cotangents")
        code = code//allocations(args, ARG_OUT, "")//allocations(args, ARG_OUT, "_b")// &
            allocations(args, ARG_IN, "_b")
        do i = 1, size(args)
            if (args(i)%role /= ARG_IN) cycle
            code = code//"        fad_total_"//args(i)%name//" = 0.0_c_double"//nl
        end do
        k = 0
        do i = 1, size(args)
            if (args(i)%role /= ARG_OUT) cycle
            k = k + 1
            vjp_name = op//"_fad_vjp_"//args(i)%name
            call generated_params(vjps(k)%code, vjp_name, params, message)
            if (len(message) > 0) return
            if (.not. known_params(params, args, "_b", message)) return
            ! The sweep zeroes its seed, and inputs stay unchanged.
            code = code//"        "//args(i)%name//"_b = fad_seed_"//args(i)%name//nl
            code = code//status_reset(args)
            code = code//"        call "//vjp_name//"("//joined(params)//")"//nl
            code = code//status_return(op, args)
            code = code//accumulate(args)
        end do
        code = code//entry_tail(op//"_vjp")

        code = code//put_message_text()//describe_function(op, describe)
        code = code//nl//"end module "//op//"_op"//nl
    end function op_module

    function primal_interface(op, args) result(code)
        !! The explicit interface of the external primal.
        character(len=*), intent(in) :: op
        type(arg_t), intent(in) :: args(:)
        character(len=:), allocatable :: code
        character(len=:), allocatable :: intent
        integer :: i

        code = "    interface"//nl//"        subroutine "//op//"("//joined_names(args)//")"//nl// &
            "            import :: c_double"//nl// &
            "            implicit none"//nl
        do i = 1, size(args)
            if (args(i)%role == ARG_INT) then
                code = code//"            "//args(i)%type_name//", intent(in) :: "// &
                    args(i)%name//nl
            else if (args(i)%role == ARG_STATUS) then
                code = code//"            "//args(i)%type_name//", intent(out) :: "// &
                    args(i)%name//nl
            end if
        end do
        do i = 1, size(args)
            if (args(i)%role == ARG_INT .or. args(i)%role == ARG_STATUS) cycle
            intent = "in"
            if (args(i)%role == ARG_OUT) intent = "out"
            ! real(c_double) is the kind every accepted real spelling names.
            code = code//"            real(c_double), intent("//intent//") :: "// &
                args(i)%name
            if (args(i)%is_array) code = code//"("//args(i)%dims//")"
            code = code//nl
        end do
        code = code//"        end subroutine "//op//nl//"    end interface"//nl
    end function primal_interface

    function status_reset(args) result(code)
        type(arg_t), intent(in) :: args(:)
        character(len=:), allocatable :: code
        integer :: i

        code = ""
        do i = 1, size(args)
            if (args(i)%role == ARG_STATUS) code = "        "//args(i)%name//" = 0"//nl
        end do
    end function status_reset

    function status_return(op, args) result(code)
        !! Return the operation's status, Go style, right after the call.
        character(len=*), intent(in) :: op
        type(arg_t), intent(in) :: args(:)
        character(len=:), allocatable :: code
        integer :: i

        code = ""
        do i = 1, size(args)
            if (args(i)%role /= ARG_STATUS) cycle
            code = "        if ("//args(i)%name//" /= 0) then"//nl// &
                "            status = int("//args(i)%name//", c_int)"//nl// &
                "            call put_message(message, capacity, """//op// &
                """, status)"//nl// &
                "            return"//nl// &
                "        end if"//nl
        end do
    end function status_return

    function entry_head(name, dummies, pointer_decls) result(code)
        character(len=*), intent(in) :: name, dummies, pointer_decls
        character(len=:), allocatable :: code

        code = "    function "//name//"("//dummies//", message, capacity) &"//nl// &
            "        bind(c, name="""//name//""") result(status)"//nl// &
            "    integer(c_int64_t), intent(in) :: ints(*)"//nl// &
            pointer_decls// &
            "    character(kind=c_char), intent(out) :: message(*)"//nl// &
            "    integer(c_size_t), value :: capacity"//nl// &
            "    integer(c_int) :: status"//nl
    end function entry_head

    function entry_tail(name) result(code)
        character(len=*), intent(in) :: name
        character(len=:), allocatable :: code

        code = "        if (capacity > 0) message(1) = c_null_char"//nl// &
            "        status = 0"//nl// &
            "    end function "//name//nl//nl
    end function entry_tail

    function int_locals(args) result(code)
        type(arg_t), intent(in) :: args(:)
        character(len=:), allocatable :: code
        integer :: i

        code = ""
        do i = 1, size(args)
            if (args(i)%role == ARG_INT .or. args(i)%role == ARG_STATUS) &
                code = code//"    "//args(i)%type_name//" :: "//args(i)%name//nl
        end do
    end function int_locals

    function int_assign(args) result(code)
        type(arg_t), intent(in) :: args(:)
        character(len=:), allocatable :: code
        integer :: i, k

        code = ""
        k = 0
        do i = 1, size(args)
            if (args(i)%role /= ARG_INT) cycle
            k = k + 1
            code = code//"        "//args(i)%name//" = int(ints("//itoa(k)//"), kind("// &
                args(i)%name//"))"//nl
        end do
    end function int_assign

    function view_decls(args, role, affix) result(code)
        !! Pointer views of C storage. A prefix ends in `_`, a suffix starts with it.
        type(arg_t), intent(in) :: args(:)
        integer, intent(in) :: role
        character(len=*), intent(in) :: affix
        character(len=:), allocatable :: code
        integer :: i

        code = ""
        do i = 1, size(args)
            if (args(i)%role /= role) cycle
            code = code//"    real(c_double), pointer :: "//named(args(i)%name, affix)// &
                rank_spec(args(i))//nl
        end do
    end function view_decls

    function owned_decls(args, role, affix) result(code)
        type(arg_t), intent(in) :: args(:)
        integer, intent(in) :: role
        character(len=*), intent(in) :: affix
        character(len=:), allocatable :: code
        integer :: i

        code = ""
        do i = 1, size(args)
            if (args(i)%role /= role) cycle
            if (args(i)%is_array) then
                code = code//"    real(c_double), allocatable :: "// &
                    named(args(i)%name, affix)//rank_spec(args(i))//nl
            else
                code = code//"    real(c_double) :: "//named(args(i)%name, affix)//nl
            end if
        end do
    end function owned_decls

    function views(args, role, affix, source) result(code)
        type(arg_t), intent(in) :: args(:)
        integer, intent(in) :: role
        character(len=*), intent(in) :: affix, source
        character(len=:), allocatable :: code
        integer :: i, k

        code = ""
        k = 0
        do i = 1, size(args)
            if (args(i)%role /= role) cycle
            k = k + 1
            code = code//"        call c_f_pointer("//source//"("//itoa(k)//"), "// &
                named(args(i)%name, affix)
            if (args(i)%is_array) code = code//", ["//args(i)%dims//"]"
            code = code//")"//nl
        end do
    end function views

    function allocations(args, role, affix) result(code)
        type(arg_t), intent(in) :: args(:)
        integer, intent(in) :: role
        character(len=*), intent(in) :: affix
        character(len=:), allocatable :: code
        integer :: i

        code = ""
        do i = 1, size(args)
            if (args(i)%role /= role .or. .not. args(i)%is_array) cycle
            code = code//"        allocate ("//named(args(i)%name, affix)//"("// &
                args(i)%dims//"))"//nl
        end do
    end function allocations

    function accumulate(args) result(code)
        type(arg_t), intent(in) :: args(:)
        character(len=:), allocatable :: code
        integer :: i

        code = ""
        do i = 1, size(args)
            if (args(i)%role /= ARG_IN) cycle
            code = code//"        fad_total_"//args(i)%name//" = fad_total_"// &
                args(i)%name//" + "//args(i)%name//"_b"//nl
        end do
    end function accumulate

    function put_message_text() result(code)
        character(len=:), allocatable :: code

        code = "    subroutine put_message(message, capacity, op, code)"//nl// &
            "    character(kind=c_char), intent(out) :: message(*)"//nl// &
            "    integer(c_size_t), value :: capacity"//nl// &
            "    character(len=*), intent(in) :: op"//nl// &
            "    integer(c_int), intent(in) :: code"//nl// &
            "    character(len=128) :: text"//nl// &
            "    integer :: k, n"//nl// &
            "        write (text, '(a, a, i0)') op, "": status "", code"//nl// &
            "        n = min(len_trim(text), int(capacity) - 1)"//nl// &
            "        do k = 1, n"//nl// &
            "            message(k) = text(k:k)"//nl// &
            "        end do"//nl// &
            "        if (capacity > 0) message(n + 1) = c_null_char"//nl// &
            "    end subroutine put_message"//nl//nl
    end function put_message_text

    function describe_function(op, text) result(code)
        character(len=*), intent(in) :: op, text
        character(len=:), allocatable :: code
        integer :: first, last

        code = "    function "//op//"_describe(buffer, capacity, required) &"//nl// &
            "        bind(c, name="""//op//"_describe"") result(status)"//nl// &
            "    character(kind=c_char), intent(out) :: buffer(*)"//nl// &
            "    integer(c_size_t), value :: capacity"//nl// &
            "    integer(c_size_t), intent(out) :: required"//nl// &
            "    integer(c_int) :: status"//nl// &
            "    character(len=:), allocatable :: text"//nl// &
            "    integer :: k"//nl// &
            "        text = """""//nl
        first = 1
        do while (first <= len(text))
            last = index(text(first:), nl) + first - 1
            code = code//"        text = text//"""//text(first:last - 1)//"""//achar(10)"//nl
            first = last + 1
        end do
        code = code// &
            "        required = len(text) + 1"//nl// &
            "        status = 1"//nl// &
            "        if (capacity < required) return"//nl// &
            "        do k = 1, len(text)"//nl// &
            "            buffer(k) = text(k:k)"//nl// &
            "        end do"//nl// &
            "        buffer(len(text) + 1) = c_null_char"//nl// &
            "        status = 0"//nl// &
            "    end function "//op//"_describe"//nl
    end function describe_function

    pure function named(name, affix) result(text)
        character(len=*), intent(in) :: name, affix
        character(len=:), allocatable :: text

        if (len(affix) == 0) then
            text = name
        else if (affix(len(affix):len(affix)) == "_") then
            text = affix//name
        else
            text = name//affix
        end if
    end function named

    pure function rank_spec(arg) result(text)
        type(arg_t), intent(in) :: arg
        character(len=:), allocatable :: text
        integer :: k, rank, depth

        text = ""
        if (.not. arg%is_array) return
        rank = 1
        depth = 0
        do k = 1, len(arg%dims)
            select case (arg%dims(k:k))
            case ("(")
                depth = depth + 1
            case (")")
                depth = depth - 1
            case (",")
                if (depth == 0) rank = rank + 1
            end select
        end do
        text = "(:"
        do k = 2, rank
            text = text//", :"
        end do
        text = text//")"
    end function rank_spec

    function joined_names(args) result(text)
        type(arg_t), intent(in) :: args(:)
        character(len=:), allocatable :: text
        integer :: i

        text = ""
        do i = 1, size(args)
            if (i > 1) text = text//", "
            text = text//args(i)%name
        end do
    end function joined_names

    function joined(names) result(text)
        character(len=*), intent(in) :: names(:)
        character(len=:), allocatable :: text
        integer :: i

        text = ""
        do i = 1, size(names)
            if (i > 1) text = text//", "
            text = text//trim(names(i))
        end do
    end function joined

    function indented(source) result(text)
        !! `source`, ending in a newline.
        character(len=*), intent(in) :: source
        character(len=:), allocatable :: text

        text = source
        if (len(text) > 0) then
            if (text(len(text):len(text)) /= nl) text = text//nl
        end if
    end function indented

    pure function lower(text) result(out)
        character(len=*), intent(in) :: text
        character(len=len(text)) :: out
        integer :: k, c

        out = text
        do k = 1, len(text)
            c = iachar(text(k:k))
            if (c >= iachar("A") .and. c <= iachar("Z")) out(k:k) = achar(c + 32)
        end do
    end function lower

    pure function itoa(value) result(text)
        integer, intent(in) :: value
        character(len=:), allocatable :: text
        character(len=16) :: buffer

        write (buffer, "(i0)") value
        text = trim(buffer)
    end function itoa

end module fortad_op
