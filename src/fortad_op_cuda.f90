module fortad_op_cuda
    !! A pointwise operation as CUDA source, for arrays that stay on the GPU.
    !!
    !! `fad_op_cuda` takes a subroutine of the form
    !!
    !!     subroutine op(n, u, p, r)
    !!         integer, intent(in) :: n
    !!         real(8), intent(in) :: u(n), p
    !!         real(8), intent(out) :: r(n)
    !!         do i = 1, n
    !!             r(i) = ...      ! assignments to out(i) and local scalars
    !!         end do
    !!
    !! where every array argument has the loop's extent and is read or written
    !! only at the loop index, and real scalar inputs are the same for every
    !! element. The loop body becomes one element procedure. fortad
    !! differentiates it, `fortad_kernel_lower` turns value, tangent and
    !! adjoints into fortgen's kernel IR, and fortgen writes them as CUDA
    !! device functions. Around them this module writes one CUDA kernel each
    !! for value, JVP and VJP, and the C entry points
    !!
    !!     int <op>_value(const int64_t ints[], void *inputs[], void *outputs[],
    !!                    void *stream, char *message, size_t capacity)
    !!     int <op>_jvp(ints, inputs, input_tangents, outputs, output_tangents,
    !!                  stream, message, capacity)
    !!     int <op>_vjp(ints, inputs, output_cotangents, input_cotangents,
    !!                  stream, message, capacity)
    !!     int <op>_describe(char *buffer, size_t capacity, size_t *required)
    !!
    !! They follow the contract of `fortad_op` with two differences: every
    !! real pointer is device memory, and the work is queued on the CUDA
    !! stream `stream` (NULL for the default stream) without waiting for it.
    !! The status reports invalid extents (1) and failed launches or
    !! allocations (5). The description starts with `fortad.op.v2` and has the
    !! line `device cuda`. Compiled with FORTAD_XLA_FFI defined and the
    !! include directory of `jax.ffi.include_dir()`, the source also defines
    !! the XLA FFI handlers `<op>_value_ffi`, `<op>_jvp_ffi` and `<op>_vjp_ffi`.
    !! They take the operands of the entry point in the same order, the
    !! integer arguments as the attribute `ints` and the attribute
    !! `nan_on_error`, and call the entry point on XLA's stream.
    !! The VJP sums the adjoint of a scalar input over
    !! elements per block and then over blocks in a fixed order, so repeated
    !! calls give bitwise equal results.
    use fortad, only: fad_jvp, fad_vjp, fad_result_t
    use fortad_ir, only: fad_proc_t, FAD_DO, FAD_END_DO, FAD_ASSIGN, &
        FAD_CONST, FAD_VAR, FAD_INDEX, FAD_INTENT_IN, FAD_INTENT_OUT
    use fortad_lower, only: lower_source, lower_status_t
    use fortad_emit, only: emit_expr
    use fortad_op, only: arg_t, classify, ARG_INT, ARG_IN, ARG_OUT, ARG_STATUS
    use fortad_kernel_lower, only: lower_straight_line
    use fortgen_kernel_ir, only: kernel_ir_t
    use fortgen_kernel_emit, only: kernel_emit_spec_t, emit_cuda_device_ir, TARGET_CUDA
    use fortgen_string, only: str, chars, str_t
    implicit none
    private

    public :: fad_op_cuda

    character(len=1), parameter :: nl = achar(10)

    !> One generated element procedure: its device function and the names of
    !> its scalar inputs and outputs, in argument order.
    type :: element_t
        character(len=:), allocatable :: name, device
        type(str_t), allocatable :: ins(:), outs(:)
    end type element_t

contains

    function fad_op_cuda(source, from, version) result(res)
        !! CUDA source of the pointwise operation `from` (default: the first
        !! subroutine) in `source`.
        character(len=*), intent(in) :: source
        character(len=*), intent(in), optional :: from
        !> Version reported by `<op>_describe`. Defaults to `0`.
        character(len=*), intent(in), optional :: version
        type(fad_result_t) :: res
        type(fad_proc_t) :: primal
        type(lower_status_t) :: lstat
        type(arg_t), allocatable :: args(:)
        type(element_t) :: value, jvp
        type(element_t), allocatable :: vjps(:)
        type(fad_result_t) :: derived
        character(len=:), allocatable :: op, tag, message, element, extent
        character(len=64), allocatable :: inputs(:), outputs(:)
        integer :: i, k

        res%ok = .false.
        call lower_source(source, primal, lstat, from)
        if (.not. lstat%ok) then
            res%message = lstat%message
            return
        end if
        op = primal%name
        if (primal%is_function) then
            res%message = "fortad op --target cuda: "//op//" must be a subroutine"
            return
        end if
        tag = "0"
        if (present(version)) then
            if (len_trim(version) > 0) tag = trim(version)
        end if
        call classify(primal, args, message)
        if (len(message) > 0) then
            res%message = message
            return
        end if
        if (any(args%role == ARG_STATUS)) then
            res%message = "fortad op --target cuda: "//op//" has a status argument; "// &
                "a pointwise operation has no failure to report"
            return
        end if
        do i = 1, size(args)
            if (.not. c_name_ok(lower(args(i)%name))) then
                res%message = "fortad op --target cuda: argument "//args(i)%name// &
                    " of "//op//" is a C++ keyword or starts with fad_"
                return
            end if
        end do
        inputs = pack(names(args), args%role == ARG_IN)
        outputs = pack(names(args), args%role == ARG_OUT)
        if (size(inputs) == 0 .or. size(outputs) == 0) then
            res%message = "fortad op --target cuda: "//op//" needs a real(8) "// &
                "intent(in) and a real(8) intent(out) argument"
            return
        end if
        call element_source(primal, args, element, extent, message)
        if (len(message) > 0) then
            res%message = "fortad op --target cuda: "//op//": "//message
            return
        end if

        call device_element(element, op//"_element", value, message)
        if (len(message) > 0) then
            res%message = message
            return
        end if
        derived = fad_jvp(element, inputs, name=op//"_element_jvp", with_primal=.false.)
        if (.not. derived%ok) then
            res%message = derived%message
            return
        end if
        call device_element(derived%code, op//"_element_jvp", jvp, message)
        if (len(message) > 0) then
            res%message = message
            return
        end if
        allocate (vjps(size(outputs)))
        do k = 1, size(outputs)
            derived = fad_vjp(element, inputs, dependent=trim(outputs(k)), &
                name=op//"_element_vjp_"//trim(outputs(k)), with_primal=.false.)
            if (.not. derived%ok) then
                res%message = derived%message
                return
            end if
            call device_element(derived%code, op//"_element_vjp_"//trim(outputs(k)), &
                vjps(k), message)
            if (len(message) > 0) then
                res%message = message
                return
            end if
        end do

        res%code = "// Generated by fortad op --target cuda. Do not edit."//nl// &
            "// Element procedure differentiated by fortad:"//nl// &
            commented(element)//nl//preamble()//nl//value%device//nl//jvp%device//nl
        do k = 1, size(vjps)
            res%code = res%code//vjps(k)%device//nl
        end do
        res%code = res%code//"namespace {"//nl//nl// &
            value_kernel(op, args, value)//nl// &
            jvp_kernel(op, args, value, jvp)//nl// &
            vjp_kernel(op, args, vjps)//nl// &
            "}  // namespace"//nl//nl// &
            entries(op, args, extent)//nl//describe_function(op, tag, args)//nl// &
            ffi_handlers(op, args)
        res%ok = .true.
    end function fad_op_cuda

    subroutine element_source(primal, args, text, extent, message)
        !! The loop body of `primal` as a scalar subroutine `<op>_element` with
        !! the real inputs and outputs as scalar dummies.
        type(fad_proc_t), intent(in) :: primal
        type(arg_t), intent(in) :: args(:)
        character(len=:), allocatable, intent(out) :: text, extent, message
        type(fad_proc_t) :: q
        character(len=:), allocatable :: loop, target, body, decls
        integer :: i, e, last

        message = ""
        text = ""
        extent = ""
        last = primal%n_stmts
        if (last < 2) then
            message = "the body must be one loop do i = 1, n"
            return
        end if
        if (primal%stmts(1)%kind /= FAD_DO .or. primal%stmts(last)%kind /= FAD_END_DO) then
            message = "the body must be one loop do i = 1, n and nothing else"
            return
        end if
        do i = 2, last - 1
            if (primal%stmts(i)%kind /= FAD_ASSIGN) then
                message = "line "//itoa(primal%stmts(i)%line)//": the loop body may "// &
                    "only assign; loops, branches and calls are not pointwise"
                return
            end if
        end do
        loop = lower(primal%stmts(1)%target)
        associate (d => primal%stmts(1))
            if (d%step /= 0) then
                message = "the loop has a step"
                return
            end if
            if (primal%exprs(d%lo)%kind /= FAD_CONST .or. primal%exprs(d%lo)%text /= "1") then
                message = "the loop must start at 1"
                return
            end if
            if (primal%exprs(d%hi)%kind /= FAD_VAR) then
                message = "the loop must end at an integer argument"
                return
            end if
            extent = lower(primal%exprs(d%hi)%text)
        end associate
        if (.not. any(args%role == ARG_INT .and. names(args) == extent)) then
            message = "the loop must end at an integer argument, not "//extent
            return
        end if
        do i = 1, size(args)
            if (args(i)%role /= ARG_IN .and. args(i)%role /= ARG_OUT) cycle
            if (args(i)%is_array) then
                if (lower(squeeze(args(i)%dims)) /= extent) then
                    message = args(i)%name//"("//args(i)%dims//") must have the "// &
                        "loop's extent "//extent
                    return
                end if
            else if (args(i)%role == ARG_OUT) then
                message = "scalar output "//args(i)%name//" is not pointwise"
                return
            end if
        end do

        ! An element u(i) of an array argument becomes the scalar u.
        q = primal
        do e = 1, q%n_exprs
            if (q%exprs(e)%kind /= FAD_INDEX) cycle
            if (.not. is_array_arg(args, lower(q%exprs(e)%text))) cycle
            if (size(q%exprs(e)%args) /= 1) cycle
            if (q%exprs(q%exprs(e)%args(1))%kind /= FAD_VAR) cycle
            if (lower(q%exprs(q%exprs(e)%args(1))%text) /= loop) cycle
            q%exprs(e)%kind = FAD_VAR
            deallocate (q%exprs(e)%args)
        end do
        body = ""
        do i = 2, last - 1
            target = lower(squeeze(q%stmts(i)%target))
            if (index(target, "(") > 0) then
                if (target /= base(target)//"("//loop//")" .or. &
                    .not. is_output_array(args, base(target))) then
                    message = "line "//itoa(q%stmts(i)%line)//": "//q%stmts(i)%target// &
                        " is not an output array at the loop index"
                    return
                end if
                target = base(target)
            end if
            call check_reads(primal, primal%stmts(i)%value, loop, args, message)
            if (len(message) > 0) then
                message = "line "//itoa(q%stmts(i)%line)//": "//message
                return
            end if
            body = body//"    "//target//" = "//emit_expr(q, q%stmts(i)%value)//nl
        end do

        decls = ""
        do i = 1, size(args)
            if (args(i)%role == ARG_IN) decls = decls//"    real(8), intent(in) :: "// &
                args(i)%name//nl
        end do
        do i = 1, size(args)
            if (args(i)%role == ARG_OUT) decls = decls//"    real(8), intent(out) :: "// &
                args(i)%name//nl
        end do
        do i = 1, primal%n_decls
            associate (d => primal%decls(i))
                if (d%intent /= 0 .or. d%is_array .or. lower(d%name) == loop) cycle
                if (any(names(args) == lower(d%name))) cycle
                if (index(lower(d%type_name), "real") == 0 .and. &
                    index(lower(d%type_name), "double") == 0) cycle
                decls = decls//"    real(8) :: "//d%name//nl
            end associate
        end do
        text = "subroutine "//primal%name//"_element("// &
            joined(pack(names(args), args%role == ARG_IN .or. args%role == ARG_OUT))// &
            ")"//nl//"    implicit none"//nl//decls//body// &
            "end subroutine "//primal%name//"_element"//nl
    end subroutine element_source

    recursive subroutine check_reads(q, e, loop, args, message)
        !! Refuse a read of the loop index, an integer argument or an array
        !! element that is not at the loop index.
        type(fad_proc_t), intent(in) :: q
        integer, intent(in) :: e
        character(len=*), intent(in) :: loop
        type(arg_t), intent(in) :: args(:)
        character(len=:), allocatable, intent(inout) :: message
        integer :: k

        select case (q%exprs(e)%kind)
        case (FAD_VAR)
            if (lower(q%exprs(e)%text) == loop) then
                message = "the loop index "//loop//" is read as a value"
            else if (any(args%role == ARG_INT .and. names(args) == lower(q%exprs(e)%text))) then
                message = "the integer argument "//q%exprs(e)%text//" is read as a value"
            else if (is_array_arg(args, lower(q%exprs(e)%text))) then
                message = "the whole array "//q%exprs(e)%text//" is read"
            end if
        case (FAD_INDEX)
            if (is_array_arg(args, lower(q%exprs(e)%text)) .and. &
                size(q%exprs(e)%args) == 1) then
                if (q%exprs(q%exprs(e)%args(1))%kind == FAD_VAR .and. &
                    lower(q%exprs(q%exprs(e)%args(1))%text) == loop) return
            end if
            message = q%exprs(e)%text//"(...) is not read at the loop index "//loop
        end select
        if (len(message) > 0) return
        if (.not. allocated(q%exprs(e)%args)) return
        do k = 1, size(q%exprs(e)%args)
            call check_reads(q, q%exprs(e)%args(k), loop, args, message)
            if (len(message) > 0) return
        end do
    end subroutine check_reads

    subroutine device_element(code, name, element, message)
        !! The procedure `name` in `code` as a CUDA device function.
        character(len=*), intent(in) :: code, name
        type(element_t), intent(out) :: element
        character(len=:), allocatable, intent(out) :: message
        type(fad_proc_t) :: proc
        type(lower_status_t) :: lstat
        type(kernel_ir_t) :: ir
        type(kernel_emit_spec_t) :: spec
        type(str_t) :: device
        character(len=64), allocatable :: ins(:), outs(:)
        integer :: i, di, n_in, n_out
        logical :: ok

        message = ""
        call lower_source(code, proc, lstat, name)
        if (.not. lstat%ok) then
            message = "fortad op --target cuda: cannot read "//name//": "//lstat%message
            return
        end if
        allocate (ins(size(proc%params)), outs(size(proc%params)))
        n_in = 0
        n_out = 0
        do i = 1, size(proc%params)
            di = proc%decl_index(trim(proc%params(i)))
            select case (proc%decls(di)%intent)
            case (FAD_INTENT_IN)
                n_in = n_in + 1
                ins(n_in) = lower(trim(proc%params(i)))
            case (FAD_INTENT_OUT)
                n_out = n_out + 1
                outs(n_out) = lower(trim(proc%params(i)))
            case default
                message = "fortad op --target cuda: "//name//" has the argument "// &
                    trim(proc%params(i))//" with neither intent(in) nor intent(out)"
                return
            end select
        end do
        call lower_straight_line(proc, ins(:n_in), outs(:n_out), ir, ok, message)
        if (.not. ok) then
            message = "fortad op --target cuda: "//message
            return
        end if
        spec%name = str(name)
        allocate (spec%args(n_in), spec%outputs(n_out))
        do i = 1, n_in
            spec%args(i) = str(trim(ins(i)))
        end do
        do i = 1, n_out
            spec%outputs(i) = str(trim(outs(i)))
        end do
        spec%target = TARGET_CUDA
        spec%producer = str("fortad op --target cuda")
        spec%generator = str("fortad")
        spec%regenerate_command = str("fortad op --target cuda")
        device = emit_cuda_device_ir(ir, spec, ok, message)
        if (.not. ok) then
            message = "fortad op --target cuda: "//name//": "//message
            return
        end if
        element%name = name
        element%device = chars(device)
        element%ins = spec%args
        element%outs = spec%outputs
    end subroutine device_element

    function preamble() result(code)
        character(len=:), allocatable :: code

        code = "#include <cuda_runtime.h>"//nl// &
            "#include <stdint.h>"//nl// &
            "#include <stdio.h>"//nl// &
            "#include <string.h>"//nl//nl// &
            "#ifndef FORTAD_CUDA_OP_HELPERS"//nl// &
            "#define FORTAD_CUDA_OP_HELPERS"//nl// &
            "namespace {"//nl// &
            "constexpr int fad_block = 256;"//nl// &
            "// A fixed grid, so that block sums and their order depend only on n."//nl// &
            "constexpr int64_t fad_max_blocks = 1024;"//nl//nl// &
            "int fad_blocks(int64_t n)"//nl// &
            "{"//nl// &
            "    const int64_t blocks = (n + fad_block - 1) / fad_block;"//nl// &
            "    return (int)(blocks < fad_max_blocks ? blocks : fad_max_blocks);"//nl// &
            "}"//nl//nl// &
            "int fad_fail(char *message, size_t capacity, int code, const char *op, "// &
            "const char *what)"//nl// &
            "{"//nl// &
            "    if (capacity > 0) snprintf(message, capacity, ""%s: %s"", op, what);"//nl// &
            "    return code;"//nl// &
            "}"//nl//nl// &
            "int fad_cuda(cudaError_t error, char *message, size_t capacity, const char *op)"//nl// &
            "{"//nl// &
            "    if (error == cudaSuccess) return 0;"//nl// &
            "    return fad_fail(message, capacity, 5, op, cudaGetErrorString(error));"//nl// &
            "}"//nl//nl// &
            "// Sum of partial[0:count] in a fixed order, written to *total."//nl// &
            "__global__ void fad_sum_kernel(int count, const double *partial, double *total)"//nl// &
            "{"//nl// &
            "    __shared__ double share[fad_block];"//nl// &
            "    double sum = 0.0;"//nl// &
            "    for (int j = threadIdx.x; j < count; j += fad_block) sum += partial[j];"//nl// &
            "    share[threadIdx.x] = sum;"//nl// &
            "    __syncthreads();"//nl// &
            "    for (int width = fad_block / 2; width > 0; width /= 2) {"//nl// &
            "        if (threadIdx.x < width) share[threadIdx.x] += share[threadIdx.x + width];"//nl// &
            "        __syncthreads();"//nl// &
            "    }"//nl// &
            "    if (threadIdx.x == 0) *total = share[0];"//nl// &
            "}"//nl// &
            "}  // namespace"//nl// &
            "#endif"//nl
    end function preamble

    function value_kernel(op, args, value) result(code)
        character(len=*), intent(in) :: op
        type(arg_t), intent(in) :: args(:)
        type(element_t), intent(in) :: value
        character(len=:), allocatable :: code

        code = "__global__ void "//op//"_value_kernel(int64_t fad_n"// &
            params(args, ARG_IN, "", "const double *")// &
            params(args, ARG_OUT, "", "double *")//")"//nl// &
            "{"//nl//loop_head()// &
            locals(value%outs)// &
            "        "//call_element(value, args)// &
            stores(args, ARG_OUT, "")// &
            "    }"//nl//"}"//nl
    end function value_kernel

    function jvp_kernel(op, args, value, jvp) result(code)
        character(len=*), intent(in) :: op
        type(arg_t), intent(in) :: args(:)
        type(element_t), intent(in) :: value, jvp
        character(len=:), allocatable :: code

        code = "__global__ void "//op//"_jvp_kernel(int64_t fad_n"// &
            params(args, ARG_IN, "", "const double *")// &
            params(args, ARG_IN, "_d", "const double *")// &
            params(args, ARG_OUT, "", "double *")// &
            params(args, ARG_OUT, "_d", "double *")//")"//nl// &
            "{"//nl//loop_head()// &
            locals(value%outs)//locals(jvp%outs)// &
            zero_missing(args, ARG_OUT, "_d", jvp%outs)// &
            "        "//call_element(value, args)// &
            "        "//call_element(jvp, args)// &
            stores(args, ARG_OUT, "")//stores(args, ARG_OUT, "_d")// &
            "    }"//nl//"}"//nl
    end function jvp_kernel

    function vjp_kernel(op, args, vjps) result(code)
        !! Adjoints of array inputs per element; adjoints of scalar inputs as
        !! one partial sum per block, scalar s at partial[s*gridDim.x + block].
        character(len=*), intent(in) :: op
        type(arg_t), intent(in) :: args(:)
        type(element_t), intent(in) :: vjps(:)
        character(len=:), allocatable :: code
        integer :: i, k, s

        code = "__global__ void "//op//"_vjp_kernel(int64_t fad_n"// &
            params(args, ARG_IN, "", "const double *")// &
            params(args, ARG_OUT, "_b", "const double *")// &
            array_params(args, ARG_IN, "_b", "double *")// &
            ", double *fad_partial)"//nl//"{"//nl
        do i = 1, size(args)
            if (args(i)%role == ARG_IN .and. .not. args(i)%is_array) &
                code = code//"    double "//args(i)%name//"_b_sum = 0.0;"//nl
        end do
        code = code//loop_head()
        do i = 1, size(args)
            if (args(i)%role == ARG_IN) code = code//"        double "//args(i)%name// &
                "_b_total = 0.0;"//nl
        end do
        do k = 1, size(vjps)
            code = code//"        {"//nl//locals(vjps(k)%outs, "    ")// &
                "            "//call_element(vjps(k), args)
            ! Other outputs of the adjoint, such as primal values, are scratch.
            do i = 1, size(vjps(k)%outs)
                if (.not. is_input_adjoint(args, chars(vjps(k)%outs(i)))) cycle
                code = code//"            "//chars(vjps(k)%outs(i))//"_total += "// &
                    chars(vjps(k)%outs(i))//"_e;"//nl
            end do
            code = code//"        }"//nl
        end do
        do i = 1, size(args)
            if (args(i)%role /= ARG_IN) cycle
            if (args(i)%is_array) then
                code = code//"        "//args(i)%name//"_b[fad_i] = "//args(i)%name//"_b_total;"//nl
            else
                code = code//"        "//args(i)%name//"_b_sum += "//args(i)%name// &
                    "_b_total;"//nl
            end if
        end do
        code = code//"    }"//nl
        s = 0
        if (any(args%role == ARG_IN .and. .not. args%is_array)) &
            code = code//"    __shared__ double fad_share[fad_block];"//nl
        do i = 1, size(args)
            if (args(i)%role /= ARG_IN .or. args(i)%is_array) cycle
            code = code//"    fad_share[threadIdx.x] = "//args(i)%name//"_b_sum;"//nl// &
                "    __syncthreads();"//nl// &
                "    for (int width = fad_block / 2; width > 0; width /= 2) {"//nl// &
                "        if (threadIdx.x < width) fad_share[threadIdx.x] += "// &
                "fad_share[threadIdx.x + width];"//nl// &
                "        __syncthreads();"//nl// &
                "    }"//nl// &
                "    if (threadIdx.x == 0) fad_partial["//itoa(s)//" * gridDim.x + blockIdx.x]"// &
                " = fad_share[0];"//nl// &
                "    __syncthreads();"//nl
            s = s + 1
        end do
        code = code//"}"//nl
    end function vjp_kernel

    function entries(op, args, extent) result(code)
        character(len=*), intent(in) :: op, extent
        type(arg_t), intent(in) :: args(:)
        character(len=:), allocatable :: code
        character(len=:), allocatable :: check, ints
        integer :: i, k, s, n_scalar

        k = 0
        ints = ""
        do i = 1, size(args)
            if (args(i)%role /= ARG_INT) cycle
            if (args(i)%name == extent) ints = "    const int64_t fad_n = ints["//itoa(k)//"];"//nl
            k = k + 1
        end do
        check = ints//"    if (fad_n < 0) return fad_fail(message, capacity, 1, """//op// &
            """, """//extent//" is negative"");"//nl// &
            "    const cudaStream_t fad_stream = static_cast<cudaStream_t>(stream);"//nl
        n_scalar = count(args%role == ARG_IN .and. .not. args%is_array)

        code = "extern ""C"" int "//op//"_value(const int64_t ints[], void *inputs[], "// &
            "void *outputs[], void *stream, char *message, size_t capacity)"//nl// &
            "{"//nl//check// &
            "    if (fad_n > 0) "//op//"_value_kernel<<<fad_blocks(fad_n), fad_block, 0, "// &
            "fad_stream>>>(fad_n"//actuals(args, ARG_IN, "const double", "inputs")// &
            actuals(args, ARG_OUT, "double", "outputs")//");"//nl// &
            "    return fad_cuda(cudaGetLastError(), message, capacity, """//op//"_value"");"// &
            nl//"}"//nl//nl

        code = code//"extern ""C"" int "//op//"_jvp(const int64_t ints[], void *inputs[], "// &
            "void *input_tangents[], void *outputs[], void *output_tangents[], "// &
            "void *stream, char *message, size_t capacity)"//nl// &
            "{"//nl//check// &
            "    if (fad_n > 0) "//op//"_jvp_kernel<<<fad_blocks(fad_n), fad_block, 0, "// &
            "fad_stream>>>(fad_n"//actuals(args, ARG_IN, "const double", "inputs")// &
            actuals(args, ARG_IN, "const double", "input_tangents")// &
            actuals(args, ARG_OUT, "double", "outputs")// &
            actuals(args, ARG_OUT, "double", "output_tangents")//");"//nl// &
            "    return fad_cuda(cudaGetLastError(), message, capacity, """//op//"_jvp"");"// &
            nl//"}"//nl//nl

        code = code//"extern ""C"" int "//op//"_vjp(const int64_t ints[], void *inputs[], "// &
            "void *output_cotangents[], void *input_cotangents[], "// &
            "void *stream, char *message, size_t capacity)"//nl// &
            "{"//nl//check// &
            "    const char *fad_op = """//op//"_vjp"";"//nl// &
            "    int status;"//nl
        if (n_scalar > 0) then
            code = code//"    if (fad_n == 0) {"//nl
            k = 0
            do i = 1, size(args)
                if (args(i)%role /= ARG_IN) cycle
                if (.not. args(i)%is_array) code = code// &
                    "        status = fad_cuda(cudaMemsetAsync(input_cotangents["//itoa(k)// &
                    "], 0, sizeof(double), fad_stream), message, capacity, fad_op);"//nl// &
                    "        if (status != 0) return status;"//nl
                k = k + 1
            end do
            code = code//"        return 0;"//nl//"    }"//nl// &
                "    const int blocks = fad_blocks(fad_n);"//nl// &
                "    double *partial = nullptr;"//nl// &
                "    status = fad_cuda(cudaMallocAsync((void **)&partial, sizeof(double) * "// &
                itoa(n_scalar)//" * blocks, fad_stream), message, capacity, fad_op);"//nl// &
                "    if (status != 0) return status;"//nl// &
                "    "//op//"_vjp_kernel<<<blocks, fad_block, 0, fad_stream>>>(fad_n"// &
                actuals(args, ARG_IN, "const double", "inputs")// &
                actuals(args, ARG_OUT, "const double", "output_cotangents")// &
                array_actuals(args, ARG_IN, "double", "input_cotangents")//", partial);"//nl
            k = 0
            s = 0
            do i = 1, size(args)
                if (args(i)%role /= ARG_IN) cycle
                if (.not. args(i)%is_array) then
                    code = code//"    fad_sum_kernel<<<1, fad_block, 0, fad_stream>>>"// &
                        "(blocks, partial + "//itoa(s)//" * blocks, "// &
                        "static_cast<double *>(input_cotangents["//itoa(k)//"]));"//nl
                    s = s + 1
                end if
                k = k + 1
            end do
            code = code//"    status = fad_cuda(cudaGetLastError(), message, capacity, fad_op);"// &
                nl//"    const int freed = fad_cuda(cudaFreeAsync(partial, fad_stream), "// &
                "message, capacity, fad_op);"//nl// &
                "    return status != 0 ? status : freed;"//nl//"}"//nl
        else
            code = code//"    if (fad_n > 0) "//op//"_vjp_kernel<<<fad_blocks(fad_n), fad_block, 0, "// &
                "fad_stream>>>(fad_n"//actuals(args, ARG_IN, "const double", "inputs")// &
                actuals(args, ARG_OUT, "const double", "output_cotangents")// &
                array_actuals(args, ARG_IN, "double", "input_cotangents")//", nullptr);"//nl// &
                "    status = fad_cuda(cudaGetLastError(), message, capacity, fad_op);"//nl// &
                "    return status;"//nl//"}"//nl
        end if
    end function entries

    function describe_function(op, tag, args) result(code)
        character(len=*), intent(in) :: op, tag
        type(arg_t), intent(in) :: args(:)
        character(len=:), allocatable :: code
        integer :: i

        code = "extern ""C"" int "//op//"_describe(char *buffer, size_t capacity, "// &
            "size_t *required)"//nl//"{"//nl// &
            "    static const char text[] ="//nl// &
            "        ""fortad.op.v2\n"""//nl// &
            "        ""op "//op//"\n"""//nl// &
            "        ""version "//tag//"\n"""//nl// &
            "        ""device cuda\n"""//nl
        do i = 1, size(args)
            select case (args(i)%role)
            case (ARG_INT)
                code = code//"        ""int "//args(i)%name//"\n"""//nl
            case (ARG_IN)
                code = code//"        ""in "//args(i)%name//" real64 "//args(i)%dims//"\n"""//nl
            case (ARG_OUT)
                code = code//"        ""out "//args(i)%name//" real64 "//args(i)%dims//"\n"""//nl
            end select
        end do
        code = code//"        ""end\n"";"//nl// &
            "    *required = sizeof(text);"//nl// &
            "    if (capacity < sizeof(text)) return 1;"//nl// &
            "    memcpy(buffer, text, sizeof(text));"//nl// &
            "    return 0;"//nl//"}"//nl
    end function describe_function

    function ffi_handlers(op, args) result(code)
        !! XLA FFI handlers around the three entry points, for JAX.
        character(len=*), intent(in) :: op
        type(arg_t), intent(in) :: args(:)
        character(len=:), allocatable :: code
        integer :: n_in, n_out

        n_in = count(args%role == ARG_IN)
        n_out = count(args%role == ARG_OUT)
        code = "#ifdef FORTAD_XLA_FFI"//nl// &
            "#include ""xla/ffi/api/ffi.h"""//nl// &
            "#ifndef FORTAD_XLA_FFI_HELPERS"//nl// &
            "#define FORTAD_XLA_FFI_HELPERS"//nl// &
            "namespace {"//nl// &
            "namespace fad_ffi = xla::ffi;"//nl//nl// &
            "// Device addresses of operands [first, first + count)."//nl// &
            "fad_ffi::Error fad_ffi_args(const fad_ffi::RemainingArgs &args, size_t first, "// &
            "size_t count, void **address)"//nl// &
            "{"//nl// &
            "    for (size_t k = 0; k < count; ++k) {"//nl// &
            "        auto buffer = args.get<fad_ffi::AnyBuffer>(first + k);"//nl// &
            "        if (buffer.has_error()) return buffer.error();"//nl// &
            "        address[k] = buffer->untyped_data();"//nl// &
            "    }"//nl// &
            "    return fad_ffi::Error::Success();"//nl// &
            "}"//nl//nl// &
            "fad_ffi::Error fad_ffi_rets(fad_ffi::RemainingRets &rets, size_t first, "// &
            "size_t count, void **address, size_t *bytes)"//nl// &
            "{"//nl// &
            "    for (size_t k = 0; k < count; ++k) {"//nl// &
            "        auto buffer = rets.get<fad_ffi::AnyBuffer>(first + k);"//nl// &
            "        if (buffer.has_error()) return buffer.error();"//nl// &
            "        address[k] = (*buffer)->untyped_data();"//nl// &
            "        bytes[k] = (*buffer)->size_bytes();"//nl// &
            "    }"//nl// &
            "    return fad_ffi::Error::Success();"//nl// &
            "}"//nl//nl// &
            "// The error for a nonzero status, or with nan_on_error results of NaN."//nl// &
            "fad_ffi::Error fad_ffi_status(int status, const char *message, "// &
            "int64_t nan_on_error, void **address, const size_t *bytes, size_t count, "// &
            "cudaStream_t stream)"//nl// &
            "{"//nl// &
            "    if (status == 0) return fad_ffi::Error::Success();"//nl// &
            "    if (nan_on_error) {"//nl// &
            "        // All bits set is a quiet NaN in binary64."//nl// &
            "        for (size_t k = 0; k < count; ++k)"//nl// &
            "            if (cudaMemsetAsync(address[k], 0xff, bytes[k], stream) != cudaSuccess)"//nl// &
            "                return fad_ffi::Error::Internal(message);"//nl// &
            "        return fad_ffi::Error::Success();"//nl// &
            "    }"//nl// &
            "    if (status == 1) return fad_ffi::Error::InvalidArgument(message);"//nl// &
            "    return fad_ffi::Error::Internal(message);"//nl// &
            "}"//nl// &
            "}  // namespace"//nl// &
            "#endif"//nl//nl
        code = code//ffi_handler(op, "value", [n_in], [n_out])
        code = code//ffi_handler(op, "jvp", [n_in, n_in], [n_out, n_out])
        code = code//ffi_handler(op, "vjp", [n_in, n_out], [n_in])
        code = code//"#endif"//nl
    end function ffi_handlers

    function ffi_handler(op, kind, in_groups, out_groups) result(code)
        !! The handler of `<op>_<kind>`: operand groups `in_groups`, result
        !! groups `out_groups`, in the order of the entry point's lists.
        character(len=*), intent(in) :: op, kind
        integer, intent(in) :: in_groups(:), out_groups(:)
        character(len=:), allocatable :: code, lists
        integer :: g, first

        code = "static fad_ffi::Error "//op//"_"//kind//"_ffi_impl(cudaStream_t stream, "// &
            "fad_ffi::Span<const int64_t> ints, int64_t nan_on_error, "// &
            "fad_ffi::RemainingArgs args, fad_ffi::RemainingRets rets)"//nl//"{"//nl// &
            "    fad_ffi::Error error = fad_ffi::Error::Success();"//nl
        lists = ""
        first = 0
        do g = 1, size(in_groups)
            code = code//"    void *in"//itoa(g)//"["//itoa(max(1, in_groups(g)))//"];"//nl// &
                "    error = fad_ffi_args(args, "//itoa(first)//", "//itoa(in_groups(g))// &
                ", in"//itoa(g)//");"//nl//"    if (error.failure()) return error;"//nl
            lists = lists//"in"//itoa(g)//", "
            first = first + in_groups(g)
        end do
        code = code//"    void *out["//itoa(max(1, sum(out_groups)))//"];"//nl// &
            "    size_t bytes["//itoa(max(1, sum(out_groups)))//"];"//nl// &
            "    error = fad_ffi_rets(rets, 0, "//itoa(sum(out_groups))//", out, bytes);"//nl// &
            "    if (error.failure()) return error;"//nl
        first = 0
        do g = 1, size(out_groups)
            lists = lists//"out + "//itoa(first)//", "
            first = first + out_groups(g)
        end do
        code = code//"    char message[256] = """";"//nl// &
            "    const int status = "//op//"_"//kind//"(ints.begin(), "//lists// &
            "stream, message, sizeof message);"//nl// &
            "    return fad_ffi_status(status, message, nan_on_error, out, bytes, "// &
            itoa(sum(out_groups))//", stream);"//nl//"}"//nl// &
            "XLA_FFI_DEFINE_HANDLER_SYMBOL("//op//"_"//kind//"_ffi, "//op//"_"//kind// &
            "_ffi_impl,"//nl// &
            "    fad_ffi::Ffi::Bind()"//nl// &
            "        .Ctx<fad_ffi::PlatformStream<cudaStream_t>>()"//nl// &
            "        .Attr<fad_ffi::Span<const int64_t>>(""ints"")"//nl// &
            "        .Attr<int64_t>(""nan_on_error"")"//nl// &
            "        .RemainingArgs()"//nl// &
            "        .RemainingRets());"//nl//nl
    end function ffi_handler

    ! Text pieces --------------------------------------------------------

    function loop_head() result(code)
        character(len=:), allocatable :: code

        code = "    const int64_t fad_stride = (int64_t)gridDim.x * blockDim.x;"//nl// &
            "    for (int64_t fad_i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; "// &
            "fad_i < fad_n; fad_i += fad_stride) {"//nl
    end function loop_head

    function params(args, role, affix, type) result(code)
        type(arg_t), intent(in) :: args(:)
        integer, intent(in) :: role
        character(len=*), intent(in) :: affix, type
        character(len=:), allocatable :: code
        integer :: i

        code = ""
        do i = 1, size(args)
            if (args(i)%role == role) code = code//", "//type//args(i)%name//affix
        end do
    end function params

    function array_params(args, role, affix, type) result(code)
        type(arg_t), intent(in) :: args(:)
        integer, intent(in) :: role
        character(len=*), intent(in) :: affix, type
        character(len=:), allocatable :: code
        integer :: i

        code = ""
        do i = 1, size(args)
            if (args(i)%role == role .and. args(i)%is_array) &
                code = code//", "//type//args(i)%name//affix
        end do
    end function array_params

    function actuals(args, role, type, list) result(code)
        type(arg_t), intent(in) :: args(:)
        integer, intent(in) :: role
        character(len=*), intent(in) :: type, list
        character(len=:), allocatable :: code
        integer :: i, k

        code = ""
        k = 0
        do i = 1, size(args)
            if (args(i)%role /= role) cycle
            code = code//", static_cast<"//type//" *>("//list//"["//itoa(k)//"])"
            k = k + 1
        end do
    end function actuals

    function array_actuals(args, role, type, list) result(code)
        type(arg_t), intent(in) :: args(:)
        integer, intent(in) :: role
        character(len=*), intent(in) :: type, list
        character(len=:), allocatable :: code
        integer :: i, k

        code = ""
        k = 0
        do i = 1, size(args)
            if (args(i)%role /= role) cycle
            if (args(i)%is_array) code = code//", static_cast<"//type//" *>("//list// &
                "["//itoa(k)//"])"
            k = k + 1
        end do
    end function array_actuals

    function locals(outs, indent) result(code)
        type(str_t), intent(in) :: outs(:)
        character(len=*), intent(in), optional :: indent
        character(len=:), allocatable :: code
        integer :: i

        code = ""
        do i = 1, size(outs)
            code = code//"        "
            if (present(indent)) code = code//indent
            code = code//"double "//chars(outs(i))//"_e;"//nl
        end do
    end function locals

    function zero_missing(args, role, affix, outs) result(code)
        !! An output tangent the element procedure does not compute is zero.
        type(arg_t), intent(in) :: args(:)
        integer, intent(in) :: role
        character(len=*), intent(in) :: affix
        type(str_t), intent(in) :: outs(:)
        character(len=:), allocatable :: code
        integer :: i, k
        logical :: found

        code = ""
        do i = 1, size(args)
            if (args(i)%role /= role) cycle
            found = .false.
            do k = 1, size(outs)
                if (chars(outs(k)) == args(i)%name//affix) found = .true.
            end do
            if (.not. found) code = code//"        double "//args(i)%name//affix// &
                "_e = 0.0;"//nl
        end do
    end function zero_missing

    function call_element(element, args) result(code)
        !! Call of `element` reading inputs, tangents and cotangents at i,
        !! scalars at 0, and writing its outputs to the locals `<name>_e`.
        type(element_t), intent(in) :: element
        type(arg_t), intent(in) :: args(:)
        character(len=:), allocatable :: code, name, primal
        integer :: k, j

        code = element%name//"("
        do k = 1, size(element%ins)
            name = chars(element%ins(k))
            primal = name
            j = len(name) - 1
            if (j > 1) then
                if (name(j:) == "_d" .or. name(j:) == "_b") primal = name(:j - 1)
            end if
            if (k > 1) code = code//", "
            if (is_array_arg(args, primal)) then
                code = code//name//"[fad_i]"
            else
                code = code//name//"[0]"
            end if
        end do
        do k = 1, size(element%outs)
            if (k > 1 .or. size(element%ins) > 0) code = code//", "
            code = code//"&"//chars(element%outs(k))//"_e"
        end do
        code = code//");"//nl
    end function call_element

    function stores(args, role, affix) result(code)
        type(arg_t), intent(in) :: args(:)
        integer, intent(in) :: role
        character(len=*), intent(in) :: affix
        character(len=:), allocatable :: code
        integer :: i

        code = ""
        do i = 1, size(args)
            if (args(i)%role == role) code = code//"        "//args(i)%name//affix// &
                "[fad_i] = "//args(i)%name//affix//"_e;"//nl
        end do
    end function stores

    function commented(text) result(code)
        character(len=*), intent(in) :: text
        character(len=:), allocatable :: code
        integer :: first, last

        code = ""
        first = 1
        do while (first <= len(text))
            last = index(text(first:), nl) + first - 1
            if (last < first) last = len(text) + 1
            code = code//"//   "//text(first:last - 1)//nl
            first = last + 1
        end do
    end function commented

    ! Small helpers -----------------------------------------------------

    pure function names(args) result(list)
        type(arg_t), intent(in) :: args(:)
        character(len=64) :: list(size(args))
        integer :: i

        do i = 1, size(args)
            list(i) = lower(args(i)%name)
        end do
    end function names

    logical function is_array_arg(args, name)
        type(arg_t), intent(in) :: args(:)
        character(len=*), intent(in) :: name

        is_array_arg = any((args%role == ARG_IN .or. args%role == ARG_OUT) .and. &
            args%is_array .and. names(args) == name)
    end function is_array_arg

    logical function is_input_adjoint(args, name)
        type(arg_t), intent(in) :: args(:)
        character(len=*), intent(in) :: name
        integer :: i

        is_input_adjoint = .false.
        do i = 1, size(args)
            if (args(i)%role == ARG_IN .and. lower(args(i)%name)//"_b" == name) &
                is_input_adjoint = .true.
        end do
    end function is_input_adjoint

    logical function is_output_array(args, name)
        type(arg_t), intent(in) :: args(:)
        character(len=*), intent(in) :: name

        is_output_array = any(args%role == ARG_OUT .and. args%is_array .and. &
            names(args) == name)
    end function is_output_array

    pure logical function c_name_ok(name) result(ok)
        !! Usable as a C++ parameter beside the generated `fad_` names.
        character(len=*), intent(in) :: name

        select case (name)
        case ("and", "auto", "bool", "break", "case", "catch", "char", "class", &
                "const", "continue", "default", "delete", "do", "double", "else", &
                "enum", "explicit", "extern", "false", "float", "for", "friend", &
                "goto", "if", "inline", "int", "long", "mutable", "namespace", "new", &
                "not", "operator", "or", "private", "protected", "public", "register", &
                "return", "short", "signed", "sizeof", "static", "struct", "switch", &
                "template", "this", "throw", "true", "try", "typedef", "union", &
                "unsigned", "using", "virtual", "void", "volatile", "while", "xor")
            ok = .false.
        case default
            ok = index(name, "fad_") /= 1
        end select
    end function c_name_ok

    pure function base(text) result(name)
        character(len=*), intent(in) :: text
        character(len=:), allocatable :: name

        name = text
        if (index(text, "(") > 0) name = text(:index(text, "(") - 1)
    end function base

    function joined(list) result(text)
        character(len=*), intent(in) :: list(:)
        character(len=:), allocatable :: text
        integer :: i

        text = ""
        do i = 1, size(list)
            if (i > 1) text = text//", "
            text = text//trim(list(i))
        end do
    end function joined

    pure function squeeze(text) result(out)
        character(len=*), intent(in) :: text
        character(len=:), allocatable :: out
        integer :: k

        out = ""
        do k = 1, len(text)
            if (text(k:k) /= " ") out = out//text(k:k)
        end do
    end function squeeze

    pure function lower(text) result(out)
        character(len=*), intent(in) :: text
        character(len=len(text)) :: out
        integer :: k

        out = text
        do k = 1, len(text)
            if (lge(text(k:k), "A") .and. lle(text(k:k), "Z")) &
                out(k:k) = achar(iachar(text(k:k)) + 32)
        end do
    end function lower

    function itoa(n) result(text)
        integer, intent(in) :: n
        character(len=:), allocatable :: text
        character(len=16) :: buf

        write (buf, '(i0)') n
        text = trim(buf)
    end function itoa

end module fortad_op_cuda
