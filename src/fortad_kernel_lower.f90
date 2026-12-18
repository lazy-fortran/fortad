module fortad_kernel_lower
    !! The straight-line subset of fortad_ir as fortgen's kernel IR, so that
    !! every fortgen backend, CUDA among them, can emit fortad's derivatives.
    !!
    !! A procedure lowers when its body is a sequence of assignments to scalar
    !! names whose values use literals, scalar names, `+ - * / **`, unary
    !! minus and the functions fortgen knows. Everything else (loops,
    !! branches, calls, array elements, components, logical values) is
    !! refused with its name and line. A name assigned twice takes its latest
    !! value, so reverse-mode accumulations such as `u_b = u_b + t` lower as
    !! written.
    use, intrinsic :: iso_fortran_env, only: dp => real64, int64
    use fortad_ir, only: fad_proc_t, FAD_CONST, FAD_VAR, FAD_BINOP, FAD_UNOP, &
        FAD_CALL, FAD_INDEX, FAD_ASSIGN
    use fortgen_kernel_ir, only: kernel_ir_t, kernel_ir_node_t, IR_LITERAL, &
        IR_SYMBOL, IR_ADD, IR_MUL, IR_POW, IR_FUNCTION, kernel_ir_validate_structure
    use fortgen_functions, only: fortran_function_supported, fortran_function_arity_ok
    use fortgen_string, only: str, chars
    implicit none
    private

    public :: lower_straight_line

    type :: builder_t
        type(kernel_ir_node_t), allocatable :: nodes(:)
        integer, allocatable :: operands(:)
        integer :: n_nodes = 0, n_operands = 0
    end type builder_t

    type :: binding_t
        character(len=:), allocatable :: name
        integer :: node = 0
    end type binding_t

contains

    subroutine lower_straight_line(proc, inputs, outputs, ir, ok, message)
        !! Kernel IR of `proc` with one symbol per name in `inputs`, in that
        !! order, and one output per name in `outputs`: its value at the end
        !! of the body. An input that is also assigned starts at its symbol.
        type(fad_proc_t), intent(in) :: proc
        character(len=*), intent(in) :: inputs(:), outputs(:)
        type(kernel_ir_t), intent(out) :: ir
        logical, intent(out) :: ok
        character(len=:), allocatable, intent(out) :: message
        type(builder_t) :: b
        type(binding_t), allocatable :: env(:)
        integer, allocatable :: memo(:), roots(:)
        integer :: i, k, node

        ok = .false.
        message = ""
        allocate (b%nodes(16), b%operands(32), env(0))
        do k = 1, proc%n_decls
            if (proc%decls(k)%is_array) then
                message = refusal(proc, proc%decls(k)%line, proc%decls(k)%name// &
                    " is an array, not a scalar")
                return
            end if
        end do
        do k = 1, size(inputs)
            node = add_node(b, IR_SYMBOL, [integer ::], name=trim(inputs(k)))
            call bind(env, trim(inputs(k)), node)
        end do
        allocate (memo(max(1, proc%n_exprs)))
        do i = 1, proc%n_stmts
            associate (s => proc%stmts(i))
                if (s%kind /= FAD_ASSIGN) then
                    message = refusal(proc, s%line, "the "//statement_name(s%kind)// &
                        " statement is not straight-line code")
                    return
                end if
                if (s%target == "!fad_raw" .or. scan(s%target, "(%") > 0) then
                    message = refusal(proc, s%line, "assignment to "//s%target// &
                        " is not to a scalar name")
                    return
                end if
                ! The arena shares subtrees across statements, but a name may
                ! change its value between them: memoise within one statement.
                memo = 0
                call lower_expr(proc, s%value, env, memo, b, node, message)
                if (len(message) > 0) then
                    message = refusal(proc, s%line, message)
                    return
                end if
                call bind(env, lower_name(s%target), node)
            end associate
        end do

        allocate (ir%outputs(size(outputs)))
        do k = 1, size(outputs)
            ir%outputs(k) = lookup(env, lower_name(trim(outputs(k))))
            if (ir%outputs(k) == 0) then
                message = "fortad: output "//trim(outputs(k))//" of "//proc%name// &
                    " is never set"
                return
            end if
        end do
        roots = ir%outputs
        call keep_live(b, roots, ir)
        ir%outputs = roots
        call kernel_ir_validate_structure(ir, ok, message)
    end subroutine lower_straight_line

    recursive subroutine lower_expr(proc, e, env, memo, b, node, message)
        type(fad_proc_t), intent(in) :: proc
        integer, intent(in) :: e
        type(binding_t), intent(in) :: env(:)
        integer, intent(inout) :: memo(:)
        type(builder_t), intent(inout) :: b
        integer, intent(out) :: node
        character(len=:), allocatable, intent(inout) :: message
        integer, allocatable :: args(:)
        integer :: k, minus_one
        real(dp) :: value

        node = 0
        if (memo(e) > 0) then
            node = memo(e)
            return
        end if
        associate (x => proc%exprs(e))
            if (allocated(x%args)) then
                allocate (args(size(x%args)))
                do k = 1, size(x%args)
                    call lower_expr(proc, x%args(k), env, memo, b, args(k), message)
                    if (len(message) > 0) return
                end do
            else
                allocate (args(0))
            end if
            select case (x%kind)
            case (FAD_CONST)
                if (.not. real_literal(x%text, value)) then
                    message = "literal "//x%text//" is not a real number"
                    return
                end if
                node = literal(b, value)
            case (FAD_VAR)
                node = lookup(env, lower_name(x%text))
                if (node == 0) then
                    message = x%text//" is read before it is set"
                    return
                end if
            case (FAD_BINOP)
                select case (x%text)
                case ("+")
                    node = add_node(b, IR_ADD, args)
                case ("-")
                    minus_one = literal(b, -1.0_dp)
                    node = add_node(b, IR_MUL, [minus_one, args(2)])
                    node = add_node(b, IR_ADD, [args(1), node])
                case ("*")
                    node = add_node(b, IR_MUL, args)
                case ("/")
                    minus_one = literal(b, -1.0_dp)
                    node = add_node(b, IR_POW, [args(2), minus_one])
                    node = add_node(b, IR_MUL, [args(1), node])
                case ("**")
                    node = add_node(b, IR_POW, args)
                case default
                    message = "operator "//x%text//" has no real value"
                    return
                end select
            case (FAD_UNOP)
                select case (x%text)
                case ("-")
                    minus_one = literal(b, -1.0_dp)
                    node = add_node(b, IR_MUL, [minus_one, args(1)])
                case ("+")
                    node = args(1)
                case default
                    message = "operator "//x%text//" has no real value"
                    return
                end select
            case (FAD_CALL)
                if (.not. fortran_function_supported(lower_name(x%text)) .or. &
                    .not. fortran_function_arity_ok(lower_name(x%text), size(args))) then
                    message = "call of "//x%text//" is not a kernel function"
                    return
                end if
                node = add_node(b, IR_FUNCTION, args, name=lower_name(x%text))
            case (FAD_INDEX)
                message = "array element "//x%text//"(...) is not a scalar name"
                return
            case default
                message = "expression kind "//itoa(x%kind)//" is not straight-line"
                return
            end select
        end associate
        memo(e) = node
    end subroutine lower_expr

    integer function literal(b, value) result(node)
        type(builder_t), intent(inout) :: b
        real(dp), intent(in) :: value

        node = add_node(b, IR_LITERAL, [integer ::], value=value)
    end function literal

    integer function add_node(b, operation, operands, name, value) result(node)
        !! The node, shared with an equal one already built. Nodes are pure, so
        !! one node per distinct operation, operands, name and value computes
        !! each subexpression once, also across statements. The two operands
        !! of a sum or product are ordered, which is exact for a binary
        !! floating-point sum or product.
        type(builder_t), intent(inout) :: b
        integer, intent(in) :: operation
        integer, intent(in) :: operands(:)
        character(len=*), intent(in), optional :: name
        real(dp), intent(in), optional :: value
        type(kernel_ir_node_t), allocatable :: grown(:)
        integer, allocatable :: more(:), key(:)
        character(len=:), allocatable :: label
        real(dp) :: number
        integer :: k

        key = operands
        if ((operation == IR_ADD .or. operation == IR_MUL) .and. size(key) == 2) then
            if (key(1) > key(2)) key = [key(2), key(1)]
        end if
        label = ""
        if (present(name)) label = name
        number = 0.0_dp
        if (present(value)) number = value
        do k = 1, b%n_nodes
            if (b%nodes(k)%operation /= operation) cycle
            if (b%nodes(k)%n_operands /= size(key)) cycle
            if (size(key) > 0) then
                if (any(b%operands(b%nodes(k)%first_operand: &
                    b%nodes(k)%first_operand + size(key) - 1) /= key)) cycle
            end if
            if (operation == IR_LITERAL) then
                ! Compare bits, so that 0 and -0 stay apart.
                if (transfer(b%nodes(k)%value, 0_int64) /= transfer(number, 0_int64)) cycle
            end if
            if (operation == IR_SYMBOL .or. operation == IR_FUNCTION) then
                if (chars(b%nodes(k)%name) /= label) cycle
            end if
            node = k
            return
        end do

        if (b%n_nodes == size(b%nodes)) then
            allocate (grown(2*size(b%nodes)))
            grown(:b%n_nodes) = b%nodes(:b%n_nodes)
            call move_alloc(grown, b%nodes)
        end if
        do while (b%n_operands + size(key) > size(b%operands))
            allocate (more(2*size(b%operands)))
            more(:b%n_operands) = b%operands(:b%n_operands)
            call move_alloc(more, b%operands)
        end do
        b%n_nodes = b%n_nodes + 1
        node = b%n_nodes
        b%nodes(node)%operation = operation
        b%nodes(node)%n_operands = size(key)
        b%nodes(node)%first_operand = 0
        b%nodes(node)%value = number
        if (size(key) > 0) then
            b%nodes(node)%first_operand = b%n_operands + 1
            b%operands(b%n_operands + 1:b%n_operands + size(key)) = key
            b%n_operands = b%n_operands + size(key)
        end if
        if (present(name)) b%nodes(node)%name = str(name)
    end function add_node

    subroutine keep_live(b, outputs, ir)
        !! `ir` with the nodes `outputs` need and every symbol, renumbered in
        !! the same order. A value a later assignment replaced is left out.
        type(builder_t), intent(in) :: b
        integer, intent(inout) :: outputs(:)
        type(kernel_ir_t), intent(inout) :: ir
        logical, allocatable :: live(:)
        integer, allocatable :: new_index(:)
        integer :: i, j, n, m, first

        allocate (live(b%n_nodes), source=.false.)
        live(outputs) = .true.
        do i = b%n_nodes, 1, -1
            if (b%nodes(i)%operation == IR_SYMBOL) live(i) = .true.
            if (.not. live(i)) cycle
            first = b%nodes(i)%first_operand
            do j = 1, b%nodes(i)%n_operands
                live(b%operands(first + j - 1)) = .true.
            end do
        end do
        allocate (new_index(b%n_nodes), source=0)
        allocate (ir%nodes(count(live)), ir%operands(b%n_operands))
        n = 0
        m = 0
        do i = 1, b%n_nodes
            if (.not. live(i)) cycle
            n = n + 1
            new_index(i) = n
            ir%nodes(n) = b%nodes(i)
            first = b%nodes(i)%first_operand
            if (b%nodes(i)%n_operands > 0) then
                ir%nodes(n)%first_operand = m + 1
                do j = 1, b%nodes(i)%n_operands
                    ir%operands(m + j) = new_index(b%operands(first + j - 1))
                end do
                m = m + b%nodes(i)%n_operands
            end if
        end do
        ir%operands = ir%operands(:m)
        ir%n_nodes = n
        ir%n_operands = m
        outputs = new_index(outputs)
    end subroutine keep_live

    subroutine bind(env, name, node)
        type(binding_t), allocatable, intent(inout) :: env(:)
        character(len=*), intent(in) :: name
        integer, intent(in) :: node
        type(binding_t), allocatable :: grown(:)
        integer :: k

        do k = 1, size(env)
            if (env(k)%name == name) then
                env(k)%node = node
                return
            end if
        end do
        allocate (grown(size(env) + 1))
        grown(:size(env)) = env
        grown(size(env) + 1)%name = name
        grown(size(env) + 1)%node = node
        call move_alloc(grown, env)
    end subroutine bind

    integer function lookup(env, name) result(node)
        type(binding_t), intent(in) :: env(:)
        character(len=*), intent(in) :: name
        integer :: k

        node = 0
        do k = 1, size(env)
            if (env(k)%name == name) then
                node = env(k)%node
                return
            end if
        end do
    end function lookup

    logical function real_literal(text, value) result(ok)
        !! `text` without its kind suffix, with a `d` exponent read as `e`.
        character(len=*), intent(in) :: text
        real(dp), intent(out) :: value
        character(len=:), allocatable :: digits
        integer :: k, stat

        value = 0.0_dp
        digits = text
        k = index(digits, "_")
        if (k > 0) digits = digits(:k - 1)
        ok = len(digits) > 0 .and. verify(digits, "0123456789.+-eEdD") == 0
        if (.not. ok) return
        do k = 1, len(digits)
            if (digits(k:k) == "d" .or. digits(k:k) == "D") digits(k:k) = "e"
        end do
        read (digits, *, iostat=stat) value
        ok = stat == 0
    end function real_literal

    function refusal(proc, line, why) result(text)
        type(fad_proc_t), intent(in) :: proc
        integer, intent(in) :: line
        character(len=*), intent(in) :: why
        character(len=:), allocatable :: text

        text = "fortad: "//proc%name
        if (line > 0) text = text//", line "//itoa(line)
        text = text//": "//why
    end function refusal

    function statement_name(kind) result(name)
        use fortad_ir, only: FAD_DO, FAD_IF, FAD_ELSE, FAD_CALL_STMT, FAD_ALLOCATE
        integer, intent(in) :: kind
        character(len=:), allocatable :: name

        select case (kind)
        case (FAD_DO)
            name = "do"
        case (FAD_IF, FAD_ELSE)
            name = "if"
        case (FAD_CALL_STMT)
            name = "call"
        case (FAD_ALLOCATE)
            name = "allocate"
        case default
            name = "kind "//itoa(kind)
        end select
    end function statement_name

    pure function lower_name(text) result(lowered)
        character(len=*), intent(in) :: text
        character(len=len(text)) :: lowered
        integer :: k

        lowered = text
        do k = 1, len(text)
            if (lge(text(k:k), "A") .and. lle(text(k:k), "Z")) &
                lowered(k:k) = achar(iachar(text(k:k)) + 32)
        end do
    end function lower_name

    function itoa(n) result(text)
        integer, intent(in) :: n
        character(len=:), allocatable :: text
        character(len=16) :: buf

        write (buf, '(i0)') n
        text = trim(buf)
    end function itoa

end module fortad_kernel_lower
