module fortad_lower_expressions
    !! Expressions of the FortFront tree as expressions of the IR.
    use fortad_emit, only: emit_expr
    use fortad_ir, only: fad_proc_t, fad_expr_t, fad_stmt_t, fad_decl_t, &
        FAD_INDEX, FAD_VAR, FAD_ASSIGN, FAD_CALL_STMT, FAD_SELECT_TYPE, &
        FAD_TYPE_IS, FAD_CLASS_DEFAULT, FAD_END_SELECT, &
        expr_const, expr_var, expr_binop, expr_unop, fad_set_expr_call
    use fortad_lower_calls, only: called_name, passed_procedure, &
        is_procedure_pointer, tagged_pointer, is_bound_call, binding_t, &
        find_binding, dummy_of
    use fortad_syntax, only: refuse, line_of, text_of_token, &
        name_of_symbol, procedure_name, child, children, base_of, is_global, is_real_type, &
        is_polymorphic, itoa, same_name
    use fortran_tokens, only: token
    use symbols, only: b_character, b_complex, b_derived, b_double => b_real, &
        b_integer, b_logical, s_constant, s_function, symbol, types
    use tree, only: node, e_name, e_literal, e_unary, e_binary, e_member, &
        e_arguments, e_section, e_empty, e_named, e_constructor, e_parentheses, &
        e_element, e_part, e_substring, e_call, e_intrinsic, e_structure
    implicit none
    private

    public :: lower_expr, lower_object, lower_target, lower_arguments, alias, &
        forget_aliases, component_of, annotate_component, type_text, &
        lower_bound_call

    type :: alias_t
        !! A name of ASSOCIATE and what it stands for.
        integer :: symbol = 0
        character(len=:), allocatable :: target
    end type alias_t
    type(alias_t), allocatable :: aliases(:)

contains

    subroutine forget_aliases()
        if (allocated(aliases)) deallocate (aliases)
        allocate (aliases(0))
    end subroutine forget_aliases

    subroutine alias(name, target)
        integer, intent(in) :: name
        character(len=*), intent(in) :: target

        aliases = [aliases, alias_t(name, target)]
    end subroutine alias

    recursive integer function lower_expr(n, proc) result(out)
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc

        out = lower_object(n, proc, .false.)
    end function lower_expr

    recursive integer function lower_object(n, proc, is_owner) result(out)
        !! `is_owner`: ALLOCATE, DEALLOCATE and MOVE_ALLOC may name a whole
        !! allocatable component.
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        logical, intent(in) :: is_owner
        type(fad_expr_t) :: e
        integer, allocatable :: args(:)
        character(len=:), allocatable :: names(:)
        integer :: left, right

        out = 0
        select case (node(n)%kind)
        case (e_name)
            out = proc%add_expr(expr_var(name_text(n)))
        case (e_literal)
            out = proc%add_expr(expr_const(text_of_token(node(n)%token)))
        case (e_parentheses)
            out = lower_expr(node(n)%child, proc)
        case (e_unary)
            right = lower_expr(node(n)%child, proc)
            select case (text_of_token(node(n)%token))
            case ("-")
                out = proc%add_expr(expr_binop("-", &
                    proc%add_expr(expr_const("0")), right))
            case ("+")
                out = right
            case default
                out = proc%add_expr(expr_unop(text_of_token(node(n)%token), right))
            end select
        case (e_binary)
            left = lower_expr(node(n)%child, proc)
            right = lower_expr(child(n, 2), proc)
            out = proc%add_expr(expr_binop(text_of_token(node(n)%token), left, &
                right))
        case (e_member)
            call check_component(n, .true., is_owner)
            e%kind = FAD_VAR
            e%text = component_text(n, proc)
            allocate (e%args(0))
            call annotate_component(n, e)
            out = proc%add_expr(e)
        case (e_element)
            if (component_of(n) > 0) &
                call check_component(component_of(n), .false., is_owner)
            e%kind = FAD_INDEX
            e%text = object_text(node(n)%child, proc)
            e%args = lower_subscripts(n, proc)
            if (component_of(n) > 0) call annotate_component(component_of(n), e)
            out = proc%add_expr(e)
        case (e_part)
            out = lower_part(n, proc)
        case (e_substring)
            call refuse_section(n, "character substrings are not array storage")
        case (e_call, e_intrinsic, e_structure, e_arguments)
            if (is_bound_call(n)) then
                call lower_bound_call(n, proc, line_of(n), out)
                return
            end if
            if (node(n)%kind == e_intrinsic) call check_associated(n)
            if (tagged_pointer(n)) call refuse( &
                "unsupported branch-merged procedure-pointer callback at line "// &
                itoa(line_of(n))//": only a direct scalar pointer call is supported")
            call lower_arguments(n, proc, args, names, .false.)
            call fad_set_expr_call(e, called_name(n), args, names)
            call passed_procedure(n, e%callback_formal, e%callback_target)
            out = proc%add_expr(e)
        case default
            call refuse("unsupported expression at line "//itoa(line_of(n)))
        end select
    end function lower_object

    function name_text(n) result(text)
        !! A name, or what an ASSOCIATE name stands for.
        integer, intent(in) :: n
        character(len=:), allocatable :: text
        integer :: i

        do i = 1, size(aliases)
            if (aliases(i)%symbol /= node(n)%symbol) cycle
            text = aliases(i)%target
            return
        end do
        text = text_of_token(node(n)%token)
    end function name_text

    recursive function object_text(n, proc) result(text)
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        character(len=:), allocatable :: text

        select case (node(n)%kind)
        case (e_name)
            text = name_text(n)
        case (e_member)
            text = component_text(n, proc)
        case default
            text = emit_expr(proc, lower_expr(n, proc))
        end select
    end function object_text

    recursive function component_text(n, proc) result(text)
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        character(len=:), allocatable :: text

        text = object_text(node(n)%child, proc)//"%"// &
            text_of_token(node(child(n, 2))%token)
    end function component_text

    integer function component_of(n) result(member)
        !! The component that a whole component or an element of it names.
        integer, intent(in) :: n

        member = 0
        if (node(n)%kind == e_member) then
            member = n
        else if (node(n)%kind == e_element .or. node(n)%kind == e_part .or. &
                node(n)%kind == e_arguments) then
            if (node(node(n)%child)%kind == e_member) member = node(n)%child
        end if
    end function component_of

    recursive function lower_subscripts(n, proc) result(args)
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        integer, allocatable :: args(:)
        integer :: i, subscript

        allocate (args(size(children(n)) - 1))
        subscript = child(n, 2)
        do i = 1, size(args)
            args(i) = lower_expr(subscript, proc)
            if (proc%exprs(args(i))%kind == FAD_INDEX) call refuse_vector(n)
            subscript = node(subscript)%next
        end do
    end function lower_subscripts

    recursive integer function lower_part(n, proc) result(out)
        !! A section x(2:n), or elements with a vector of fixed subscripts.
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        type(fad_expr_t) :: e, range
        integer :: base, s, subscript, i
        integer, allocatable :: bounds(:)
        character(len=:), allocatable :: first, last

        out = 0
        base = node(n)%child
        if (any_vector(n)) then
            if (.not. has_fixed_vector(n)) call refuse_vector(n)
            e%kind = FAD_INDEX
            e%text = object_text(base, proc)
            e%args = lower_subscripts(n, proc)
            out = proc%add_expr(e)
            return
        end if
        if (size(children(n)) > 3) call refuse_section(n, &
            "rank greater than two is not supported")
        if (node(base)%kind /= e_name) call refuse_section(n, &
            "component or computed bases have untracked storage identity")
        s = node(base)%symbol
        if (symbol(s)%is_associated) call refuse_section(n, &
            "ASSOCIATE or computed bases have untracked storage identity")
        if (symbol(s)%is_pointer .or. symbol(s)%is_target) call refuse_section(n, &
            "pointer/target alias storage identity is not tracked")
        if (is_global(s)) call refuse_section(n, &
            "global mutable storage identity is not tracked")
        i = proc%decl_index(name_text(base))
        if (i == 0) call refuse_section(n, "the section base is not declared")
        if (.not. is_contiguous(proc, i)) call refuse_section(n, &
            "the section base is not declared contiguous or owning")

        e%kind = FAD_INDEX
        e%text = name_text(base)
        e%is_array_section = .true.
        allocate (e%args(size(children(n)) - 1))
        subscript = child(n, 2)
        do i = 1, size(e%args)
            if (node(subscript)%kind == e_section) then
                bounds = children(subscript)
                if (size(bounds) > 2) then
                    if (node(bounds(3))%kind /= e_empty) call refuse_section(n, &
                        "a stride makes the section noncontiguous")
                end if
                first = ""
                last = ""
                if (size(bounds) > 0) first = bound_text(bounds(1), proc)
                if (size(bounds) > 1) last = bound_text(bounds(2), proc)
                range%kind = FAD_VAR
                range%text = first//":"//last
                if (.not. allocated(range%args)) allocate (range%args(0))
                e%args(i) = proc%add_expr(range)
            else
                e%args(i) = lower_expr(subscript, proc)
            end if
            subscript = node(subscript)%next
        end do
        out = proc%add_expr(e)
    end function lower_part

    recursive function bound_text(n, proc) result(text)
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        character(len=:), allocatable :: text

        text = ""
        if (node(n)%kind /= e_empty) text = emit_expr(proc, lower_expr(n, proc))
    end function bound_text

    logical function any_vector(n) result(yes)
        integer, intent(in) :: n
        integer :: subscript

        yes = .false.
        subscript = child(n, 2)
        do while (subscript > 0)
            if (node(subscript)%kind /= e_section .and. &
                node(subscript)%rank > 0) yes = .true.
            subscript = node(subscript)%next
        end do
    end function any_vector

    logical function has_fixed_vector(n) result(yes)
        !! One subscript that is a named constant with different elements inside
        !! the bounds. A reverse sweep may then add to the elements one by one.
        integer, intent(in) :: n
        integer :: subscript, s, i, value, extent, failure
        integer, allocatable :: elements(:), seen(:)
        character(len=32) :: digits

        yes = .false.
        if (size(children(n)) /= 2) return
        if (node(node(n)%child)%kind /= e_name) return
        subscript = child(n, 2)
        if (node(subscript)%kind /= e_name) return
        s = node(subscript)%symbol
        if (symbol(s)%kind /= s_constant) return
        if (symbol(s)%start == 0) return
        if (node(symbol(s)%start)%kind /= e_constructor) return
        extent = int(symbol(node(node(n)%child)%symbol)%elements)
        if (extent <= 0) return
        elements = children(symbol(s)%start)
        allocate (seen(0))
        do i = 1, size(elements)
            if (node(elements(i))%kind /= e_literal) return
            digits = text_of_token(node(elements(i))%token)
            read (digits, *, iostat=failure) value
            if (failure /= 0) return
            if (value < 1 .or. value > extent .or. any(seen == value)) return
            seen = [seen, value]
        end do
        yes = size(seen) > 0
    end function has_fixed_vector

    logical function is_contiguous(proc, i) result(yes)
        type(fad_proc_t), intent(in) :: proc
        integer, intent(in) :: i

        associate (d => proc%decls(i))
            yes = d%is_allocatable .or. d%is_contiguous
            if (yes .or. .not. allocated(d%dims)) return
            yes = len_trim(d%dims) > 0 .and. index(d%dims, ":") == 0 .and. &
                index(d%dims, "*") == 0
        end associate
    end function is_contiguous

    recursive subroutine lower_arguments(n, proc, args, names, is_owner)
        !! The arguments of a call. `names` has the keywords.
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        integer, allocatable, intent(out) :: args(:)
        character(len=:), allocatable, intent(out) :: names(:)
        logical, intent(in) :: is_owner
        integer :: i, actual

        allocate (args(size(children(n)) - 1))
        allocate (character(len=64) :: names(size(args)))
        names = ""
        actual = child(n, 2)
        do i = 1, size(args)
            if (node(actual)%kind == e_named) then
                names(i) = text_of_token(node(actual)%token)
                args(i) = lower_object(node(actual)%child, proc, is_owner)
            else
                args(i) = lower_object(actual, proc, is_owner)
            end if
            actual = node(actual)%next
        end do
    end subroutine lower_arguments

    recursive subroutine lower_bound_call(n, proc, line, out)
        !! object%name(...) as a call of the implementation. If only the running
        !! program knows the type of the object, the call stands in a SELECT TYPE
        !! with the one type that is possible.
        integer, intent(in) :: n, line
        type(fad_proc_t), intent(inout) :: proc
        integer, intent(out) :: out                    !! the value of a function
        type(binding_t) :: b
        type(fad_stmt_t) :: s, arm
        type(fad_decl_t) :: d
        character(len=:), allocatable :: names(:), implementation
        integer, allocatable :: args(:)
        integer :: receiver, ignored
        logical :: is_function

        b = find_binding(n)
        implementation = procedure_name(b%procedure)
        is_function = symbol(b%procedure)%kind == s_function
        receiver = lower_expr(b%receiver, proc)
        if (b%runtime_type == 0) then
            call lower_bound_arguments(n, b, receiver, proc, args, names)
            if (is_function) then
                out = proc%add_expr_call(implementation, args, names)
            else
                out = 0
                call add_call(line)
            end if
            return
        end if

        if (is_function) then
            d%name = first_free(proc, "fad_dispatch_result_")
            d%type_name = type_text(symbol(b%procedure)%type)
            ignored = proc%add_decl(d)
            arm%target = d%name
        end if
        s%kind = FAD_SELECT_TYPE
        s%value = receiver
        s%target = emit_expr(proc, receiver)
        if (node(b%receiver)%kind /= e_name) then
            d%name = first_free(proc, "fad_dispatch_receiver_")
            d%type_name = "class(*)"
            d%is_select_alias = .true.
            d%alias_target = s%target
            ignored = proc%add_decl(d)
            s%target = d%name
        end if
        ignored = proc%add_stmt(s)
        call lower_bound_arguments(n, b, proc%add_expr(expr_var(s%target)), proc, &
            args, names)
        call add_mark(FAD_TYPE_IS, name_of_symbol(b%runtime_type))
        if (is_function) then
            arm%kind = FAD_ASSIGN
            arm%value = proc%add_expr_call(implementation, args, names)
            ignored = proc%add_stmt(arm)
        else
            call add_call(0)
        end if
        call add_mark(FAD_CLASS_DEFAULT, "")
        if (is_function) then
            arm%value = proc%add_expr(expr_const("0.0d0"))
            ignored = proc%add_stmt(arm)
        end if
        call add_mark(FAD_END_SELECT, "")
        out = 0
        if (is_function) out = proc%add_expr(expr_var(arm%target))

    contains

        subroutine add_call(at)
            integer, intent(in) :: at
            type(fad_stmt_t) :: call
            integer :: added

            call%kind = FAD_CALL_STMT
            call%line = at
            call%target = implementation
            call%call_args = args
            call%call_arg_names = names
            added = proc%add_stmt(call)
        end subroutine add_call

        subroutine add_mark(kind, target)
            integer, intent(in) :: kind
            character(len=*), intent(in) :: target
            type(fad_stmt_t) :: mark
            integer :: added

            mark%kind = kind
            if (len(target) > 0) mark%target = target
            added = proc%add_stmt(mark)
        end subroutine add_mark

    end subroutine lower_bound_call

    recursive subroutine lower_bound_arguments(n, b, receiver, proc, args, names)
        !! The object is the first argument, or it has a name of its own. Then all
        !! arguments get names, in the order of the dummies.
        integer, intent(in) :: n, receiver
        type(binding_t), intent(in) :: b
        type(fad_proc_t), intent(inout) :: proc
        integer, allocatable, intent(out) :: args(:)
        character(len=:), allocatable, intent(out) :: names(:)
        integer, allocatable :: given(:), order(:), used(:)
        character(len=:), allocatable :: given_names(:)
        integer :: i, number, dummy

        call lower_arguments(n, proc, given, given_names, .false.)
        if (b%pass == 0) then
            args = given
            names = given_names
            return
        end if
        allocate (character(len=64) :: names(size(given) + 1))
        names = ""
        if (.not. b%has_named_pass) then
            args = [receiver, given]
            names(2:) = given_names
            return
        end if
        allocate (order(symbol(b%procedure)%arguments))
        order = 0
        order(b%pass) = receiver
        number = 0
        do i = 1, size(given)
            if (len_trim(given_names(i)) > 0) then
                do dummy = 1, size(order)
                    if (same_name(given_names(i), &
                        name_of_symbol(dummy_of(b%procedure, dummy)))) &
                        order(dummy) = given(i)
                end do
                cycle
            end if
            number = number + 1
            if (number == b%pass) number = number + 1
            order(number) = given(i)
        end do
        used = pack([(i, i=1, size(order))], order > 0)
        args = order(used)
        do i = 1, size(used)
            names(i) = name_of_symbol(dummy_of(b%procedure, used(i)))
        end do
    end subroutine lower_bound_arguments

    function first_free(proc, start) result(name)
        type(fad_proc_t), intent(in) :: proc
        character(len=*), intent(in) :: start
        character(len=:), allocatable :: name
        integer :: i

        i = 1
        name = start//itoa(i)
        do while (proc%decl_index(name) > 0)
            i = i + 1
            name = start//itoa(i)
        end do
    end function first_free

    subroutine lower_target(n, proc, s)
        !! What an assignment changes, as text.
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        type(fad_stmt_t), intent(inout) :: s
        type(fad_expr_t) :: e
        integer, allocatable :: args(:)
        integer :: i

        select case (node(n)%kind)
        case (e_name)
            s%target = name_text(n)
            return
        case (e_member)
            call check_component(n, .true., .false.)
            s%target = component_text(n, proc)
        case (e_element, e_arguments)
            if (component_of(n) > 0) &
                call check_component(component_of(n), .false., .false.)
            ! The element itself is no expression of the procedure: the later
            ! passes take every expression as something that is read.
            args = lower_subscripts(n, proc)
            s%target = object_text(node(n)%child, proc)//"("
            do i = 1, size(args)
                if (i > 1) s%target = s%target//", "
                s%target = s%target//emit_expr(proc, args(i))
            end do
            s%target = s%target//")"
        case (e_part)
            s%target = emit_expr(proc, lower_expr(n, proc))
        case default
            call refuse("unsupported assignment target at line "//itoa(line_of(n)))
        end select
        if (component_of(n) == 0) return
        call annotate_component(component_of(n), e)
        s%target_is_component_path = e%is_component_path
        s%target_component_is_allocatable = e%component_is_allocatable
        s%target_component_is_pointer = e%component_is_pointer
        s%target_component_is_target = e%component_is_target
        s%target_component_is_polymorphic = e%component_is_polymorphic
        s%target_component_is_global = e%component_is_global
        s%target_component_is_real = e%component_is_real
        s%target_component_rank = e%component_rank
        if (allocated(e%component_type_name)) &
            s%target_component_type_name = e%component_type_name
    end subroutine lower_target

    subroutine annotate_component(n, e)
        !! What later passes ask about the storage of a component.
        integer, intent(in) :: n
        type(fad_expr_t), intent(inout) :: e
        integer :: s, base

        s = node(n)%symbol
        if (s <= 0) return
        base = node(base_of(n))%symbol
        if (base > 0) then
            ! A name of SELECT TYPE is active as its selector is, whatever the
            ! component.
            if (symbol(base)%is_associated) return
        end if
        e%is_component_path = .true.
        e%component_is_allocatable = symbol(s)%is_allocatable
        e%component_is_pointer = symbol(s)%is_pointer
        e%component_is_polymorphic = is_polymorphic(symbol(s)%type)
        e%component_is_global = is_global(base)
        e%component_is_real = is_real_type(symbol(s)%type)
        e%component_rank = symbol(s)%rank
        e%component_type_name = type_text(symbol(s)%type)
        if (base > 0) e%component_is_target = symbol(base)%is_target
    end subroutine annotate_component

    function type_text(t) result(text)
        integer, intent(in) :: t
        character(len=:), allocatable :: text

        text = ""
        if (t <= 0) return
        select case (types(t)%base)
        case (b_integer)
            text = "integer"
        case (b_double)
            text = "real"
        case (b_complex)
            text = "complex"
        case (b_logical)
            text = "logical"
        case (b_character)
            text = "character"
        case (b_derived)
            text = "type("//name_of_symbol(types(t)%symbol)//")"
            if (types(t)%is_class) text = "class"//text(5:)
            return
        case default
            text = "class(*)"
            return
        end select
        if (types(t)%base == b_double .or. types(t)%base == b_complex) &
            text = text//"("//itoa(types(t)%kind)//")"
    end function type_text

    subroutine check_component(n, is_whole, is_owner)
        !! The slice of allocatable components that both sweeps can follow.
        integer, intent(in) :: n
        logical, intent(in) :: is_whole, is_owner
        integer :: s, base

        s = node(n)%symbol
        if (s <= 0) return
        if (.not. symbol(s)%is_allocatable) return
        if (is_polymorphic(symbol(s)%type)) return
        base = node(base_of(n))%symbol
        if (base > 0) then
            if (is_polymorphic(symbol(base)%type)) return
        end if
        if (.not. is_real_type(symbol(s)%type)) call refuse_component(n, &
            "only concrete REAL allocatable components are supported")
        if (base > 0) then
            if (symbol(base)%is_pointer) call refuse_component(n, &
                "pointer base storage identity is not tracked")
            if (symbol(base)%is_target) call refuse_component(n, &
                "TARGET alias storage identity is not tracked")
            if (is_global(base)) call refuse_component(n, &
                "global mutable component storage is not supported")
        end if
        if (symbol(s)%rank > 4) call refuse_component(n, &
            "allocatable component rank greater than four is not supported")
        if (symbol(s)%rank == 0) call check_owner_index(node(n)%child)
        if (is_whole .and. symbol(s)%rank > 0 .and. .not. is_owner) &
            call refuse_component(n, "whole allocatable component "// &
            "assignment/read is not supported; use one element")
    end subroutine check_component

    subroutine check_owner_index(n)
        !! Each element of an array of owners has a descriptor of its own.
        integer, intent(in) :: n

        if (node(n)%kind /= e_element) return
        if (node(node(n)%child)%kind /= e_name) call refuse_component(n, &
            "allocatable scalar component ownership requires a direct array element")
        if (size(children(n)) /= 2) call refuse_component(n, &
            "allocatable scalar component ownership requires one static component index")
        if (node(child(n, 2))%kind /= e_literal) call refuse_component(n, &
            "allocatable scalar component ownership requires a static component index")
    end subroutine check_owner_index

    subroutine check_associated(n)
        integer, intent(in) :: n

        if (.not. same_name(text_of_token(node(node(n)%child)%token), &
            "associated")) return
        if (.not. is_procedure_pointer(node(child(n, 2))%symbol)) return
        call refuse("unsupported procedure-pointer ASSOCIATED expression at line "// &
            itoa(line_of(n))//": use it only as a proved unary IF guard")
    end subroutine check_associated

    subroutine refuse_component(n, reason)
        integer, intent(in) :: n
        character(len=*), intent(in) :: reason

        call refuse("unsupported component path at line "//itoa(line_of(n))// &
            ": "//reason)
    end subroutine refuse_component

    subroutine refuse_section(n, reason)
        integer, intent(in) :: n
        character(len=*), intent(in) :: reason

        call refuse("unsupported array section at line "//itoa(line_of(n))// &
            ": "//reason)
    end subroutine refuse_section

    subroutine refuse_vector(n)
        integer, intent(in) :: n

        call refuse("unsupported vector subscript at line "//itoa(line_of(n))// &
            ": section storage identity is not tracked")
    end subroutine refuse_vector

end module fortad_lower_expressions
