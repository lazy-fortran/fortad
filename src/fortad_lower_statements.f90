module fortad_lower_statements
    !! Statements and declarations of a procedure as statements and declarations
    !! of the IR. What the IR cannot express is refused with its line.
    use comments, only: comment, comment_count
    use fortad_directive, only: lower_directive
    use fortad_emit, only: emit_expr
    use fortad_ir, only: fad_proc_t, fad_stmt_t, fad_decl_t, expr_const, expr_var, &
        expr_binop, FAD_ASSIGN, FAD_DO, FAD_END_DO, FAD_IF, FAD_ELSE, FAD_END_IF, &
        FAD_CALL_STMT, FAD_SELECT_TYPE, FAD_TYPE_IS, FAD_CLASS_IS, &
        FAD_CLASS_DEFAULT, FAD_END_SELECT, FAD_ALLOCATE, FAD_DEALLOCATE, &
        FAD_MOVE_ALLOC
    use fortad_lower_calls, only: called_name, passed_procedure, &
        is_procedure_pointer, is_bound_call, flow_t, flow_of_if, flow_of_call, &
        check_pointer_assignment, check_associated_guard
    use fortad_lower_expressions, only: lower_expr, lower_object, lower_target, &
        lower_arguments, lower_bound_call, alias, forget_aliases, type_text
    use fortad_lower_types, only: lower_status_t
    use fortad_syntax, only: refuse, line_of, text_of_token, text_of_tokens, &
        name_of_symbol, procedure_name, child, children, base_of, symbol_named, is_global, &
        is_real_type, is_polymorphic, is_unlimited, is_real8, itoa, same_name, &
        lowered, comment_line, comment_text, parent
    use fortran_tokens, only: token
    use rule_numbers, only: r_allocate_stmt, r_alloc_opt, r_assignment_stmt, &
        r_associate_construct, r_attr_spec, r_block, r_call_stmt, &
        r_continue_stmt, r_deallocate_stmt, r_dealloc_opt, r_do_construct, r_dummy_arg, &
        r_else_if_stmt, r_else_stmt, r_entity_decl, &
        r_execution_part, r_if_construct, r_if_stmt, &
        r_if_then_stmt, r_implicit_part, r_import_stmt, r_initialization, &
        r_kind_selector, r_loop_control, r_module, r_nullify_stmt, &
        r_pointer_assignment_stmt, r_prefix, r_prefix_spec, r_proc_decl, &
        r_proc_interface, r_procedure_declaration_stmt, r_return_stmt, &
        r_select_rank_case_stmt, r_select_rank_construct, &
        r_select_type_construct, r_specification_part, &
        r_type_declaration_stmt, r_type_guard_stmt, r_use_stmt, r_allocation, &
        r_allocate_object, r_module_nature
    use symbols, only: any_rank, s_function, symbol
    use tree, only: child_of_kind, e_arguments, e_element, e_intrinsic, e_literal, &
        e_member, e_name, node
    implicit none
    private

    public :: lower_procedure

    integer :: next_comment = 0                        !! the first one not yet read

contains

    subroutine lower_procedure(unit, proc)
        integer, intent(in) :: unit
        type(fad_proc_t), intent(inout) :: proc
        integer, allocatable :: parts(:)
        integer :: i

        call forget_aliases()
        call lower_header(unit, proc)
        do i = 1, comment_count
            if (comment(i)%behind >= node(unit)%token) exit
        end do
        next_comment = i
        parts = children(unit)
        do i = 2, size(parts)
            select case (node(parts(i))%kind)
            case (r_specification_part)
                call lower_declarations(parts(i), proc)
            case (r_execution_part)
                call lower_block(parts(i), proc, .true.)
            case default
                exit
            end select
        end do
        if (i <= size(parts)) call lower_directives(node(parts(i))%token, proc)
        call choose_real_suffix(proc)
        if (proc%is_function) call declare_result(unit, proc)
        call inherit_uses(unit, proc)
    end subroutine lower_procedure

    ! The header

    subroutine lower_header(unit, proc)
        integer, intent(in) :: unit
        type(fad_proc_t), intent(inout) :: proc
        integer, allocatable :: parts(:), words(:)
        integer :: s, i, n
        logical :: is_impure

        s = node(unit)%symbol
        proc%name = procedure_name(s)
        proc%is_function = symbol(s)%kind == s_function
        if (proc%is_function) then
            proc%result_name = proc%name
            if (symbol(s)%result > 0) &
                proc%result_name = name_of_symbol(symbol(s)%result)
        end if

        proc%is_pure = .false.
        is_impure = .false.
        parts = children(node(unit)%child)
        n = 0
        allocate (character(len=64) :: proc%params(count(node(parts)%kind == 0 .or. &
            node(parts)%kind == r_dummy_arg) - 1))
        do i = 1, size(parts)
            if (node(parts(i))%kind == r_prefix) then
                words = children(parts(i))
                is_impure = has_word(words, "impure")
                proc%is_pure = has_word(words, "pure")
                proc%is_elemental = has_word(words, "elemental")
            else if (node(parts(i))%kind == 0 .or. &
                    node(parts(i))%kind == r_dummy_arg) then
                if (n > 0) proc%params(n) = text_of_token(node(parts(i))%token)
                n = n + 1
            end if
        end do
        if (proc%is_elemental .and. .not. is_impure) proc%is_pure = .true.
    end subroutine lower_header

    logical function has_word(words, word) result(yes)
        integer, intent(in) :: words(:)
        character(len=*), intent(in) :: word
        integer :: i

        yes = .true.
        do i = 1, size(words)
            if (node(words(i))%kind /= r_prefix_spec) cycle
            if (same_name(text_of_token(node(words(i))%token), word)) return
        end do
        yes = .false.
    end function has_word

    subroutine choose_real_suffix(proc)
        !! The kind of the numbers that FortAD writes, from the first real
        !! declaration.
        type(fad_proc_t), intent(inout) :: proc
        character(len=:), allocatable :: kind
        integer :: i

        proc%real_suffix = "d0"
        do i = 1, proc%n_decls
            if (index(proc%decls(i)%type_name, "real") /= 1) cycle
            kind = proc%decls(i)%type_name(5:)
            select case (kind)
            case ("", "(4)")
                proc%real_suffix = "e0"
            case ("(8)", "(kind(1.0d0))", "(real64)")
            case default
                proc%real_suffix = "_"//kind(2:len(kind) - 1)
            end select
            return
        end do
    end subroutine choose_real_suffix

    subroutine declare_result(unit, proc)
        integer, intent(in) :: unit
        type(fad_proc_t), intent(inout) :: proc
        type(fad_decl_t) :: d
        integer, allocatable :: words(:)
        integer :: i, prefix

        i = proc%decl_index(proc%result_name)
        if (i > 0) then
            proc%decls(i)%is_result = .true.
            return
        end if
        d%name = proc%result_name
        d%is_result = .true.
        d%type_name = type_text(symbol(node(unit)%symbol)%type)
        prefix = child_of_kind(node(unit)%child, r_prefix)
        if (prefix > 0) then
            words = children(prefix)
            do i = 1, size(words)
                if (node(words(i))%kind /= r_prefix_spec) &
                    d%type_name = declared_type(words(i))
            end do
        end if
        i = proc%add_decl(d)
    end subroutine declare_result

    ! Declarations

    subroutine lower_declarations(part, proc)
        integer, intent(in) :: part
        type(fad_proc_t), intent(inout) :: proc
        integer :: n

        n = node(part)%child
        do while (n > 0)
            select case (node(n)%kind)
            case (r_use_stmt)
                call add_use(n, proc)
            case (r_type_declaration_stmt)
                call lower_declaration(n, proc)
            case (r_procedure_declaration_stmt)
                call lower_procedure_dummies(n, proc)
            case (r_import_stmt, r_implicit_part)
            case default
                call refuse_statement(n)
            end select
            n = node(n)%next
        end do
    end subroutine lower_declarations

    subroutine lower_declaration(n, proc)
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        type(fad_decl_t) :: d, empty
        character(len=:), allocatable :: type_name
        integer, allocatable :: parts(:)
        integer :: i, s, start, ignored

        parts = children(n)
        type_name = declared_type(parts(1))
        do i = 2, size(parts)
            if (node(parts(i))%kind /= r_entity_decl) cycle
            s = declared_symbol(parts(i), proc_scope(n))
            if (symbol(s)%is_pointer) call refuse_alias(s, n, &
                "pointer association storage identity is not tracked")
            if (symbol(s)%is_target .and. .not. symbol(s)%is_located) &
                call refuse_alias(s, n, &
                "TARGET alias storage identity is not tracked")
            d = empty
            d%name = text_of_token(node(parts(i))%token)
            d%type_name = type_name
            d%line = line_of(n)
            d%intent = symbol(s)%intent
            d%is_value = symbol(s)%is_value
            d%is_optional = symbol(s)%is_optional
            d%is_array = symbol(s)%rank /= 0
            d%is_contiguous = symbol(s)%is_contiguous
            d%is_allocatable = symbol(s)%is_allocatable
            d%is_polymorphic = is_polymorphic(symbol(s)%type)
            d%is_unlimited_polymorphic = is_unlimited(symbol(s)%type)
            if (d%is_array) d%dims = dimensions(symbol(s)%bounds)
            start = child_of_kind(parts(i), r_initialization)
            d%is_parameter = is_parameter(parts)
            if (d%is_parameter) d%initializer = &
                text_of_tokens(node(start)%token + 1, node(start)%behind)
            ignored = proc%add_decl(d)
        end do
    end subroutine lower_declaration

    integer function proc_scope(n) result(inside)
        !! The scope that the declarations of a procedure belong to.
        integer, intent(in) :: n

        inside = symbol(node(parent(parent(n)))%symbol)%inner
    end function proc_scope

    integer function declared_symbol(n, inside) result(s)
        integer, intent(in) :: n, inside

        s = symbol_named(token(node(n)%token)%value, inside)
    end function declared_symbol

    logical function is_parameter(parts) result(yes)
        integer, intent(in) :: parts(:)
        integer :: i

        yes = .true.
        do i = 1, size(parts)
            if (node(parts(i))%kind /= r_attr_spec) cycle
            if (same_name(text_of_token(node(parts(i))%token), "parameter")) return
        end do
        yes = .false.
    end function is_parameter

    function declared_type(n) result(text)
        !! A type as real(8), real(dp) or class(base_t).
        integer, intent(in) :: n
        character(len=:), allocatable :: text
        integer :: kind

        text = lowered(text_of_tokens(node(n)%token, node(n)%behind))
        kind = child_of_kind(n, r_kind_selector)
        if (kind == 0) return
        text = text_of_tokens(node(kind)%token + 1, node(kind)%behind - 1)
        if (index(lowered(text), "kind=") == 1) text = text(6:)
        text = lowered(text_of_token(node(n)%token))//"("//text//")"
    end function declared_type

    function dimensions(bounds) result(text)
        integer, intent(in) :: bounds
        character(len=:), allocatable :: text

        text = text_of_tokens(node(bounds)%token, node(bounds)%behind)
    end function dimensions

    subroutine refuse_alias(s, n, reason)
        integer, intent(in) :: s, n
        character(len=*), intent(in) :: reason

        call refuse("unsupported aliasing declaration '"//name_of_symbol(s)// &
            "' at line "//itoa(line_of(n))//": "//reason)
    end subroutine refuse_alias

    subroutine lower_procedure_dummies(n, proc)
        !! The calls of a procedure pointer name its target, so it needs no
        !! declaration.
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        type(fad_decl_t) :: d
        integer, allocatable :: parts(:)
        integer :: i, interface, ignored

        parts = children(n)
        interface = child_of_kind(n, r_proc_interface)
        d%type_name = "procedure()"
        if (interface > 0) d%type_name = "procedure("// &
            text_of_tokens(node(interface)%token, node(interface)%behind)//")"
        do i = 1, size(parts)
            if (node(parts(i))%kind /= r_proc_decl) cycle
            if (is_procedure_pointer(declared_symbol(parts(i), proc_scope(n)))) cycle
            d%name = text_of_token(node(parts(i))%token)
            d%line = line_of(n)
            d%is_optional = &
                symbol(declared_symbol(parts(i), proc_scope(n)))%is_optional
            ignored = proc%add_decl(d)
        end do
    end subroutine lower_procedure_dummies

    subroutine inherit_uses(unit, proc)
        !! A module's USE holds in its procedures.
        integer, intent(in) :: unit
        type(fad_proc_t), intent(inout) :: proc
        integer :: at, part, n

        at = parent(unit)
        do while (at > 0)
            if (node(at)%kind == r_module) exit
            at = parent(at)
        end do
        if (at == 0) return
        part = child_of_kind(at, r_specification_part)
        if (part == 0) return
        n = node(part)%child
        do while (n > 0)
            if (node(n)%kind == r_use_stmt) call add_use(n, proc)
            n = node(n)%next
        end do
    end subroutine inherit_uses

    subroutine add_use(n, proc)
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        character(len=:), allocatable :: text, item, uses(:)
        integer, allocatable :: parts(:)
        integer :: i, name

        parts = children(n)
        text = "use"
        name = 1
        if (node(parts(1))%kind == r_module_nature) then
            name = 2
            text = text//", "//text_of_token(node(parts(1))%token)
        end if
        text = text//" :: "//text_of_token(node(parts(name))%token)
        do i = name + 1, size(parts)
            item = text_of_tokens(node(parts(i))%token, node(parts(i))%behind)
            if (index(item, "=>") > 0) item = item(:index(item, "=>") - 1)// &
                " => "//item(index(item, "=>") + 2:)
            text = text//", "
            if (i == name + 1 .and. has_only(node(parts(name))%token)) &
                text = text//"only: "
            text = text//item
        end do
        if (size(parts) == name) then
            if (has_only(node(parts(name))%token)) text = text//", only:"
        end if

        i = max(256, len(text))
        if (allocated(proc%uses)) i = max(i, len(proc%uses))
        allocate (character(len=i) :: uses(proc%n_uses + 1))
        do i = 1, proc%n_uses
            uses(i) = proc%uses(i)
        end do
        proc%n_uses = proc%n_uses + 1
        uses(proc%n_uses) = text
        call move_alloc(uses, proc%uses)
    end subroutine add_use

    logical function has_only(name) result(yes)
        !! Whether ", only" stands behind the name of the module.
        integer, intent(in) :: name

        yes = .false.
        if (text_of_token(name + 1) == ",") yes = &
            same_name(text_of_token(name + 2), "only") .and. &
            text_of_token(name + 3) == ":"
    end function has_only

    ! Statements

    recursive subroutine lower_block(block, proc, is_outer)
        !! `is_outer`: a RETURN at the end of it is the end of the procedure.
        integer, intent(in) :: block
        type(fad_proc_t), intent(inout) :: proc
        logical, intent(in) :: is_outer
        integer :: n

        n = node(block)%child
        do while (n > 0)
            call lower_directives(node(n)%token, proc)
            if (node(n)%kind == r_return_stmt) then
                if (node(n)%child > 0) call refuse("unsupported alternate RETURN "// &
                    "at line "//itoa(line_of(n)))
                if (.not. is_outer .or. node(n)%next > 0) call refuse( &
                    "unsupported non-terminal RETURN at line "//itoa(line_of(n))// &
                    ": control flow changes the active path")
            else
                call lower_statement(n, proc, is_outer)
            end if
            n = node(n)%next
        end do
    end subroutine lower_block

    subroutine lower_directives(behind, proc)
        !! The directives in front of this token that are not yet lowered.
        integer, intent(in) :: behind
        type(fad_proc_t), intent(inout) :: proc
        type(lower_status_t) :: status
        character(len=:), allocatable :: text

        do while (next_comment <= comment_count)
            if (comment(next_comment)%behind >= behind) return
            text = comment_text(next_comment)
            if (len(text) > 5) then
                select case (lowered(text(:5)))
                case ("!$omp", "!$acc", "!$fad")
                    call lower_directive(text, comment_line(next_comment), proc, &
                        status)
                    if (.not. status%ok) call refuse(status%message)
                end select
            end if
            next_comment = next_comment + 1
        end do
    end subroutine lower_directives

    recursive subroutine lower_statement(n, proc, is_outer)
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        logical, intent(in) :: is_outer
        type(flow_t) :: flow

        select case (node(n)%kind)
        case (r_assignment_stmt)
            call lower_assignment(n, proc)
        case (r_if_construct)
            call lower_if(n, proc)
        case (r_if_stmt)
            flow = flow_of_if(n)
            call open_if(node(n)%child, line_of(n), proc)
            call lower_if_statement(child(n, 2), proc)
            call add_mark(FAD_END_IF, proc)
        case (r_do_construct)
            call lower_do(n, proc)
        case (r_call_stmt)
            call lower_call(n, proc)
        case (r_allocate_stmt)
            call lower_allocate(n, proc)
        case (r_deallocate_stmt)
            call lower_deallocate(n, proc)
        case (r_select_type_construct)
            call lower_select_type(n, proc)
        case (r_select_rank_construct)
            call lower_select_rank(n, proc, is_outer)
        case (r_associate_construct)
            call lower_associate(n, proc)
        case (r_pointer_assignment_stmt, r_nullify_stmt)
            call check_pointer_assignment(n)
        case (r_continue_stmt)
        case default
            call refuse_statement(n)
        end select
    end subroutine lower_statement

    subroutine refuse_statement(n)
        integer, intent(in) :: n

        call refuse("unsupported statement at line "//itoa(line_of(n)))
    end subroutine refuse_statement

    subroutine add_mark(kind, proc)
        integer, intent(in) :: kind
        type(fad_proc_t), intent(inout) :: proc
        type(fad_stmt_t) :: s
        integer :: ignored

        s%kind = kind
        ignored = proc%add_stmt(s)
    end subroutine add_mark

    subroutine lower_assignment(n, proc)
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        type(fad_stmt_t) :: s
        type(flow_t) :: flow
        integer :: target, value, ignored

        target = node(n)%child
        value = child(n, 2)
        if (node(n)%symbol > 0) call refuse("unsupported defined assignment at "// &
            "line "//itoa(line_of(n)))
        flow = flow_of_call(value)
        if (flow%pointer > 0) then
            call lower_flow_call(n, value, flow, proc)
            return
        end if
        s%kind = FAD_ASSIGN
        s%line = line_of(n)
        call lower_target(target, proc, s)
        if (node(target)%kind == e_name) then
            if (symbol(node(target)%symbol)%is_allocatable) then
                call check_reallocation(node(target)%symbol)
                s%is_automatic_reallocation = .true.
            end if
        end if
        if (s%target_component_is_allocatable .and. s%target_component_is_real &
            .and. .not. s%target_component_is_polymorphic .and. &
            s%target_component_rank == 0) s%is_automatic_reallocation = .true.
        s%value = lower_expr(value, proc)
        ignored = proc%add_stmt(s)
    end subroutine lower_assignment

    subroutine check_reallocation(s)
        !! Both sweeps repeat the assignment, and that makes the descriptor again.
        integer, intent(in) :: s
        character(len=:), allocatable :: reason

        if (is_global(s)) then
            reason = "global mutable ownership requires an explicit derivative rule"
        else if (is_polymorphic(symbol(s)%type)) then
            reason = "polymorphic ownership requires dynamic-type replay"
        else if (symbol(s)%rank > 2) then
            reason = "only concrete scalar through rank-two owners are supported"
        else
            return
        end if
        call refuse("unsupported automatic reallocation for '"// &
            name_of_symbol(s)//"': "//reason)
    end subroutine check_reallocation

    ! IF

    recursive subroutine lower_if(n, proc)
        !! ELSE IF becomes an IF in the ELSE of the one before it.
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        type(flow_t) :: flow
        integer, allocatable :: parts(:)
        integer :: i, open

        flow = flow_of_if(n)
        if (flow%pointer > 0) then
            call lower_flow_branch(n, flow, proc)
            return
        end if
        parts = children(n)
        open = 0
        do i = 1, size(parts)
            call lower_directives(node(parts(i))%token, proc)
            select case (node(parts(i))%kind)
            case (r_if_then_stmt)
                call open_if(node(parts(i))%child, line_of(parts(i)), proc)
                open = open + 1
            case (r_else_if_stmt)
                call add_mark(FAD_ELSE, proc)
                call open_if(node(parts(i))%child, line_of(parts(i)), proc)
                open = open + 1
            case (r_else_stmt)
                call add_mark(FAD_ELSE, proc)
            case (r_block)
                call lower_block(parts(i), proc, .false.)
            end select
        end do
        do i = 1, open
            call add_mark(FAD_END_IF, proc)
        end do
    end subroutine lower_if

    recursive subroutine lower_if_statement(n, proc)
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc

        if (node(n)%kind == r_return_stmt) call refuse("unsupported non-terminal "// &
            "RETURN at line "//itoa(line_of(n))//": control flow changes the "// &
            "active path")
        call lower_statement(n, proc, .false.)
    end subroutine lower_if_statement

    subroutine open_if(condition, line, proc)
        integer, intent(in) :: condition, line
        type(fad_proc_t), intent(inout) :: proc
        type(fad_stmt_t) :: s
        integer :: ignored

        s%kind = FAD_IF
        s%line = line
        if (is_pointer_guard(condition)) then
            call check_associated_guard(condition)
            s%value = proc%add_expr(expr_const(".true."))
        else
            s%value = lower_expr(condition, proc)
        end if
        ignored = proc%add_stmt(s)
    end subroutine open_if

    logical function is_pointer_guard(n) result(yes)
        !! associated(p) of a procedure pointer.
        integer, intent(in) :: n

        yes = .false.
        if (node(n)%kind /= e_intrinsic) return
        if (.not. same_name(text_of_token(node(node(n)%child)%token), &
            "associated")) return
        yes = is_procedure_pointer(node(child(n, 2))%symbol)
    end function is_pointer_guard

    ! A procedure pointer that an IF chooses becomes a number, and each of its
    ! calls an IF between two direct calls.

    subroutine lower_flow_branch(n, flow, proc)
        integer, intent(in) :: n
        type(flow_t), intent(in) :: flow
        type(fad_proc_t), intent(inout) :: proc
        integer :: ignored

        ignored = proc%add_decl_fields(tag_name(flow), "integer", 0, .false., &
            .false., .false., .false., "")
        call open_if(node(node(n)%child)%child, line_of(n), proc)
        call set_tag(1)
        call add_mark(FAD_ELSE, proc)
        call set_tag(2)
        call add_mark(FAD_END_IF, proc)

    contains

        subroutine set_tag(value)
            integer, intent(in) :: value
            type(fad_stmt_t) :: s
            integer :: added

            s%kind = FAD_ASSIGN
            s%line = line_of(n)
            s%target = tag_name(flow)
            s%value = proc%add_expr(expr_const(itoa(value)))
            added = proc%add_stmt(s)
        end subroutine set_tag

    end subroutine lower_flow_branch

    function tag_name(flow) result(name)
        type(flow_t), intent(in) :: flow
        character(len=:), allocatable :: name

        name = "fad_callback_"//name_of_symbol(flow%pointer)//"_tag"
    end function tag_name

    subroutine lower_flow_call(n, call, flow, proc)
        !! `n` is the CALL or the assignment with the call as its whole value.
        integer, intent(in) :: n, call
        type(flow_t), intent(in) :: flow
        type(fad_proc_t), intent(inout) :: proc
        type(fad_stmt_t) :: s, branch
        integer :: arm, ignored

        branch%kind = FAD_IF
        branch%line = line_of(n)
        branch%value = proc%add_expr(expr_binop("==", &
            proc%add_expr(expr_var(tag_name(flow))), proc%add_expr(expr_const("1"))))
        s%line = line_of(n)
        call lower_arguments(call, proc, s%call_args, s%call_arg_names, .false.)
        if (node(n)%kind == r_assignment_stmt) then
            call lower_target(node(n)%child, proc, s)
        else
            s%kind = FAD_CALL_STMT
        end if
        ignored = proc%add_stmt(branch)
        do arm = 1, 2
            if (arm == 2) call add_mark(FAD_ELSE, proc)
            if (node(n)%kind == r_assignment_stmt) then
                call assign_call(s, procedure_name(flow%target(arm)), proc)
            else
                s%target = procedure_name(flow%target(arm))
                ignored = proc%add_stmt(s)
            end if
        end do
        call add_mark(FAD_END_IF, proc)
    end subroutine lower_flow_call

    subroutine assign_call(call, name, proc)
        type(fad_stmt_t), intent(in) :: call
        character(len=*), intent(in) :: name
        type(fad_proc_t), intent(inout) :: proc
        type(fad_stmt_t) :: s
        integer :: ignored

        s%kind = FAD_ASSIGN
        s%line = call%line
        s%target = call%target
        s%value = proc%add_expr_call(name, call%call_args, call%call_arg_names)
        ignored = proc%add_stmt(s)
    end subroutine assign_call

    ! DO and CALL

    recursive subroutine lower_do(n, proc)
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        type(fad_stmt_t) :: s
        integer, allocatable :: parts(:), control(:)
        integer :: i, ignored

        parts = children(n)
        control = children(child_of_kind(parts(1), r_loop_control))
        if (size(control) < 3) call refuse_statement(n)
        if (node(control(1))%kind /= e_name) call refuse_statement(n)
        s%kind = FAD_DO
        s%target = text_of_token(node(control(1))%token)
        s%lo = lower_expr(control(2), proc)
        s%hi = lower_expr(control(3), proc)
        if (size(control) > 3) s%step = lower_expr(control(4), proc)
        ignored = proc%add_stmt(s)
        do i = 2, size(parts)
            if (node(parts(i))%kind == r_block) then
                call lower_block(parts(i), proc, .false.)
            else
                call lower_directives(node(parts(i))%token, proc)
            end if
        end do
        call add_mark(FAD_END_DO, proc)
    end subroutine lower_do

    subroutine lower_call(n, proc)
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        type(fad_stmt_t) :: s
        type(flow_t) :: flow
        integer :: call, ignored
        logical :: is_move

        call = node(n)%child
        flow = flow_of_call(call)
        if (flow%pointer > 0) then
            call lower_flow_call(n, call, flow, proc)
            return
        end if
        if (is_bound_call(call)) then
            call lower_bound_call(call, proc, line_of(n), ignored)
            return
        end if
        s%line = line_of(n)
        is_move = node(call)%kind == e_intrinsic .and. size(children(call)) == 3
        if (is_move) is_move = same_name( &
            text_of_token(node(node(call)%child)%token), "move_alloc")
        call lower_arguments(call, proc, s%call_args, s%call_arg_names, is_move)
        if (is_move) then
            s%kind = FAD_MOVE_ALLOC
            s%allocation_target_component = &
                any(proc%exprs(s%call_args)%is_component_path)
        else
            s%kind = FAD_CALL_STMT
            s%target = called_name(call)
            call passed_procedure(call, s%callback_formal, s%callback_target)
        end if
        ignored = proc%add_stmt(s)
    end subroutine lower_call

    ! Allocation

    subroutine lower_allocate(n, proc)
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        type(fad_stmt_t) :: s
        integer, allocatable :: parts(:), shape(:)
        integer :: i, object, ignored
        character(len=:), allocatable :: option

        s%kind = FAD_ALLOCATE
        s%line = line_of(n)
        parts = children(n)
        call check_allocation_options(n, parts, r_alloc_opt)
        if (node(parts(1))%kind /= r_allocation) call refuse_allocation(n, "TYPE-spec")
        if (count(node(parts)%kind == r_allocation) /= 1) &
            call refuse_allocation(n, "multiple allocation objects")

        object = node(parts(1))%child
        allocate (shape(0))
        if (node(object)%kind == e_arguments) then
            shape = children(object)
            object = shape(1)
            shape = shape(2:)
        end if
        call check_owner(n, object, proc)
        s%allocation_args = [lower_object(object, proc, .true.)]
        do i = 1, size(shape)
            s%allocation_args = [s%allocation_args, lower_expr(shape(i), proc)]
        end do
        if (node(object)%kind == e_member) then
            s%allocation_target_component = .true.
            s%allocation_target_polymorphic = &
                is_polymorphic(symbol(node(object)%symbol)%type)
            s%allocation_target_unlimited_polymorphic = &
                is_unlimited(symbol(node(object)%symbol)%type)
        end if
        do i = 2, size(parts)
            option = lowered(text_of_token(node(parts(i))%token))
            if (option == "source") then
                s%allocation_source = lower_expr(node(parts(i))%child, proc)
            else
                s%allocation_mold = lower_expr(node(parts(i))%child, proc)
            end if
        end do
        ignored = proc%add_stmt(s)
    end subroutine lower_allocate

    subroutine lower_deallocate(n, proc)
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        type(fad_stmt_t) :: s
        integer, allocatable :: parts(:)
        integer :: object, ignored

        s%kind = FAD_DEALLOCATE
        s%line = line_of(n)
        parts = children(n)
        call check_allocation_options(n, parts, r_dealloc_opt)
        if (size(parts) /= 1) call refuse_allocation(n, "multiple deallocation objects")
        object = parts(1)
        if (node(object)%kind == r_allocate_object) object = node(object)%child
        call check_owner(n, object, proc)
        s%allocation_args = [lower_object(object, proc, .true.)]
        s%allocation_target_component = node(object)%kind == e_member
        ignored = proc%add_stmt(s)
    end subroutine lower_deallocate

    subroutine check_allocation_options(n, parts, kind)
        integer, intent(in) :: n, parts(:), kind
        integer :: i
        character(len=:), allocatable :: option

        do i = 1, size(parts)
            if (node(parts(i))%kind /= kind) cycle
            option = lowered(text_of_token(node(parts(i))%token))
            if (option == "source" .or. option == "mold") cycle
            call refuse_allocation(n, "STAT=/ERRMSG=")
        end do
    end subroutine check_allocation_options

    subroutine check_owner(n, object, proc)
        !! The name or component whose storage begins or ends.
        integer, intent(in) :: n, object
        type(fad_proc_t), intent(inout) :: proc
        integer :: s
        logical :: is_owner

        s = node(object)%symbol
        is_owner = .false.
        if (s > 0) is_owner = symbol(s)%is_allocatable
        if (.not. is_owner) call refuse_allocation(n, "non-allocatable target "// &
            emit_expr(proc, lower_object(object, proc, .true.)))
        if (is_global(node(base_of(object))%symbol)) &
            call refuse_allocation(n, "global mutable ownership")
    end subroutine check_owner

    subroutine refuse_allocation(n, construct)
        integer, intent(in) :: n
        character(len=*), intent(in) :: construct

        call refuse("unsupported allocation lifetime form '"//construct// &
            "' at line "//itoa(line_of(n))//": ownership side effects are not "// &
            "represented")
    end subroutine refuse_allocation

    ! SELECT and ASSOCIATE

    recursive subroutine lower_select_type(n, proc)
        !! The derivative follows the same arm as the original.
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        type(fad_stmt_t) :: s
        type(fad_decl_t) :: d
        integer, allocatable :: parts(:), header(:)
        integer :: i, selector, default, ignored

        parts = children(n)
        header = children(parts(1))
        selector = header(size(header))
        if (node(selector)%kind /= e_name .and. size(header) == 1) &
            selector = node(selector)%child
        s%kind = FAD_SELECT_TYPE
        s%value = lower_expr(selector_value(selector), proc)
        s%target = text_of_token(node(header(1))%token)
        if (size(header) == 1) s%target = emit_expr(proc, s%value)
        if (proc%decl_index(s%target) == 0) then
            d%name = s%target
            d%type_name = "class(*)"
            d%is_select_alias = .true.
            d%alias_target = emit_expr(proc, s%value)
            ignored = proc%add_decl(d)
        end if
        ignored = proc%add_stmt(s)

        default = 0
        do i = 2, size(parts) - 1
            if (node(parts(i))%kind /= r_type_guard_stmt) cycle
            if (node(parts(i))%child == 0) then
                default = parts(i + 1)
                cycle
            end if
            call add_guard(parts(i), proc)
            call lower_block(parts(i + 1), proc, .false.)
        end do
        if (default > 0) then
            call add_mark(FAD_CLASS_DEFAULT, proc)
            call lower_block(default, proc, .false.)
        end if
        call add_mark(FAD_END_SELECT, proc)
    end subroutine lower_select_type

    integer function selector_value(n) result(value)
        !! The expression in a selector.
        integer, intent(in) :: n

        value = n
        if (node(n)%kind < e_name) value = node(n)%child
    end function selector_value

    subroutine add_guard(n, proc)
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        type(fad_stmt_t) :: s
        integer :: ignored, t

        t = symbol(node(n)%symbol)%type
        s%target = type_text(t)
        if (index(s%target, "(") == 0 .or. index(s%target, "real") == 1) &
            call refuse("select type guard at line "//itoa(line_of(n))// &
            " has an unsupported type name")
        s%target = text_of_token(node(node(n)%child)%token)
        s%kind = FAD_TYPE_IS
        if (is_polymorphic(t)) s%kind = FAD_CLASS_IS
        ignored = proc%add_stmt(s)
    end subroutine add_guard

    recursive subroutine lower_select_rank(n, proc, is_outer)
        !! One arm, RANK (1): the derivative gets an ordinary array of this rank.
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        logical, intent(in) :: is_outer
        integer, allocatable :: parts(:), header(:)
        integer :: selector, s, arm, i

        parts = children(n)
        header = children(parts(1))
        selector = selector_value(header(size(header)))
        if (count(node(parts)%kind == r_select_rank_case_stmt) /= 1) &
            call refuse_rank(n, "exactly one explicit RANK (1) arm is required")
        arm = 2
        if (size(header) > 1 .or. node(selector)%kind /= e_name) call refuse_rank(n, &
            "selector aliases and expressions are not differentiated")
        i = node(parts(arm))%child
        if (i == 0) then
            if (same_name(text_of_token(node(parts(arm))%token + 1), "default")) &
                call refuse_rank(n, "exactly one explicit RANK (1) arm is required")
            call refuse_rank(n, "RANK (*) or assumed-size dispatch is unsupported")
        end if
        if (node(i)%kind /= e_literal) call refuse_rank(n, &
            "RANK (*) or assumed-size dispatch is unsupported")
        if (text_of_token(node(i)%token) /= "1") &
            call refuse_rank(n, "only rank-one dispatch is supported")
        s = node(selector)%symbol
        if (symbol(s)%is_allocatable) &
            call refuse_rank(n, "allocatable selector lifetime is not tracked")
        if (.not. is_real8(symbol(s)%type, 0) .or. symbol(s)%rank /= any_rank) &
            call refuse_rank(n, "only real(8) assumed-rank selectors are supported")
        proc%decls(proc%decl_index(name_of_symbol(s)))%dims = ":"
        if (size(parts) > arm) call lower_block(parts(arm + 1), proc, is_outer)
    end subroutine lower_select_rank

    subroutine refuse_rank(n, reason)
        integer, intent(in) :: n
        character(len=*), intent(in) :: reason

        call refuse("unsupported SELECT RANK at line "//itoa(line_of(n))//": "// &
            reason)
    end subroutine refuse_rank

    recursive subroutine lower_associate(n, proc)
        !! The names stand for real scalars, so each use can name the scalar.
        integer, intent(in) :: n
        type(fad_proc_t), intent(inout) :: proc
        integer, allocatable :: parts(:), pairs(:)
        integer :: i, selector

        parts = children(n)
        pairs = children(parts(1))
        do i = 1, size(pairs)
            selector = selector_value(child(pairs(i), 2))
            call check_selector(n, selector)
            call alias(node(pairs(i))%symbol, &
                emit_expr(proc, lower_expr(selector, proc)))
        end do
        do i = 2, size(parts)
            if (node(parts(i))%kind == r_block) &
                call lower_block(parts(i), proc, .false.)
        end do
    end subroutine lower_associate

    subroutine check_selector(n, selector)
        integer, intent(in) :: n, selector
        integer :: s

        if (node(selector)%kind /= e_name .and. node(selector)%kind /= e_member &
            .and. node(selector)%kind /= e_element) call refuse_selector( &
            "selector is not a resolved storage designator")
        s = node(selector)%symbol
        if (node(selector)%kind == e_name) then
            if (symbol(s)%is_allocatable) call refuse_selector( &
                "allocatable selector lifetime is not tracked")
            if (is_polymorphic(symbol(s)%type)) call refuse_selector( &
                "polymorphic selector dynamic type is not tracked")
            if (is_global(s)) call refuse_selector( &
                "global mutable selector state is not differentiated")
        end if
        if (node(selector)%kind /= e_name .or. node(selector)%rank /= 0) &
            call refuse_selector("only scalar selectors are supported in this slice")
        if (.not. is_real_type(node(selector)%type)) call refuse_selector( &
            "only real scalar selectors are supported in this slice")

    contains

        subroutine refuse_selector(reason)
            character(len=*), intent(in) :: reason

            call refuse("unsupported ASSOCIATE at line "//itoa(line_of(n))//": "// &
                reason)
        end subroutine refuse_selector

    end subroutine check_selector

end module fortad_lower_statements
