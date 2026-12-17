module fortad
    !! fortad's public API.
    !!
    !! One call differentiates Fortran source and returns Fortran source:
    !!
    !! ```fortran
    !! use fortad, only: fad_jvp, fad_result_t
    !!
    !! res = fad_jvp(source, independents=["x", "y"])
    !! if (res%ok) write (unit, '(a)') res%code
    !! ```
    !!
    !! Nothing else is required: no annotations in the primal, no plugin, no
    !! build-system change. The returned text is standard Fortran.
    use fortad_ir, only: fad_proc_t, fad_stmt_t, fad_decl_t, FAD_CALL_STMT, &
        FAD_INTENT_IN, FAD_INTENT_OUT, FAD_INTENT_INOUT, FAD_INTENT_NONE, &
        FAD_INDEX, FAD_ASSIGN, &
        expr_var, copy_decl, fad_copy_stmt, fad_base_name
    use fortad_directive, only: drop_directives
    use fortad_lower, only: lower_source, lower_status_t
    use fortad_forward, only: differentiate_forward, forward_spec_t, &
        forward_status_t
    use fortad_reverse, only: differentiate_reverse, reverse_spec_t, &
        reverse_status_t
    use fortad_taylor_gen, only: differentiate_taylor, taylor_spec_t, &
        taylor_status_t
    use fortad_emit, only: emit_proc_into, emit_module_into, emit_expr
    use fortad_dce, only: eliminate_dead_stores, fold_zero_accumulations, &
        eliminate_dead_arrays, eliminate_dead_loops
    use fortad_opt, only: optimise
    use fortad_registry, only: fad_add_rule, fad_add_call_rule, &
        fad_clear_rules, call_rule_has_intents, call_rule_n_args, &
        call_rule_intent
    use fortad_linalg_rules, only: fad_register_blas_lapack_rules
    use fortad_sparse, only: sparsity_t, colour_columns, seed_matrix, &
        recover_entries, star_colour_columns, &
        recover_symmetric
    use fortad_pattern, only: pattern_from_proc
    use fortad_revolve, only: revolve_t, revolve_action_t, revolve_schedule, &
        REV_ADVANCE, REV_TAKESHOT, REV_RESTORE, REV_TURN
    use fortad_taylor, only: tay_const, tay_var, tay_add, tay_sub, tay_scale, &
        tay_mul, tay_div, tay_exp, tay_log, tay_sqrt, &
        tay_sin_cos, tay_pow_int, tay_derivative
    ! Re-export the compiler-facing facts needed by bounded modern-Fortran
    ! transformers.  These are FortFront queries; FortAD does not rescan the
    ! source or infer duplicate semantic metadata.
    use fortfront_compiler, only: compiler_frontend_options_t, &
        compiler_frontend_result_t, compile_frontend_from_string, &
        INPUT_MODE_STANDARD, get_node_type_at, declaration_query_t, &
        query_declaration, array_bounds_query_t, query_array_bounds, &
        storage_query_t, query_storage
    use fortfront_compiler, only: control_statement_query_t, &
        query_control_statement, CONTROL_SELECT_TYPE, CONTROL_TYPE_GUARD, &
        CONTROL_SELECT_RANK, CONTROL_RANK_BLOCK
    implicit none
    private

    public :: fad_jvp, fad_vjp, fad_hvp, fad_taylor, fad_roundtrip, &
        fad_result_t, &
        fad_version, fad_add_rule, fad_add_call_rule, fad_clear_rules, &
        fad_register_blas_lapack_rules
    public :: sparsity_t, colour_columns, seed_matrix, recover_entries
    public :: star_colour_columns, recover_symmetric
    public :: fad_static_pattern
    public :: revolve_t, revolve_action_t, revolve_schedule
    public :: REV_ADVANCE, REV_TAKESHOT, REV_RESTORE, REV_TURN
    public :: tay_const, tay_var, tay_add, tay_sub, tay_scale, tay_mul, tay_div
    public :: tay_exp, tay_log, tay_sqrt, tay_sin_cos, tay_pow_int, tay_derivative
    public :: compiler_frontend_options_t, compiler_frontend_result_t, &
        compile_frontend_from_string, INPUT_MODE_STANDARD, get_node_type_at, &
        declaration_query_t, query_declaration, array_bounds_query_t, &
        query_array_bounds, storage_query_t, query_storage, &
        control_statement_query_t, query_control_statement, &
        CONTROL_SELECT_TYPE, CONTROL_TYPE_GUARD, CONTROL_SELECT_RANK, &
        CONTROL_RANK_BLOCK

    character(len=*), parameter :: FORTAD_VERSION = "0.1.0"

    type :: fad_result_t
        !! The outcome of a differentiation.
        logical :: ok = .false.
        !> Generated Fortran, when `ok`.
        character(len=:), allocatable :: code
        !> Why not, when not `ok`. Always names the construct and, where the
        !> frontend knows it, the line.
        character(len=:), allocatable :: message
    end type fad_result_t

contains

    subroutine fad_static_pattern(source, independents, dependents, pattern, &
            stat, message, from)
        !! Infer a conservative structural Jacobian pattern from source.
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: independents(:), dependents(:)
        type(sparsity_t), intent(out) :: pattern
        integer, intent(out), optional :: stat
        character(len=:), allocatable, intent(out), optional :: message
        character(len=*), intent(in), optional :: from
        type(fad_proc_t) :: primal
        type(lower_status_t) :: lstat
        integer :: local_stat

        call lower_source(source, primal, lstat, from)
        if (.not. lstat%ok) then
            call empty_public_pattern(pattern)
            local_stat = 1
            if (present(message)) then
                if (allocated(lstat%message)) message = lstat%message
            end if
        else
            call pattern_from_proc(primal, independents, dependents, pattern, &
                local_stat)
            if (present(message)) then
                if (local_stat /= 0) message = "static pattern propagation failed"
            end if
        end if
        if (present(stat)) stat = local_stat
    end subroutine fad_static_pattern

    subroutine empty_public_pattern(pattern)
        type(sparsity_t), intent(out) :: pattern

        pattern%n_rows = 0
        pattern%n_cols = 0
        allocate (pattern%col_start(1), pattern%rows(0))
        pattern%col_start = 1
    end subroutine empty_public_pattern

    ! Absent and blank optional strings both select the default, so a caller
    ! can pass command-line values through unchanged.

    logical function given(text) result(yes)
        !! Whether an optional character argument was actually supplied.
        character(len=*), intent(in), optional :: text

        yes = .false.
        if (.not. present(text)) return
        yes = len_trim(text) > 0
    end function given

    function fad_version() result(v)
        !! The fortad version string.
        character(len=:), allocatable :: v

        v = FORTAD_VERSION
    end function fad_version

    function fad_jvp(source, independents, name, suffix, n_directions, &
            module_name, with_primal, from) result(res)
        !! Forward mode. Returns a subroutine computing the primal and its
        !! Jacobian-vector product in one sweep.
        !!
        !! `independents` names the variables the derivative is taken with
        !! respect to. Everything reachable from them is active; everything else
        !! is left alone, which is why the generated code contains no dead
        !! tangent statements.
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: independents(:)
        !> Name of the generated procedure. Defaults to `<primal>_jvp`.
        character(len=*), intent(in), optional :: name
        !> Suffix for tangent variables. Defaults to `_d`.
        character(len=*), intent(in), optional :: suffix
        !> Name of a direction-count dummy argument. Supplying it selects
        !> **vector mode**: the generated routine carries that many tangent
        !> directions through a single primal sweep, with the direction axis
        !> leading every tangent array so it is the contiguous one.
        character(len=*), intent(in), optional :: n_directions
        !> Wrap the result in a module of this name, which gives the caller a
        !> compiler-checked interface.
        character(len=*), intent(in), optional :: module_name
        !> Also return the primal value. Default `.true.`.
        !>
        !> Set this `.false.` for a tangent-only contract. Everything the primal
        !> value alone kept alive is then dead and is removed.
        logical, intent(in), optional :: with_primal
        !> Which procedure of a multi-procedure source to differentiate.
        !> Without it, the first one; the others stay available for inlining.
        character(len=*), intent(in), optional :: from
        type(fad_result_t) :: res
        type(fad_proc_t) :: primal, tangent
        type(lower_status_t) :: lstat
        type(forward_status_t) :: fstat
        type(forward_spec_t) :: spec
        character(len=:), allocatable :: generated
        integer :: i, width

        call lower_source(source, primal, lstat, from)
        if (.not. lstat%ok) then
            res%ok = .false.
            res%message = lstat%message
            return
        end if
        call check_rule_interfaces(source, primal, res)
        if (allocated(res%message)) return
        call scalarise_call_elements(primal)

        width = 1
        do i = 1, size(independents)
            width = max(width, len_trim(independents(i)))
        end do
        allocate (character(len=width) :: spec%independents(size(independents)))
        do i = 1, size(independents)
            spec%independents(i) = trim(independents(i))
        end do
        if (given(name)) spec%name = name
        if (given(suffix)) spec%suffix = suffix
        if (given(n_directions)) then
            spec%vector = .true.
            spec%ndir_name = n_directions
        end if
        if (present(with_primal)) spec%with_primal = with_primal

        call differentiate_forward(primal, spec, tangent, fstat)
        if (.not. fstat%ok) then
            res%ok = .false.
            res%message = fstat%message
            return
        end if

        call fold_zero_accumulations(tangent)
        call eliminate_dead_stores(tangent)
        call eliminate_dead_loops(tangent)
        call eliminate_dead_stores(tangent)
        ! The same passes pay off in forward mode: a tangent loop carries
        ! invariant coefficients just as an adjoint one does.
        call optimise(tangent)
        call eliminate_dead_stores(tangent)
        call eliminate_dead_arrays(tangent)

        res%ok = .true.
        if (given(module_name)) then
            call emit_module_into(tangent, module_name, generated, &
                "fortad "//FORTAD_VERSION)
            res%code = generated
        else
            call emit_proc_into(tangent, generated)
            res%code = generated
        end if
    end function fad_jvp

    function fad_vjp(source, independents, dependent, name, suffix, &
            module_name, with_primal, from) result(res)
        !! Reverse mode. Returns a subroutine computing the primal and the
        !! vector-Jacobian product: one sweep yields the gradient with respect
        !! to every independent at once, which is the cheap-gradient principle.
        !!
        !! The generated routine takes the dependent's adjoint as an incoming
        !! seed and returns one adjoint per independent.
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: independents(:)
        !> The dependent to differentiate. Defaults to the function result, or
        !> to the sole `intent(out)` argument.
        character(len=*), intent(in), optional :: dependent
        !> Name of the generated procedure. Defaults to `<primal>_vjp`.
        character(len=*), intent(in), optional :: name
        !> Suffix for adjoint variables. Defaults to `_b`.
        character(len=*), intent(in), optional :: suffix
        !> Wrap the result in a module of this name.
        character(len=*), intent(in), optional :: module_name
        !> Also return the primal value. Default `.true.`.
        !>
        !> Set this `.false.` when only the gradient is wanted. Everything the
        !> primal value alone kept alive is then dead, and is removed - which
        !> for a recurrence whose adjoint needs no primal value is the entire
        !> forward loop.
        logical, intent(in), optional :: with_primal
        !> Which procedure of a multi-procedure source to differentiate.
        !> Without it, the first one; the others stay available for inlining.
        character(len=*), intent(in), optional :: from
        type(fad_result_t) :: res
        type(fad_proc_t) :: primal, adjoint
        type(lower_status_t) :: lstat
        type(reverse_status_t) :: rstat
        type(reverse_spec_t) :: spec
        character(len=:), allocatable :: generated
        integer :: i, width
        logical :: preserve_component_snapshots

        call lower_source(source, primal, lstat, from)
        if (.not. lstat%ok) then
            res%ok = .false.
            res%message = lstat%message
            return
        end if
        call check_rule_interfaces(source, primal, res)
        if (allocated(res%message)) return
        call scalarise_call_elements(primal)
        call drop_directives(primal)

        width = 1
        do i = 1, size(independents)
            width = max(width, len_trim(independents(i)))
        end do
        allocate (character(len=width) :: spec%independents(size(independents)))
        do i = 1, size(independents)
            spec%independents(i) = trim(independents(i))
        end do
        if (given(dependent)) spec%dependent = dependent
        if (given(name)) spec%name = name
        if (given(suffix)) spec%suffix = suffix
        if (present(with_primal)) spec%with_primal = with_primal

        call differentiate_reverse(primal, spec, adjoint, rstat)
        if (.not. rstat%ok) then
            res%ok = .false.
            res%message = rstat%message
            return
        end if

        preserve_component_snapshots = .false.
        do i = 1, primal%n_exprs
            if (primal%exprs(i)%is_component_path .and. &
                primal%exprs(i)%component_is_allocatable) then
                preserve_component_snapshots = .true.
                exit
            end if
        end do

        call fold_zero_accumulations(adjoint)
        call eliminate_dead_stores(adjoint)
        call eliminate_dead_loops(adjoint)
        call eliminate_dead_stores(adjoint)
        ! Substitution and factoring leave their inputs behind, so dead-store
        ! elimination runs again after them.
        if (.not. preserve_component_snapshots) call optimise(adjoint)
        call eliminate_dead_stores(adjoint)
        call eliminate_dead_arrays(adjoint)

        res%ok = .true.
        if (given(module_name)) then
            call emit_module_into(adjoint, module_name, generated, &
                "fortad "//FORTAD_VERSION)
            res%code = generated
        else
            call emit_proc_into(adjoint, generated)
            res%code = generated
        end if
    end function fad_vjp

    function fad_hvp(source, independents, dependent, name, module_name, &
            from) result(res)
        !! Second order: forward mode applied to the generated adjoint.
        !!
        !! This is forward-over-reverse: fortad differentiates its own emitted
        !! adjoint in forward mode.
        !!
        !! Seed the tangents with the direction `v` and the dependent's adjoint
        !! with one; the tangents of the returned adjoints are `H v`.
        !!
        !! Cost is `O(primal)` per product, independent of the number of
        !! inputs.
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: independents(:)
        !> The dependent. Defaults as for `fad_vjp`.
        character(len=*), intent(in), optional :: dependent
        !> Name of the generated procedure. Defaults to `fad_hvp`.
        character(len=*), intent(in), optional :: name
        !> Wrap the result in a module of this name.
        character(len=*), intent(in), optional :: module_name
        !> Which procedure of a multi-procedure source to differentiate.
        !> Without it, the first one; the others stay available for inlining.
        character(len=*), intent(in), optional :: from
        type(fad_result_t) :: res
        type(fad_result_t) :: adjoint
        character(len=:), allocatable :: inner_name, outer_name

        inner_name = "fad_inner_vjp"
        if (present(dependent)) then
            adjoint = fad_vjp(source, independents, dependent=dependent, &
                name=inner_name, from=from)
        else
            adjoint = fad_vjp(source, independents, name=inner_name, from=from)
        end if
        if (.not. adjoint%ok) then
            res%ok = .false.
            res%message = "reverse pass failed: "//adjoint%message
            return
        end if

        outer_name = "fad_hvp"
        if (present(name)) outer_name = name

        if (present(module_name)) then
            res = fad_jvp(adjoint%code, independents, name=outer_name, &
                module_name=module_name)
        else
            res = fad_jvp(adjoint%code, independents, name=outer_name)
        end if
        if (.not. res%ok) then
            res%message = "forward pass over the generated adjoint failed: "// &
                res%message
        end if
    end function fad_hvp

    function fad_taylor(source, independents, order_name, name, module_name, &
            from) &
            result(res)
        !! Taylor mode: every derivative up to order `d` in one sweep.
        !!
        !! The generated routine takes the order as an argument, so the caller
        !! chooses it at the call site. Each variable becomes a coefficient
        !! array `(0:order)`, and each operation a call into `fortad_taylor`.
        !!
        !! Cost is `O(d^2)` per operation, against the `O(2^d)` of nesting a
        !! first-order tool `d` times. Straight-line scalar kernels only;
        !! anything else is refused by name.
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: independents(:)
        !> Name of the order dummy argument. Defaults to `order`.
        character(len=*), intent(in), optional :: order_name
        !> Name of the generated procedure. Defaults to `<primal>_taylor`.
        character(len=*), intent(in), optional :: name
        !> Wrap the result in a module of this name.
        character(len=*), intent(in), optional :: module_name
        !> Which procedure of a multi-procedure source to differentiate.
        !> Without it, the first one; the others stay available for inlining.
        character(len=*), intent(in), optional :: from
        type(fad_result_t) :: res
        type(fad_proc_t) :: primal, taylor
        type(lower_status_t) :: lstat
        type(taylor_status_t) :: tstat
        type(taylor_spec_t) :: spec
        character(len=:), allocatable :: generated
        integer :: i, width

        call lower_source(source, primal, lstat, from)
        if (.not. lstat%ok) then
            res%ok = .false.
            res%message = lstat%message
            return
        end if
        call check_rule_interfaces(source, primal, res)
        if (allocated(res%message)) return
        call scalarise_call_elements(primal)
        call drop_directives(primal)

        width = 1
        do i = 1, size(independents)
            width = max(width, len_trim(independents(i)))
        end do
        allocate (character(len=width) :: spec%independents(size(independents)))
        do i = 1, size(independents)
            spec%independents(i) = trim(independents(i))
        end do
        if (present(order_name)) spec%order_name = order_name
        if (present(name)) spec%name = name

        call differentiate_taylor(primal, spec, taylor, tstat)
        if (.not. tstat%ok) then
            res%ok = .false.
            res%message = tstat%message
            return
        end if

        res%ok = .true.
        if (given(module_name)) then
            call emit_module_into(taylor, module_name, generated, &
                "fortad "//FORTAD_VERSION)
            res%code = generated
        else
            call emit_proc_into(taylor, generated)
            res%code = generated
        end if
    end function fad_taylor

    subroutine scalarise_call_elements(p)
        !! Pass an array element to a rule call through a scalar temporary.
        !!
        !! `call f(x(i), y)` becomes `t = x(i)`, `call f(t, y)` and, for an
        !! `out` argument, `x(i) = t` after it. The rule then sees
        !! a plain variable, and the copies differentiate as assignments.
        !! Only rules with intents say which copies are needed.
        type(fad_proc_t), intent(inout) :: p
        type(fad_stmt_t), allocatable :: old(:)
        type(fad_stmt_t) :: s, c
        type(fad_decl_t) :: d
        character(len=:), allocatable :: tmp, element, intent
        integer :: i, k, n_old, di, ignored, g, arg
        logical :: any_element

        any_element = .false.
        do i = 1, p%n_stmts
            if (p%stmts(i)%kind /= FAD_CALL_STMT) cycle
            if (.not. call_rule_has_intents(p%stmts(i)%target)) cycle
            if (.not. allocated(p%stmts(i)%call_args)) cycle
            do k = 1, size(p%stmts(i)%call_args)
                if (is_element_arg(p%stmts(i)%call_args(k))) any_element = .true.
            end do
        end do
        if (.not. any_element) return

        n_old = p%n_stmts
        allocate (old(n_old))
        do i = 1, n_old
            call fad_copy_stmt(old(i), p%stmts(i))
        end do
        p%n_stmts = 0
        g = 0
        do i = 1, n_old
            if (old(i)%kind /= FAD_CALL_STMT) then
                ignored = p%add_stmt(old(i))
                cycle
            end if
            if (.not. call_rule_has_intents(old(i)%target)) then
                ignored = p%add_stmt(old(i))
                cycle
            end if
            call fad_copy_stmt(c, old(i))
            do k = 1, size(c%call_args)
                arg = c%call_args(k)
                if (.not. is_element_arg(arg)) cycle
                ! An `inout` element would be written twice in one iteration,
                ! by its copy in and by the call, which a loop cannot reverse.
                if (call_rule_intent(c%target, k) == "inout") cycle
                element = emit_expr(p, arg)
                di = p%decl_index(fad_base_name(element))
                if (di == 0) cycle
                do
                    g = g + 1
                    tmp = "fad_arg"//itoa(g)
                    if (p%decl_index(tmp) == 0) exit
                end do
                call copy_decl(d, p%decls(di))
                d%name = tmp
                d%intent = FAD_INTENT_NONE
                d%is_array = .false.
                d%is_allocatable = .false.
                d%is_optional = .false.
                d%is_result = .false.
                d%is_value = .false.
                d%is_contiguous = .false.
                if (allocated(d%dims)) deallocate (d%dims)
                ignored = p%add_decl(d)
                intent = call_rule_intent(c%target, k)
                if (intent /= "out") then
                    s%kind = FAD_ASSIGN
                    s%line = c%line
                    s%target = tmp
                    s%value = arg
                    ignored = p%add_stmt(s)
                end if
                c%call_args(k) = p%add_expr(expr_var(tmp))
            end do
            ignored = p%add_stmt(c)
            ! The copy back of each `out` element follows the call.
            do k = 1, size(c%call_args)
                if (call_rule_intent(c%target, k) /= "out") cycle
                arg = old(i)%call_args(k)
                if (.not. is_element_arg(arg)) cycle
                s%kind = FAD_ASSIGN
                s%line = c%line
                s%target = emit_expr(p, arg)
                s%value = c%call_args(k)
                ignored = p%add_stmt(s)
            end do
        end do

    contains

        logical function is_element_arg(idx) result(yes)
            integer, intent(in) :: idx

            yes = .false.
            if (idx <= 0 .or. idx > p%n_exprs) return
            if (p%exprs(idx)%kind /= FAD_INDEX) return
            if (p%exprs(idx)%is_array_section) return
            if (p%exprs(idx)%is_component_path) return
            yes = .true.
        end function is_element_arg

        function itoa(n) result(text)
            integer, intent(in) :: n
            character(len=:), allocatable :: text
            character(len=16) :: buf

            write (buf, '(i0)') n
            text = trim(buf)
        end function itoa

    end subroutine scalarise_call_elements

    subroutine check_rule_interfaces(source, primal, res)
        !! Refuse a call rule whose intents disagree with an interface of the
        !! callee that the source shows, an interface block or a procedure.
        character(len=*), intent(in) :: source
        type(fad_proc_t), intent(in) :: primal
        type(fad_result_t), intent(inout) :: res
        type(fad_proc_t) :: callee
        type(lower_status_t) :: lstat
        character(len=:), allocatable :: name, stated, declared
        character(len=64) :: seen(64)
        integer :: i, k, di, n_seen

        n_seen = 0
        do i = 1, primal%n_stmts
            if (primal%stmts(i)%kind /= FAD_CALL_STMT) cycle
            name = primal%stmts(i)%target
            if (.not. call_rule_has_intents(name)) cycle
            if (any(seen(1:n_seen) == name)) cycle
            if (n_seen < size(seen)) then
                n_seen = n_seen + 1
                seen(n_seen) = name
            end if
            call lower_source(source, callee, lstat, name)
            if (.not. lstat%ok) cycle
            if (.not. allocated(callee%name)) cycle
            if (to_lower(callee%name) /= to_lower(name)) cycle
            if (.not. allocated(callee%params)) cycle
            if (size(callee%params) /= call_rule_n_args(name)) then
                call refuse("the call rule for '"//name//"' states "// &
                    itoa(call_rule_n_args(name))//" intents, and its interface "// &
                    "has "//itoa(size(callee%params))//" arguments")
                return
            end if
            do k = 1, size(callee%params)
                di = callee%decl_index(trim(callee%params(k)))
                if (di == 0) cycle
                select case (callee%decls(di)%intent)
                case (FAD_INTENT_IN)
                    declared = "in"
                case (FAD_INTENT_OUT)
                    declared = "out"
                case (FAD_INTENT_INOUT)
                    declared = "inout"
                case default
                    cycle
                end select
                stated = call_rule_intent(name, k)
                if (stated == declared) cycle
                call refuse("the call rule for '"//name//"' gives argument "// &
                    itoa(k)//" ("//trim(callee%params(k))//") intent "//stated// &
                    ", and its interface declares intent("//declared//")")
                return
            end do
        end do

    contains

        subroutine refuse(message)
            character(len=*), intent(in) :: message

            res%ok = .false.
            res%message = message
        end subroutine refuse

        pure function to_lower(text) result(out)
            character(len=*), intent(in) :: text
            character(len=len(text)) :: out
            integer :: j

            out = text
            do j = 1, len(text)
                if (text(j:j) >= "A" .and. text(j:j) <= "Z") &
                    out(j:j) = achar(iachar(text(j:j)) + 32)
            end do
        end function to_lower

        function itoa(n) result(text)
            integer, intent(in) :: n
            character(len=:), allocatable :: text
            character(len=16) :: buf

            write (buf, '(i0)') n
            text = trim(buf)
        end function itoa

    end subroutine check_rule_interfaces

    function fad_roundtrip(source, from) result(res)
        !! Parse and re-emit without differentiating.
        !!
        !! This is the semantics check that gates everything else: if the
        !! round-tripped primal does not compute what the original computed,
        !! no derivative of it can be trusted.
        character(len=*), intent(in) :: source
        !> Which procedure of a multi-procedure source to re-emit.
        character(len=*), intent(in), optional :: from
        type(fad_result_t) :: res
        type(fad_proc_t) :: primal
        type(lower_status_t) :: lstat
        character(len=:), allocatable :: generated

        call lower_source(source, primal, lstat, from)
        if (.not. lstat%ok) then
            res%ok = .false.
            res%message = lstat%message
            return
        end if
        res%ok = .true.
        call emit_proc_into(primal, generated)
        res%code = generated
    end function fad_roundtrip

end module fortad
