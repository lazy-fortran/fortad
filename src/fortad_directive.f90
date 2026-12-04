module fortad_directive
    !! OpenMP and OpenACC loop directives in the input.
    !!
    !! Only what the final IR cannot supply survives lowering: that the next
    !! loop is a parallel batch loop and which scalars it sums into. The
    !! emitter recomputes the data clauses for whatever code surrounds the loop
    !! by then, so fortad reads back the parallel adjoints it writes itself and
    !! forward-over-reverse keeps the batch loop parallel.
    use fortad_ir, only: fad_proc_t, fad_stmt_t, FAD_DIRECTIVE, FAD_DO
    use fortad_lower_types, only: lower_status_t
    implicit none
    private

    public :: lower_directive, check_directives, drop_directives
    public :: LOOP_DIRECTIVE

    !> Canonical IR form: this head, then `|name` per reduction variable.
    character(len=*), parameter :: LOOP_DIRECTIVE = &
        "!"//achar(36)//"omp parallel do"
    character(len=*), parameter :: OPEN_MARK = "&"

contains

    subroutine lower_directive(text, line, proc, status)
        !! Lower one directive line, joining continuation lines and the
        !! OpenACC twin of an OpenMP directive into one statement.
        character(len=*), intent(in) :: text
        integer, intent(in) :: line
        type(fad_proc_t), intent(inout) :: proc
        type(lower_status_t), intent(inout) :: status
        character(len=:), allocatable :: lowered, sentinel, rest, raw, names
        type(fad_stmt_t) :: s
        integer :: last, ignored
        logical :: continues, is_end

        status%ok = .true.
        lowered = to_lower(trim(adjustl(text)))
        sentinel = lowered(1:min(5, len(lowered)))
        rest = trim(adjustl(lowered(min(6, len(lowered) + 1):)))
        if (len(rest) > 0) then
            if (rest(1:1) == OPEN_MARK) rest = trim(adjustl(rest(2:)))
        end if

        last = proc%n_stmts
        continues = .false.
        if (last > 0) then
            if (proc%stmts(last)%kind == FAD_DIRECTIVE) &
                continues = is_open(proc%stmts(last)%target)
        end if
        if (continues) then
            raw = proc%stmts(last)%target
            if (raw(1:5) /= sentinel) then
                call refuse(line, "continuation changes the directive sentinel", &
                    status)
                return
            end if
            raw = raw(:len(raw) - 1)//" "//rest
        else
            raw = sentinel//" "//rest
        end if

        if (is_open(raw)) then
            if (continues) then
                proc%stmts(last)%target = raw
            else
                s%kind = FAD_DIRECTIVE
                s%line = line
                s%target = raw
                ignored = proc%add_stmt(s)
            end if
            return
        end if

        call parse_loop_directive(raw, line, names, is_end, status)
        if (.not. status%ok) return
        if (continues) then
            s%line = proc%stmts(last)%line
            proc%n_stmts = last - 1
            last = last - 1
        else
            s%line = line
        end if
        if (is_end) return
        if (last > 0) then
            if (proc%stmts(last)%kind == FAD_DIRECTIVE) then
                ! The other sentinel's twin of the same loop directive.
                proc%stmts(last)%target = merged(proc%stmts(last)%target, names)
                return
            end if
        end if
        s%kind = FAD_DIRECTIVE
        s%target = LOOP_DIRECTIVE//names
        ignored = proc%add_stmt(s)
    end subroutine lower_directive

    subroutine check_directives(proc, status)
        !! Every directive is complete and stands directly before its loop.
        type(fad_proc_t), intent(in) :: proc
        type(lower_status_t), intent(inout) :: status
        integer :: i

        do i = 1, proc%n_stmts
            if (proc%stmts(i)%kind /= FAD_DIRECTIVE) cycle
            if (is_open(proc%stmts(i)%target)) then
                call refuse(proc%stmts(i)%line, "unterminated continuation", &
                    status)
                return
            end if
            if (i == proc%n_stmts) then
                call refuse(proc%stmts(i)%line, "no DO loop follows", status)
                return
            end if
            if (proc%stmts(i + 1)%kind /= FAD_DO) then
                call refuse(proc%stmts(i)%line, "no DO loop follows", status)
                return
            end if
        end do
    end subroutine check_directives

    subroutine drop_directives(proc)
        !! Remove input directives. The reverse pass decides itself which of
        !! its loops are race-free and marks those.
        type(fad_proc_t), intent(inout) :: proc
        integer :: i, n

        n = 0
        do i = 1, proc%n_stmts
            if (proc%stmts(i)%kind == FAD_DIRECTIVE) cycle
            n = n + 1
            if (n /= i) proc%stmts(n) = proc%stmts(i)
        end do
        proc%n_stmts = n
    end subroutine drop_directives

    subroutine parse_loop_directive(raw, line, names, is_end, status)
        !! Accept a parallel loop construct with additive reductions. Data
        !! clauses are dropped because the emitter derives them again.
        character(len=*), intent(in) :: raw
        integer, intent(in) :: line
        character(len=:), allocatable, intent(out) :: names
        logical, intent(out) :: is_end
        type(lower_status_t), intent(inout) :: status
        character(len=:), allocatable :: head, word, args
        integer :: pos
        logical :: has_args

        names = ""
        is_end = .false.
        head = ""
        pos = 6
        do
            call next_clause(raw, pos, word, args, has_args)
            if (len(word) == 0 .or. has_args) exit
            head = trim(adjustl(head//" "//word))
            if (is_loop_head(raw(1:5), head) .or. is_end_head(raw(1:5), head)) exit
        end do
        if (is_end_head(raw(1:5), head)) then
            is_end = .true.
            call next_clause(raw, pos, word, args, has_args)
            if (len(word) > 0) call refuse(line, "clause on an END directive", &
                status)
            return
        end if
        if (.not. is_loop_head(raw(1:5), head)) then
            call refuse(line, "only parallel loop constructs are kept, not '"// &
                trim(adjustl(raw(6:)))//"'", status)
            return
        end if

        do
            call next_clause(raw, pos, word, args, has_args)
            if (len(word) == 0) exit
            select case (word)
            case ("reduction")
                if (.not. has_args .or. index(args, ":") == 0) then
                    call refuse(line, "malformed reduction clause", status)
                    return
                end if
                if (trim(adjustl(args(:index(args, ":") - 1))) /= "+") then
                    call refuse(line, "only additive reductions are kept", status)
                    return
                end if
                call add_names(names, args(index(args, ":") + 1:))
            case ("private", "firstprivate", "shared", "default", "map", &
                    "copyin", "copy", "copyout", "create", "present")
                ! Recomputed from the final IR.
            case default
                call refuse(line, "unsupported clause '"//word//"'", status)
                return
            end select
        end do
    end subroutine parse_loop_directive

    logical function is_loop_head(sentinel, head) result(yes)
        character(len=*), intent(in) :: sentinel, head

        if (sentinel == "!"//achar(36)//"acc") then
            yes = head == "parallel loop"
        else
            yes = head == "parallel do" .or. &
                head == "target teams distribute parallel do"
        end if
    end function is_loop_head

    logical function is_end_head(sentinel, head) result(yes)
        character(len=*), intent(in) :: sentinel, head

        yes = .false.
        if (len(head) < 5) return
        if (head(1:4) /= "end ") return
        yes = is_loop_head(sentinel, head(5:))
    end function is_end_head

    subroutine next_clause(raw, pos, word, args, has_args)
        !! Next `word` or `word(args)`, skipping blanks and commas.
        character(len=*), intent(in) :: raw
        integer, intent(inout) :: pos
        character(len=:), allocatable, intent(out) :: word, args
        logical, intent(out) :: has_args
        integer :: start, depth

        word = ""
        args = ""
        has_args = .false.
        do while (pos <= len(raw))
            if (raw(pos:pos) /= " " .and. raw(pos:pos) /= ",") exit
            pos = pos + 1
        end do
        start = pos
        do while (pos <= len(raw))
            if (.not. is_name_char(raw(pos:pos))) exit
            pos = pos + 1
        end do
        word = raw(start:pos - 1)
        do while (pos <= len(raw))
            if (raw(pos:pos) /= " ") exit
            pos = pos + 1
        end do
        if (pos > len(raw)) return
        if (raw(pos:pos) /= "(") then
            if (len(word) == 0) then
                ! A character no clause can start with: report it as a clause.
                word = raw(pos:pos)
                pos = pos + 1
            end if
            return
        end if
        has_args = .true.
        depth = 0
        start = pos + 1
        do while (pos <= len(raw))
            if (raw(pos:pos) == "(") depth = depth + 1
            if (raw(pos:pos) == ")") depth = depth - 1
            if (depth == 0) exit
            pos = pos + 1
        end do
        args = raw(start:min(pos, len(raw) + 1) - 1)
        pos = pos + 1
    end subroutine next_clause

    subroutine add_names(names, list)
        !! Append the comma-separated `list` as `|name` entries.
        character(len=:), allocatable, intent(inout) :: names
        character(len=*), intent(in) :: list
        integer :: start, comma
        character(len=:), allocatable :: name

        start = 1
        do while (start <= len(list))
            comma = index(list(start:), ",")
            if (comma == 0) then
                name = trim(adjustl(list(start:)))
                start = len(list) + 1
            else
                name = trim(adjustl(list(start:start + comma - 2)))
                start = start + comma
            end if
            if (len(name) == 0) cycle
            if (index(names//"|", "|"//name//"|") > 0) cycle
            names = names//"|"//name
        end do
    end subroutine add_names

    function merged(target, names) result(text)
        character(len=*), intent(in) :: target, names
        character(len=:), allocatable :: text, all_names

        all_names = target(len(LOOP_DIRECTIVE) + 1:)
        call add_names(all_names, translate_bars(names))
        text = LOOP_DIRECTIVE//all_names
    end function merged

    function translate_bars(names) result(list)
        character(len=*), intent(in) :: names
        character(len=:), allocatable :: list
        integer :: i

        list = names
        do i = 1, len(list)
            if (list(i:i) == "|") list(i:i) = ","
        end do
    end function translate_bars

    logical function is_open(text) result(yes)
        character(len=*), intent(in) :: text

        yes = .false.
        if (len_trim(text) == 0) return
        yes = text(len_trim(text):len_trim(text)) == OPEN_MARK
    end function is_open

    logical function is_name_char(c) result(yes)
        character, intent(in) :: c

        yes = (c >= "a" .and. c <= "z") .or. (c >= "0" .and. c <= "9") .or. &
            c == "_"
    end function is_name_char

    subroutine refuse(line, reason, status)
        integer, intent(in) :: line
        character(len=*), intent(in) :: reason
        type(lower_status_t), intent(inout) :: status
        character(len=16) :: buffer

        write (buffer, "(i0)") line
        status%ok = .false.
        status%message = "unsupported OpenMP/OpenACC directive at line "// &
            trim(buffer)//": "//reason
    end subroutine refuse

    function to_lower(text) result(lowered)
        character(len=*), intent(in) :: text
        character(len=:), allocatable :: lowered
        integer :: i

        lowered = text
        do i = 1, len(lowered)
            if (lowered(i:i) >= "A" .and. lowered(i:i) <= "Z") &
                lowered(i:i) = achar(iachar(lowered(i:i)) + 32)
        end do
    end function to_lower

end module fortad_directive
