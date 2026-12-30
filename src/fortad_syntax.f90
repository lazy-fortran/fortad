module fortad_syntax
    !! What the lowering asks the tree of FortFront.
    use buffers, only: buffer, open_buffer, put_byte_to
    use comments, only: comment, find_comments
    use fortad_child, only: send_and_stop
    use fortran_tokens, only: k_symbol, source_text, spelling, token
    use names, only: put_name
    use rule_numbers, only: r_function_subprogram, r_subroutine_subprogram
    use symbols, only: b_any, b_real, s_module, s_variable, scope, symbol, &
        symbols_used, types
    use tree, only: e_name, node, nodes
    implicit none
    private

    public :: refuse, open_syntax_view, line_of, line_of_token, text_of_token, &
        text_of_tokens, text_of_name, name_of_symbol, procedure_name, child, children, &
        base_of, symbol_named, is_global, is_real_type, is_polymorphic, &
        is_unlimited, itoa, same_name, lowered, comment_line, comment_text, find_parents, &
        parent, is_inside, procedure_around, is_real8, unit_of

    character(len=*), parameter, public :: REFUSED = "refused:"

    integer, allocatable :: line_start(:)
    integer, allocatable, protected :: parent(:)       !! of each node
    integer :: lines = 0
    type(buffer) :: source_copy

contains

    subroutine refuse(message)
        !! The end of this lowering. It runs in a process of its own.
        character(len=*), intent(in) :: message

        call send_and_stop(REFUSED//message)
    end subroutine refuse

    subroutine open_syntax_view(source)
        character(len=*), intent(in) :: source
        integer :: i

        call open_buffer(source_copy, len(source) + 2)
        allocate (line_start(count([(source(i:i) == new_line("a"), &
            i=1, len(source))]) + 1))
        lines = 1
        line_start(1) = 1
        do i = 1, len(source)
            call put_byte_to(source_copy, ichar(source(i:i)))
            if (source(i:i) /= new_line("a")) cycle
            lines = lines + 1
            line_start(lines) = i + 1
        end do
        call put_byte_to(source_copy, 10)
        call find_comments(source_copy)
    end subroutine open_syntax_view

    integer function line_at(place) result(line)
        integer, intent(in) :: place
        integer :: low, high

        low = 1
        high = lines
        do while (low < high)
            line = (low + high + 1)/2
            if (line_start(line) <= place) then
                low = line
            else
                high = line - 1
            end if
        end do
        line = low
    end function line_at

    integer function line_of_token(t) result(line)
        integer, intent(in) :: t

        line = line_at(token(t)%place)
    end function line_of_token

    recursive integer function line_of(n) result(line)
        !! Where the node begins. An operator stands behind its first operand.
        integer, intent(in) :: n
        integer :: c

        line = line_of_token(node(n)%token)
        c = node(n)%child
        do while (c > 0)
            line = min(line, line_of(c))
            c = node(c)%next
        end do
    end function line_of

    integer function comment_line(i) result(line)
        integer, intent(in) :: i

        line = line_at(comment(i)%place)
    end function comment_line

    function comment_text(i) result(text)
        integer, intent(in) :: i
        character(len=:), allocatable :: text
        integer :: k

        allocate (character(len=comment(i)%length) :: text)
        do k = 1, len(text)
            text(k:k) = source_copy%c(comment(i)%place + k - 1)
        end do
    end function comment_text

    function text_of_token(t) result(text)
        integer, intent(in) :: t
        character(len=:), allocatable :: text
        integer :: i

        allocate (character(len=token(t)%length) :: text)
        do i = 1, len(text)
            text(i:i) = source_text%c(token(t)%place + i - 1)
        end do
        if (token(t)%suffix == 0) return
        if (text(1:1) == '"' .or. text(1:1) == "'") then
            text = text_of_name(token(t)%suffix)//"_"//text
        else
            text = text//"_"//text_of_name(token(t)%suffix)
        end if
    end function text_of_token

    function text_of_tokens(first, behind) result(text)
        !! Without blanks, but for one between two words.
        integer, intent(in) :: first, behind
        character(len=:), allocatable :: text
        integer :: t
        logical :: was_word, is_word

        text = ""
        was_word = .false.
        do t = first, behind - 1
            is_word = token(t)%kind /= k_symbol
            if (was_word .and. is_word) text = text//" "
            text = text//text_of_token(t)
            was_word = is_word
        end do
    end function text_of_tokens

    function text_of_name(name) result(text)
        integer, intent(in) :: name
        character(len=:), allocatable :: text
        type(buffer) :: written
        integer :: i

        call open_buffer(written, 64)
        call put_name(written, spelling, name)
        allocate (character(len=written%length) :: text)
        do i = 1, written%length
            text(i:i) = written%c(i)
        end do
    end function text_of_name

    function name_of_symbol(s) result(text)
        !! As the source writes it.
        integer, intent(in) :: s
        character(len=:), allocatable :: text

        text = text_of_name(symbol(s)%name)
        if (symbol(s)%token <= 0) return
        if (token(symbol(s)%token)%value == symbol(s)%name) &
            text = text_of_token(symbol(s)%token)
    end function name_of_symbol

    function procedure_name(s) result(text)
        !! Its name in the IR. Two modules can have a procedure of the same name,
        !! and the second one is then value__2.
        integer, intent(in) :: s
        character(len=:), allocatable :: text
        integer :: n, earlier

        text = name_of_symbol(s)
        earlier = 0
        do n = 1, nodes
            if (node(n)%kind /= r_function_subprogram .and. &
                node(n)%kind /= r_subroutine_subprogram) cycle
            if (node(n)%symbol == s) then
                if (earlier > 0) text = text//"__"//itoa(earlier + 1)
                return
            end if
            if (node(n)%symbol <= 0) cycle
            if (symbol(node(n)%symbol)%name == symbol(s)%name) earlier = earlier + 1
        end do
    end function procedure_name

    integer function child(n, number) result(c)
        !! The part with this number, 0 if there are fewer.
        integer, intent(in) :: n, number
        integer :: i

        c = node(n)%child
        do i = 2, number
            if (c == 0) return
            c = node(c)%next
        end do
    end function child

    function children(n) result(list)
        integer, intent(in) :: n
        integer, allocatable :: list(:)
        integer :: c

        allocate (list(0))
        if (n == 0) return
        c = node(n)%child
        do while (c > 0)
            list = [list, c]
            c = node(c)%next
        end do
    end function children

    integer function base_of(n) result(base)
        !! The name on the left of an object such as a%b(i)%c.
        integer, intent(in) :: n

        base = n
        do while (node(base)%kind /= e_name .and. node(base)%child > 0)
            base = node(base)%child
        end do
    end function base_of

    integer function symbol_named(name, inside) result(s)
        !! The object with this spelling that belongs to this scope.
        integer, intent(in) :: name, inside

        do s = symbols_used, 1, -1
            if (symbol(s)%scope == inside .and. symbol(s)%name == name) return
        end do
        s = 0
    end function symbol_named

    logical function is_global(s) result(yes)
        !! Whether the object outlives the call: of a module, saved or in common.
        integer, intent(in) :: s
        integer :: owner

        yes = .false.
        if (s <= 0) return
        if (symbol(s)%kind /= s_variable) return
        yes = symbol(s)%is_saved .or. symbol(s)%common /= 0
        if (yes) return
        owner = scope(symbol(s)%scope)%owner
        if (owner > 0) yes = symbol(owner)%kind == s_module
    end function is_global

    logical function is_real_type(t) result(yes)
        integer, intent(in) :: t

        yes = .false.
        if (t > 0) yes = types(t)%base == b_real
    end function is_real_type

    logical function is_polymorphic(t) result(yes)
        integer, intent(in) :: t

        yes = .false.
        if (t > 0) yes = types(t)%is_class
    end function is_polymorphic

    logical function is_unlimited(t) result(yes)
        integer, intent(in) :: t

        yes = .false.
        if (t > 0) yes = types(t)%is_class .and. types(t)%base == b_any
    end function is_unlimited

    recursive subroutine find_parents(n)
        !! For the node and all below it. The first call is for the program.
        integer, intent(in) :: n
        integer :: c

        if (n == 1) then
            allocate (parent(nodes))
            parent = 0
        end if
        c = node(n)%child
        do while (c > 0)
            parent(c) = n
            call find_parents(c)
            c = node(c)%next
        end do
    end subroutine find_parents

    logical function is_inside(n, outer) result(yes)
        integer, intent(in) :: n, outer
        integer :: at

        at = n
        do while (at > 0 .and. at /= outer)
            at = parent(at)
        end do
        yes = at > 0
    end function is_inside

    integer function procedure_around(n) result(unit)
        integer, intent(in) :: n

        unit = n
        do while (unit > 0)
            if (node(unit)%kind == r_function_subprogram .or. &
                node(unit)%kind == r_subroutine_subprogram) return
            unit = parent(unit)
        end do
    end function procedure_around

    integer function unit_of(s) result(unit)
        !! The procedure of this file with this symbol, 0 if there is none.
        integer, intent(in) :: s

        do unit = 1, nodes
            if (node(unit)%symbol /= s) cycle
            if (node(unit)%kind == r_function_subprogram .or. &
                node(unit)%kind == r_subroutine_subprogram) return
        end do
        unit = 0
    end function unit_of

    logical function is_real8(t, rank) result(yes)
        integer, intent(in) :: t, rank

        yes = is_real_type(t) .and. rank == 0
        if (yes) yes = types(t)%kind == 8
    end function is_real8

    function itoa(number) result(text)
        integer, intent(in) :: number
        character(len=:), allocatable :: text
        character(len=16) :: digits

        write (digits, "(i0)") number
        text = trim(digits)
    end function itoa

    logical function same_name(a, b) result(yes)
        character(len=*), intent(in) :: a, b

        yes = lowered(trim(a)) == lowered(trim(b))
    end function same_name

    function lowered(text) result(small)
        character(len=*), intent(in) :: text
        character(len=len(text)) :: small
        integer :: i

        small = text
        do i = 1, len(text)
            if (text(i:i) >= "A" .and. text(i:i) <= "Z") &
                small(i:i) = achar(iachar(text(i:i)) + 32)
        end do
    end function lowered

end module fortad_syntax
