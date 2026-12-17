program test_fortgen_rule_oracle
    !! A program calling a fortgen kernel, differentiated through the kernel's
    !! exact derivative that fortgen emits as a call rule.
    !!
    !! The kernel is f(x, y) = x y + sin x, given with its forward and reverse
    !! derivative kernels. `emit_fortad_rule_ir` writes the tangent and
    !! adjoint routines and the rule; fortad differentiates
    !!
    !!     model(x, y, z):  call fk(x, y, t);  z = t^2
    !!
    !! with that rule registered, so the generated code calls fk_jvp and
    !! fk_adjoint instead of differentiating fk again. The driver checks the
    !! JVP and VJP against z' = 2 t ((y + cos x) dx + x dy).
    use fortad, only: fad_jvp, fad_vjp, fad_add_call_rule, fad_clear_rules, fad_result_t
    use fortgen_ir_text, only: read_kernel_ir_file
    use fortgen_kernel_ir, only: kernel_ir_t
    use fortgen_kernel_emit, only: kernel_emit_spec_t, emit_fortran_kernel_ir, &
        emit_fortad_rule_ir, TARGET_FORTRAN_CPU
    use fortgen_string, only: str_t, chars
    implicit none

    character(len=1), parameter :: nl = achar(10)
    character(len=*), parameter :: MODEL = &
        "subroutine model(x, y, z)"//nl// &
        "    implicit none"//nl// &
        "    real(8), intent(in) :: x, y"//nl// &
        "    real(8), intent(out) :: z"//nl// &
        "    real(8) :: t"//nl// &
        "    call fk(x, y, t)"//nl// &
        "    z = t*t"//nl// &
        "end subroutine model"//nl
    type(kernel_ir_t) :: primal, jvp_ir, vjp_ir
    type(kernel_emit_spec_t) :: primal_spec, jvp_spec, vjp_spec
    type(str_t) :: kernel_source, rule_source
    type(fad_result_t) :: jvp, vjp
    character(:), allocatable :: dir, message, text, rule, tangent, adjoint
    character(len=256) :: tangent_line, adjoint_line
    integer :: stat, unit, first, colon, bar
    logical :: ok

    dir = "build/oracle_fortgen_rule"
    call execute_command_line("mkdir -p "//dir, exitstat=stat)
    call write_text(dir//"/fk.fgir", &
        "fortgen.kernel_ir.v1"//nl//"kernel fk"//nl//"precision real64"//nl// &
        "target default"//nl//"arg x"//nl//"arg y"//nl//"out f 5"//nl// &
        "node 1 symbol x"//nl//"node 2 symbol y"//nl//"node 3 mul 2 1 2"//nl// &
        "node 4 function sin 1 1"//nl//"node 5 add 2 3 4"//nl//"end"//nl)
    call write_text(dir//"/fk_jvp.fgir", &
        "fortgen.kernel_ir.v1"//nl//"kernel fk_jvp"//nl//"precision real64"//nl// &
        "target default"//nl//"arg x"//nl//"arg y"//nl//"arg x_d"//nl//"arg y_d"//nl// &
        "out f_d 9"//nl// &
        "node 1 symbol x"//nl//"node 2 symbol y"//nl//"node 3 symbol x_d"//nl// &
        "node 4 symbol y_d"//nl//"node 5 function cos 1 1"//nl//"node 6 add 2 2 5"//nl// &
        "node 7 mul 2 6 3"//nl//"node 8 mul 2 1 4"//nl//"node 9 add 2 7 8"//nl//"end"//nl)
    call write_text(dir//"/fk_vjp.fgir", &
        "fortgen.kernel_ir.v1"//nl//"kernel fk_vjp"//nl//"precision real64"//nl// &
        "target default"//nl//"arg x"//nl//"arg y"//nl//"arg adj_f"//nl// &
        "out adj_x 6"//nl//"out adj_y 7"//nl// &
        "node 1 symbol x"//nl//"node 2 symbol y"//nl//"node 3 symbol adj_f"//nl// &
        "node 4 function cos 1 1"//nl//"node 5 add 2 2 4"//nl//"node 6 mul 2 3 5"//nl// &
        "node 7 mul 2 3 1"//nl//"end"//nl)
    call read_kernel_ir_file(dir//"/fk.fgir", primal, primal_spec, ok, message)
    call require(ok, "fk.fgir")
    call read_kernel_ir_file(dir//"/fk_jvp.fgir", jvp_ir, jvp_spec, ok, message)
    call require(ok, "fk_jvp.fgir")
    call read_kernel_ir_file(dir//"/fk_vjp.fgir", vjp_ir, vjp_spec, ok, message)
    call require(ok, "fk_vjp.fgir")
    primal_spec%target = TARGET_FORTRAN_CPU
    kernel_source = emit_fortran_kernel_ir(primal, primal_spec, ok, message)
    call require(ok, "primal kernel")
    rule_source = emit_fortad_rule_ir(primal, primal_spec, jvp_ir, jvp_spec, vjp_ir, &
        vjp_spec, ok, message)
    call require(ok, "rule")

    ! The rule as fortgen states it: NAME:N:tangent|adjoint.
    text = chars(rule_source)
    first = index(text, "--call-rule '") + len("--call-rule '")
    rule = text(first:first + index(text(first:), "'") - 2)
    colon = index(rule, ":")
    colon = colon + index(rule(colon + 1:), ":")
    bar = index(rule, "|")
    tangent = rule(colon + 1:bar - 1)
    adjoint = rule(bar + 1:)
    call fad_clear_rules()
    ! Fixed-length lines: gfortran 16 overruns the buffer of a typed array
    ! constructor built from a shorter deferred-length string.
    tangent_line = tangent
    adjoint_line = adjoint
    call fad_add_call_rule("fk", 3, tangent=[tangent_line], adjoint=[adjoint_line], &
        stat=stat)
    call require(stat == 0, "rule registration")
    jvp = fad_jvp(MODEL, ["x", "y"], name="model_jvp", module_name="model_jvp_mod")
    vjp = fad_vjp(MODEL, ["x", "y"], name="model_vjp", module_name="model_vjp_mod")
    call fad_clear_rules()
    call require(jvp%ok, "fad_jvp: "//jvp%message)
    call require(vjp%ok, "fad_vjp: "//vjp%message)
    call require(index(jvp%code, "call fk_jvp(") > 0, "JVP does not call fk_jvp")
    call require(index(vjp%code, "call fk_adjoint(") > 0, "VJP does not call fk_adjoint")

    call write_text(dir//"/generated.f90", chars(kernel_source)//nl//chars(rule_source)// &
        nl//jvp%code//nl//vjp%code)
    call write_text(dir//"/driver.f90", &
        "program driver"//nl// &
        "    use model_jvp_mod, only: model_jvp"//nl// &
        "    use model_vjp_mod, only: model_vjp"//nl// &
        "    implicit none"//nl// &
        "    real(8) :: x, y, z, z_d, x_b, y_b, t, want"//nl// &
        "    x = 0.7d0; y = -1.3d0"//nl// &
        "    t = x*y + sin(x)"//nl// &
        "    call model_jvp(x, 0.4d0, y, -0.9d0, z, z_d)"//nl// &
        "    want = 2*t*((y + cos(x))*0.4d0 + x*(-0.9d0))"//nl// &
        "    if (abs(z - t*t) > 1.0d-15 .or. abs(z_d - want) > 1.0d-14) then"//nl// &
        "        print *, 'jvp', z, z_d, want; error stop 1"//nl// &
        "    end if"//nl// &
        "    call model_vjp(x, y, z, 1.0d0, x_b, y_b)"//nl// &
        "    if (abs(x_b - 2*t*(y + cos(x))) > 1.0d-14 .or. abs(y_b - 2*t*x) > 1.0d-14) then"//nl// &
        "        print *, 'vjp', x_b, y_b; error stop 1"//nl// &
        "    end if"//nl// &
        "end program driver"//nl)
    call execute_command_line("cd "//dir//" && gfortran -O2 -o run generated.f90 "// &
        "driver.f90 > build.log 2>&1", exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: generated code did not compile"
        call execute_command_line("cat "//dir//"/build.log")
        error stop 1
    end if
    call execute_command_line("cd "//dir//" && ./run > out.txt 2>&1", exitstat=stat)
    if (stat /= 0) then
        print *, "FAIL: derivative through the fortgen rule"
        call execute_command_line("cat "//dir//"/out.txt")
        error stop 1
    end if
    print *, "test_fortgen_rule_oracle: passed"

contains

    subroutine require(condition, why)
        logical, intent(in) :: condition
        character(len=*), intent(in) :: why
        if (.not. condition) then
            print *, "FAIL: ", why
            error stop 1
        end if
    end subroutine require

    subroutine write_text(path, content)
        character(len=*), intent(in) :: path, content
        integer :: out
        open (newunit=out, file=path, status="replace", action="write")
        write (out, '(a)') content
        close (out)
    end subroutine write_text

end program test_fortgen_rule_oracle
