program rosenbrock_doc
    !! Differentiates `tutorial/rosenbrock.f90` with the fortad library, compiles
    !! the generated code with the checks in `tutorial/` and runs them. Runs in
    !! `build/doc-media` and writes the listings and figures of the user guide.
    use fortad, only: fad_jvp, fad_vjp, fad_hvp
    use doc_support, only: read_file, write_result, compile_and_run, plot_fd_error
    implicit none

    character(len=*), parameter :: tutorial = "../../tutorial/"
    character(len=:), allocatable :: source

    source = read_file(tutorial//"rosenbrock.f90")

    call write_result(fad_jvp(source, ["x"], module_name="rosenbrock_jvp_mod"), &
        "rosenbrock_jvp.f90")
    call write_result(fad_vjp(source, ["x"], module_name="rosenbrock_vjp_mod"), &
        "rosenbrock_vjp.f90")
    call write_result(fad_hvp(source, ["x"], name="rosenbrock_hvp", &
        module_name="rosenbrock_hvp_mod"), "rosenbrock_hvp.f90")

    call compile_and_run("rosenbrock_jvp.f90 rosenbrock_vjp.f90 " &
        //tutorial//"check_rosenbrock.f90", "check_rosenbrock")
    call compile_and_run("rosenbrock_hvp.f90 "//tutorial//"check_rosenbrock_hvp.f90", &
        "check_rosenbrock_hvp")

    ! PNG, because the SVG backend of fortplot labels log axes linearly.
    call plot_fd_error("fd_error.dat", "fd_error.png")
end program rosenbrock_doc
