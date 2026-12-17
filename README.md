# fortad

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24223533.svg)](https://doi.org/10.5281/zenodo.24223533)

fortad is source-transformation automatic differentiation (AD) for Fortran: it
reads a Fortran procedure and writes its derivative as standard Fortran, with
no runtime library or compiler plug-in.

**Documentation: <https://lazy-fortran.github.io/fortad/>**

## Install

Requires a Fortran 2018 compiler and [fpm](https://fpm.fortran-lang.org).

```console
$ git clone https://github.com/lazy-fortran/fortad.git
$ cd fortad
$ fpm install --profile release
```

## Example

`rosenbrock.f90`:

```fortran
subroutine rosenbrock(x, f)
    implicit none
    real(8), intent(in) :: x(2)
    real(8), intent(out) :: f
    f = (1.0d0 - x(1))**2 + 100.0d0*(x(2) - x(1)**2)**2
end subroutine rosenbrock
```

```console
$ fortad vjp rosenbrock.f90
```

writes `rosenbrock_vjp.f90` with the reverse-mode routine
`rosenbrock_vjp(x, f, f_b, x_b)`. With the seed `f_b = 1` it returns the
gradient `x_b = (-215.6, -88.0)` at `x = (-1.2, 1.0)`.

## From JAX, PyTorch and Warp

`fortad op rosenbrock.f90` writes the procedure with its JVP, VJP and C entry
points. Built into a shared library, the Python package in `python/` loads it
as a function of JAX, PyTorch or NVIDIA Warp whose gradient is fortad's VJP.
See [Call from Python](https://lazy-fortran.github.io/fortad/page/user/python.html).

## Guides

- [User guide](https://lazy-fortran.github.io/fortad/page/user/index.html):
  getting started, derivative products, calls from Python, command line,
  supported Fortran
- [Developer guide](https://lazy-fortran.github.io/fortad/page/developer/index.html):
  build, test, architecture, contributing
- [API reference](https://lazy-fortran.github.io/fortad/module/fortad.html):
  the Fortran library

## License and citation

MIT, see [LICENSE](https://github.com/lazy-fortran/fortad/blob/main/LICENSE).
fortad claims no copyright in the code it generates. Cite the Zenodo record
[doi:10.5281/zenodo.24223533](https://doi.org/10.5281/zenodo.24223533), which
resolves to the latest release. `CITATION.cff` has the full metadata.
