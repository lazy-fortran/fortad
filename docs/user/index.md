---
title: User guide
ordered_subpage: products.md
                 python.md
                 cli.md
                 library.md
                 support.md
                 performance.md
---

## Getting started

Install the `fortad` command:

```console
$ git clone https://github.com/lazy-fortran/fortad.git
$ cd fortad
$ fpm install --profile release
```

The input is an ordinary Fortran procedure, here the Rosenbrock function
\( f(x) = (1 - x_1)^2 + 100\,(x_2 - x_1^2)^2 \):

```fortran
{!tutorial/rosenbrock.f90!}
```

## Tangent code (forward mode)

```console
$ fortad jvp rosenbrock.f90
```

writes `rosenbrock_jvp.f90`. The routine returns \(f\) and the
Jacobian-vector product (JVP) \(\dot f = \nabla f \cdot \dot x\) for a
direction `x_d` \(= \dot x\):

```fortran
{!build/doc-media/rosenbrock_jvp.f90!}
```

## Adjoint code (reverse mode)

```console
$ fortad vjp rosenbrock.f90
```

writes `rosenbrock_vjp.f90`. The routine returns the vector-Jacobian product
(VJP) \(\bar x = \bar f\, \nabla f\) for a seed `f_b` \(= \bar f\). With
\(\bar f = 1\), `x_b` is the gradient:

```fortran
{!build/doc-media/rosenbrock_vjp.f90!}
```

## Check against finite differences

The program below compiles with both generated files. It checks the gradient
against the analytic value, the JVP against the VJP through
\(\nabla f \cdot v\), and the JVP against the central difference

\[ D_h = \frac{f(x + h v) - f(x - h v)}{2h}. \]

```fortran
{!tutorial/check_rosenbrock.f90!}
```

```console
$ gfortran rosenbrock_jvp.f90 rosenbrock_vjp.f90 check_rosenbrock.f90
$ ./a.out
{!build/doc-media/check_rosenbrock.txt!}
```

The difference error falls as \(h^2\) until rounding error takes over below
\(h \approx 10^{-5}\). The generated JVP has no step size and agrees with the
VJP and the analytic gradient to rounding error.

![Error of the central difference against the generated JVP](|media|/fd_error.png)

## Next steps

- [Derivative products](products.html): gradients, Hessian-vector products,
  several directions, sparse Jacobians, checkpointing, Taylor mode
- [Command line](cli.html): forms, inference rules, options
- [Fortran library](library.html): calling fortad from Fortran
- [Supported Fortran](support.html): what is differentiated and what is refused
