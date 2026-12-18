// Driver of test_op_cuda_oracle: calls the generated CUDA entry points of
// resid and pair on device arrays and a non-default stream, and compares
// with closed forms evaluated on the host.
//
//   resid(n, u, p, r):             r = p u^2 - sin u
//   pair(n, a, b, s, t, x, y):     x = exp(-s a) b + t,  y = sqrt(a^2 + b^2) / t
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

extern "C" {
int resid_value(const int64_t[], void *[], void *[], void *, char *, size_t);
int resid_jvp(const int64_t[], void *[], void *[], void *[], void *[], void *, char *, size_t);
int resid_vjp(const int64_t[], void *[], void *[], void *[], void *, char *, size_t);
int resid_describe(char *, size_t, size_t *);
int pair_value(const int64_t[], void *[], void *[], void *, char *, size_t);
int pair_jvp(const int64_t[], void *[], void *[], void *[], void *[], void *, char *, size_t);
int pair_vjp(const int64_t[], void *[], void *[], void *[], void *, char *, size_t);
}

static int failures = 0;
static cudaStream_t stream;
static char message[256];

static void expect(bool ok, const char *what)
{
    if (!ok) {
        printf("FAIL: %s\n", what);
        ++failures;
    }
}

static void cuda(cudaError_t e)
{
    if (e != cudaSuccess) {
        printf("FAIL: CUDA %s\n", cudaGetErrorString(e));
        exit(1);
    }
}

static void status(int code, const char *what)
{
    if (code != 0) {
        printf("FAIL: %s returned %d: %s\n", what, code, message);
        exit(1);
    }
}

struct Device {
    double *ptr = nullptr;
    size_t n;
    explicit Device(const std::vector<double> &host) : n(host.size())
    {
        cuda(cudaMalloc(&ptr, sizeof(double) * (n > 0 ? n : 1)));
        if (n > 0) cuda(cudaMemcpy(ptr, host.data(), sizeof(double) * n, cudaMemcpyHostToDevice));
    }
    explicit Device(size_t count) : n(count)
    {
        cuda(cudaMalloc(&ptr, sizeof(double) * (n > 0 ? n : 1)));
        // NaN everywhere, so an element the operation does not write shows.
        cuda(cudaMemset(ptr, 0xff, sizeof(double) * (n > 0 ? n : 1)));
    }
    ~Device() { cudaFree(ptr); }
    std::vector<double> host() const
    {
        std::vector<double> h(n);
        if (n > 0) cuda(cudaMemcpy(h.data(), ptr, sizeof(double) * n, cudaMemcpyDeviceToHost));
        return h;
    }
};

static double relative(double got, double want, double scale)
{
    return fabs(got - want) / (scale > 0 ? scale : 1.0);
}

// Largest error relative to the sum of the magnitudes of each element's
// terms, which bounds the rounding error also where the terms cancel.
static double worst(const std::vector<double> &got, const std::vector<double> &want,
                    const std::vector<double> &scale)
{
    double e = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (isnan(got[i])) return INFINITY;
        e = fmax(e, relative(got[i], want[i], scale[i]));
    }
    return e;
}

static void check_resid(int64_t n)
{
    std::vector<double> u(n), du(n), w(n);
    for (int64_t i = 0; i < n; ++i) {
        u[i] = 0.5 + 1e-5 * (i + 1);
        du[i] = cos(0.3 * i);
        w[i] = sin(0.7 * i) + 0.25;
    }
    const double p = 1.3, dp = -0.4;
    Device U(u), P(std::vector<double>{p}), DU(du), DP(std::vector<double>{dp}), W(w);
    Device R(n), RD(n), RJ(n), UB(n), PB(1), PB2(1);
    const int64_t ints[] = {n};
    void *in[] = {U.ptr, P.ptr}, *out[] = {R.ptr}, *din[] = {DU.ptr, DP.ptr};
    void *jout[] = {RJ.ptr}, *dout[] = {RD.ptr}, *cot[] = {W.ptr}, *adj[] = {UB.ptr, PB.ptr};
    void *adj2[] = {UB.ptr, PB2.ptr};
    status(resid_value(ints, in, out, stream, message, sizeof message), "resid_value");
    status(resid_jvp(ints, in, din, jout, dout, stream, message, sizeof message), "resid_jvp");
    status(resid_vjp(ints, in, cot, adj, stream, message, sizeof message), "resid_vjp");
    status(resid_vjp(ints, in, cot, adj2, stream, message, sizeof message), "resid_vjp");
    cuda(cudaStreamSynchronize(stream));

    std::vector<double> r(n), rd(n), ub(n), rs(n), rds(n), ubs(n);
    double pb = 0, scale = 0, lhs = 0, rhs_scale = 0;
    for (int64_t i = 0; i < n; ++i) {
        r[i] = p * u[i] * u[i] - sin(u[i]);
        rs[i] = fabs(p * u[i] * u[i]) + fabs(sin(u[i]));
        rd[i] = du[i] * (2 * p * u[i] - cos(u[i])) + dp * u[i] * u[i];
        rds[i] = fabs(du[i]) * (fabs(2 * p * u[i]) + fabs(cos(u[i]))) + fabs(dp * u[i] * u[i]);
        ub[i] = w[i] * (2 * p * u[i] - cos(u[i]));
        ubs[i] = fabs(w[i]) * (fabs(2 * p * u[i]) + fabs(cos(u[i])));
        pb += w[i] * u[i] * u[i];
        scale += fabs(w[i] * u[i] * u[i]);
        lhs += w[i] * rd[i];
        rhs_scale += fabs(w[i] * rd[i]);
    }
    char what[128];
    snprintf(what, sizeof what, "resid value, n = %lld", (long long)n);
    expect(worst(R.host(), r, rs) < 1e-14, what);
    expect(worst(RJ.host(), r, rs) < 1e-14, "resid JVP value equals value");
    snprintf(what, sizeof what, "resid JVP, n = %lld", (long long)n);
    expect(worst(RD.host(), rd, rds) < 1e-14, what);
    snprintf(what, sizeof what, "resid VJP of u, n = %lld", (long long)n);
    expect(worst(UB.host(), ub, ubs) < 1e-14, what);
    const double got_pb = PB.host()[0];
    snprintf(what, sizeof what, "resid VJP of p, n = %lld", (long long)n);
    expect(relative(got_pb, pb, scale) < 1e-13 * (1 + log2(1.0 + n)), what);
    expect(memcmp(&got_pb, &PB2.host()[0], sizeof got_pb) == 0, "resid VJP is repeatable bitwise");
    // Adjoint identity <w, J d> = <J^T w, d>, on the device results.
    const std::vector<double> gub = UB.host();
    double rhs = got_pb * dp;
    for (int64_t i = 0; i < n; ++i) rhs += gub[i] * du[i];
    snprintf(what, sizeof what, "resid adjoint identity, n = %lld", (long long)n);
    expect(fabs(lhs - rhs) <= 1e-13 * (rhs_scale + 1e-300) * (1 + log2(1.0 + n)), what);
    printf("resid n = %lld: p adjoint %.17g, closed form %.17g\n", (long long)n, got_pb, pb);
}

static void check_pair(int64_t n)
{
    std::vector<double> a(n), b(n), da(n), db(n), wx(n), wy(n);
    for (int64_t i = 0; i < n; ++i) {
        a[i] = 0.2 + 0.001 * i;
        b[i] = 1.0 - 0.0005 * i;
        da[i] = sin(0.1 * i);
        db[i] = cos(0.2 * i);
        wx[i] = 0.5 + cos(0.05 * i);
        wy[i] = -0.3 + sin(0.03 * i);
    }
    const double s = 0.7, t = 1.9, ds = 0.3, dt = -0.2;
    Device A(a), B(b), S(std::vector<double>{s}), T(std::vector<double>{t});
    Device DA(da), DB(db), DS(std::vector<double>{ds}), DT(std::vector<double>{dt});
    Device WX(wx), WY(wy), X(n), Y(n), XD(n), YD(n), AB(n), BB(n), SB(1), TB(1);
    const int64_t ints[] = {n};
    void *in[] = {A.ptr, B.ptr, S.ptr, T.ptr}, *din[] = {DA.ptr, DB.ptr, DS.ptr, DT.ptr};
    void *out[] = {X.ptr, Y.ptr}, *dout[] = {XD.ptr, YD.ptr};
    void *cot[] = {WX.ptr, WY.ptr}, *adj[] = {AB.ptr, BB.ptr, SB.ptr, TB.ptr};
    status(pair_jvp(ints, in, din, out, dout, stream, message, sizeof message), "pair_jvp");
    status(pair_vjp(ints, in, cot, adj, stream, message, sizeof message), "pair_vjp");
    cuda(cudaStreamSynchronize(stream));

    std::vector<double> x(n), y(n), xd(n), yd(n), ab(n), bb(n);
    std::vector<double> xs(n), ys(n), xds(n), yds(n), abs_(n), bbs(n);
    double sb = 0, tb = 0, sscale = 0, tscale = 0;
    for (int64_t i = 0; i < n; ++i) {
        const double e = exp(-s * a[i]), r = sqrt(a[i] * a[i] + b[i] * b[i]);
        x[i] = e * b[i] + t;
        xs[i] = fabs(e * b[i]) + fabs(t);
        y[i] = r / t;
        ys[i] = fabs(y[i]);
        xd[i] = e * (-s * da[i] - a[i] * ds) * b[i] + e * db[i] + dt;
        xds[i] = e * (fabs(s * da[i]) + fabs(a[i] * ds)) * fabs(b[i]) + e * fabs(db[i]) + fabs(dt);
        yd[i] = (a[i] * da[i] + b[i] * db[i]) / (r * t) - r * dt / (t * t);
        yds[i] = (fabs(a[i] * da[i]) + fabs(b[i] * db[i])) / (r * t) + r * fabs(dt) / (t * t);
        ab[i] = -s * wx[i] * e * b[i] + wy[i] * a[i] / (r * t);
        abs_[i] = fabs(s * wx[i] * e * b[i]) + fabs(wy[i] * a[i] / (r * t));
        bb[i] = wx[i] * e + wy[i] * b[i] / (r * t);
        bbs[i] = fabs(wx[i] * e) + fabs(wy[i] * b[i] / (r * t));
        sb += -wx[i] * e * b[i] * a[i];
        sscale += fabs(wx[i] * e * b[i] * a[i]);
        tb += wx[i] - wy[i] * r / (t * t);
        tscale += fabs(wx[i]) + fabs(wy[i] * r / (t * t));
    }
    expect(worst(X.host(), x, xs) < 1e-14 && worst(Y.host(), y, ys) < 1e-14, "pair value");
    expect(worst(XD.host(), xd, xds) < 1e-14 && worst(YD.host(), yd, yds) < 1e-14, "pair JVP");
    expect(worst(AB.host(), ab, abs_) < 1e-14 && worst(BB.host(), bb, bbs) < 1e-14,
           "pair VJP of arrays");
    expect(relative(SB.host()[0], sb, sscale) < 1e-13 * (1 + log2(1.0 + n)), "pair VJP of s");
    expect(relative(TB.host()[0], tb, tscale) < 1e-13 * (1 + log2(1.0 + n)), "pair VJP of t");
}

int main()
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        printf("FAIL: no CUDA device\n");
        return 1;
    }
    cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // 300000 elements need more than the 1024 blocks of 256 threads.
    for (int64_t n : {int64_t(1), int64_t(1000), int64_t(300000)}) check_resid(n);
    check_pair(5000);

    // n = 0 writes the scalar adjoint 0 and touches nothing else.
    {
        Device PB(1);
        double p = 1.0, u = 0.0, w = 0.0;
        Device U(std::vector<double>{u}), P(std::vector<double>{p}), W(std::vector<double>{w});
        const int64_t ints[] = {0};
        void *in[] = {U.ptr, P.ptr}, *cot[] = {W.ptr}, *adj[] = {U.ptr, PB.ptr};
        status(resid_vjp(ints, in, cot, adj, stream, message, sizeof message), "resid_vjp n = 0");
        cuda(cudaStreamSynchronize(stream));
        expect(PB.host()[0] == 0.0, "resid VJP of p is 0 for n = 0");
    }
    // A negative extent is invalid input, code 1, with a message.
    {
        const int64_t ints[] = {-1};
        void *none[] = {nullptr, nullptr};
        message[0] = 0;
        expect(resid_value(ints, none, none, stream, message, sizeof message) == 1 &&
               strstr(message, "n is negative") != nullptr, "negative n is code 1");
    }
    // The description, also through the size query.
    {
        size_t required = 0;
        expect(resid_describe(nullptr, 0, &required) == 1 && required > 0, "describe size query");
        std::vector<char> text(required);
        expect(resid_describe(text.data(), required, &required) == 0, "describe");
        expect(strncmp(text.data(), "fortad.op.v2\nop resid\nversion 1\ndevice cuda\n", 44) == 0,
               "description header");
        expect(strstr(text.data(), "in u real64 n\n") && strstr(text.data(), "out r real64 n\n"),
               "description arguments");
    }
    cuda(cudaStreamDestroy(stream));
    if (failures == 0) printf("op_cuda_driver: passed\n");
    return failures == 0 ? 0 : 1;
}
