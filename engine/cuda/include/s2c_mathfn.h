// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// w31fn: CUDA math functions that the C library and s2c_cpu.h lacked: the inverse error functions, erfcx, the Bessel
// functions, the norms, exp10, rcbrt, sincospi (double) and the float forms. Error limits: CUDA C++ Programming Guide,
// "Mathematical Functions". Included by s2c_cpu.h. The public names are templates, like the others there, so that a
// program's own function of the same name wins without a redefinition error.
#pragma once
#include <cmath>
#include <limits>
#include <type_traits>

namespace s2c {
namespace mathfn {

struct dd { double h, l; };   // h + l, |l| at most about half an ulp of h
inline dd twoSum(double a, double b) { double s = a + b, t = s - a; return {s, (a - (s - t)) + (b - t)}; }
inline dd twoProd(double a, double b) { double p = a * b; return {p, std::fma(a, b, -p)}; }
inline dd fastSum(double a, double b) { double s = a + b; return {s, b - (s - a)}; }
inline dd mul(dd a, double b) { dd p = twoProd(a.h, b); return fastSum(p.h, std::fma(a.l, b, p.l)); }
inline dd mul(dd a, dd b) { dd p = twoProd(a.h, b.h); return fastSum(p.h, p.l + (a.h * b.l + a.l * b.h)); }
inline dd add(dd a, dd b) { dd s = twoSum(a.h, b.h); return fastSum(s.h, s.l + (a.l + b.l)); }
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kTwoOverSqrtPi = 1.12837916709551257390;

/// exp(x*x) with the rounding error of x*x put back (it would cost up to x*x ulps).
inline double expSquare(double x, double sign) {
    dd s = twoProd(x, x);
    double e = std::exp(sign * s.h);
    return std::isfinite(s.l) && std::isfinite(e) ? std::fma(e, sign * s.l, e) : e;
}

// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunSoft, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================
/// erf and erfc by fdlibm's rational approximations (Sun Microsystems, freely usable): below 1.5 ulp, where the Mac's C
/// library is up to 4.9 ulp off for erfc and 2.4 for erf (CUDA: at most 5 and 2).
inline double erfSmall(double x) {   // (erf(x) - x) / x for |x| < 0.84375
    double z = x * x;
    return (1.28379167095512558561e-01 + z * (-3.25042107247001499370e-01 + z * (-2.84817495755985104766e-02 + z * (-5.77027029648944159157e-03 + z * -2.37630166566501626084e-05)))) /
           (1 + z * (3.97917223959155352819e-01 + z * (6.50222499887672944485e-02 + z * (5.08130628187576562776e-03 + z * (1.32494738004321644526e-04 + z * -3.96022827877536812320e-06)))));
}
constexpr double kErx = 8.45062911510467529297e-01;
inline double erfMiddle(double a) {   // erf(a) - kErx for 0.84375 <= a < 1.25
    double s = a - 1;
    return (-2.36211856075265944077e-03 + s * (4.14856118683748331666e-01 + s * (-3.72207876035701323847e-01 + s * (3.18346619901161753674e-01 + s * (-1.10894694282396677476e-01 + s * (3.54783043256182359371e-02 + s * -2.16637559486879084300e-03)))))) /
           (1 + s * (1.06420880400844228286e-01 + s * (5.40397917702171048937e-01 + s * (7.18286544141962662868e-02 + s * (1.26171219808761642112e-01 + s * (1.36370839120290507362e-02 + s * 1.19844998467991074170e-02))))));
}
inline double erfcxTail(double x) {   // exp(x^2) erfc(x) for 1.25 <= x < 28
    double s = 1 / (x * x), r;
    if (x < 1 / 0.35)
        r = (-9.86494403484714822705e-03 + s * (-6.93858572707181764372e-01 + s * (-1.05586262253232909814e+01 + s * (-6.23753324503260060396e+01 + s * (-1.62396669462573470355e+02 + s * (-1.84605092906711035994e+02 + s * (-8.12874355063065934246e+01 + s * -9.81432934416914548592e+00))))))) /
            (1 + s * (1.96512716674392571292e+01 + s * (1.37657754143519042600e+02 + s * (4.34565877475229228821e+02 + s * (6.45387271733267880336e+02 + s * (4.29008140027567833386e+02 + s * (1.08635005541779435134e+02 + s * (6.57024977031928170135e+00 + s * -6.04244152148580987438e-02))))))));
    else
        r = (-9.86494292470009928597e-03 + s * (-7.99283237680523006574e-01 + s * (-1.77579549177547519889e+01 + s * (-1.60636384855821916062e+02 + s * (-6.37566443368389627722e+02 + s * (-1.02509513161107724954e+03 + s * -4.83519191608651397019e+02)))))) /
            (1 + s * (3.03380607434824582924e+01 + s * (3.25792512996573918826e+02 + s * (1.53672958608443695994e+03 + s * (3.19985821950859553908e+03 + s * (2.55305040643316442583e+03 + s * (4.74528541206955367215e+02 + s * -2.24409524465858183362e+01)))))));
    return std::exp(-0.5625 + r) / x;
}
inline double erfc(double x) {
    double a = std::fabs(x);
    if (a < 0.84375) {
        if (a < 0x1p-56) return 1 - x;
        double y = erfSmall(x);
        return x < 0.25 ? 1 - (x + x * y) : 0.5 - ((x - 0.5) + x * y);
    }
    if (a < 1.25) { double t = erfMiddle(a); return x >= 0 ? (1 - kErx) - t : 1 + (kErx + t); }
    if (a < 28) { if (x < -6) return 2; double e = erfcxTail(a) * expSquare(a, -1); return x > 0 ? e : 2 - e; }
    return std::isnan(x) ? x : x > 0 ? 0 : 2;
}
inline double erf(double x) {
    double a = std::fabs(x), r;
    if (a < 0.84375) return a < 0x1p-28 ? std::fma(x, 1.28379167095512586316e-01, x) : x + x * erfSmall(x);
    if (a < 1.25) r = kErx + erfMiddle(a);
    else if (a < 6) r = 1 - erfcxTail(a) * expSquare(a, -1);
    else if (std::isnan(x)) return x;
    else r = 1;
    return std::copysign(r, x);
}

/// erfc(h + l) for a small correction l.
inline double erfcCorrected(double h, double l) {
    double e = erfc(h);
    return l == 0 || !std::isfinite(h) ? e : e - kTwoOverSqrtPi * expSquare(h, -1) * l;
}

inline double erfcx(double x) {
    if (std::isnan(x)) return x;
    if (x < 1.25) return x < -27 ? kInf : expSquare(x, 1) * erfc(x);
    if (x < 10) return erfcxTail(x);
    // 1/(x sqrt(pi)) * (1 - 1/(2x^2) + 1*3/(2x^2)^2 - ...): at x = 10 the terms fall below 1e-17 before they grow again
    double q = 0.5 / x / x, s = 0;
    for (int k = 16; k >= 1; --k) s = -(2 * k - 1) * q * (1 + s);
    double lead = 0.56418958354775628695 / x;
    return lead + lead * s;
}

/// The y with erfc(y) = p, for 0 < p <= 1/2 (a p in (1/2, 1) goes through erfinv, where 1 - p is exact).
inline double erfcinvTail(double p) {
    // Start: Wichura's normal quantile (Algorithm AS 241, PPND16), good to about 1e-16 relative.
    double r, num, den;
    // -log(p/2), without halving p (a subnormal p may lose its last bit)
    r = std::sqrt(0.69314718055994530942 - std::log(p));
    if (p >= 0.15) {   // |p/2 - 1/2| <= 0.425: the central formula
        double q = 0.5 - 0.5 * p; r = 0.180625 - q * q;
        num = q * (((((((2.5090809287301226727e+3 * r + 3.3430575583588128105e+4) * r + 6.7265770927008700853e+4) * r + 4.5921953931549871457e+4) * r + 1.3731693765509461125e+4) * r + 1.9715909503065514427e+3) * r + 1.3314166789178437745e+2) * r + 3.3871328727963666080e+0);
        den = ((((((5.2264952788528545610e+3 * r + 2.8729085735721942674e+4) * r + 3.9307895800092710610e+4) * r + 2.1213794301586595867e+4) * r + 5.3941960214247511077e+3) * r + 6.8718700749205790830e+2) * r + 4.2313330701600911252e+1) * r + 1.0;
    } else if (r <= 5) {
        r -= 1.6;
        num = ((((((7.74545014278341407640e-4 * r + 2.27238449892691845833e-2) * r + 2.41780725177450611770e-1) * r + 1.27045825245236838258e+0) * r + 3.64784832476320460504e+0) * r + 5.76949722146069140550e+0) * r + 4.63033784615654529590e+0) * r + 1.42343711074968357734e+0;
        den = ((((((1.05075007164441684324e-9 * r + 5.47593808499534494600e-4) * r + 1.51986665636164571966e-2) * r + 1.48103976427480074590e-1) * r + 6.89767334985100004550e-1) * r + 1.67638483018380384940e+0) * r + 2.05319162663775882187e+0) * r + 1.0;
    } else {
        r -= 5;
        num = ((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r + 1.24266094738807843860e-3) * r + 2.65321895265761230930e-2) * r + 2.96560571828504891230e-1) * r + 1.78482653991729133580e+0) * r + 5.46378491116411436990e+0) * r + 6.65790464350110377720e+0;
        den = ((((((2.04426310338993978564e-15 * r + 1.42151175831644588870e-7) * r + 1.84631831751005468180e-5) * r + 7.86869131145613259100e-4) * r + 1.48753612908506148525e-2) * r + 1.36929880922735805310e-1) * r + 5.99832206555887937690e-1) * r + 1.0;
    }
    double y = num / den * 0.70710678118654752440;
    if (p > 1e-290) y += (erfc(y) - p) / (kTwoOverSqrtPi * expSquare(y, -1));   // one Newton step
    return y;
}
inline double erfinv(double x) {
    double a = std::fabs(x);
    if (!(a <= 1)) return kNaN;
    if (a == 1) return std::copysign(kInf, x);
    if (a == 0) return x;
    if (a >= 0.5) return std::copysign(erfcinvTail(1 - a), x);   // 1 - a is exact
    if (a < 1e-8) {   // y = x sqrt(pi)/2 (1 + pi x^2 / 12 + ...)
        return std::fma(x, 0.88622692545275801365, x * -3.8332932499128993e-17 + x * (x * x) * 0.2320136665346545);
    }
    double q = 0.5 * x, r = 0.180625 - q * q;
    double num = (((((((2.5090809287301226727e+3 * r + 3.3430575583588128105e+4) * r + 6.7265770927008700853e+4) * r + 4.5921953931549871457e+4) * r + 1.3731693765509461125e+4) * r + 1.9715909503065514427e+3) * r + 1.3314166789178437745e+2) * r + 3.3871328727963666080e+0);
    double den = ((((((5.2264952788528545610e+3 * r + 2.8729085735721942674e+4) * r + 3.9307895800092710610e+4) * r + 2.1213794301586595867e+4) * r + 5.3941960214247511077e+3) * r + 6.8718700749205790830e+2) * r + 4.2313330701600911252e+1) * r + 1.0;
    double y = q * (num / den) * 0.70710678118654752440;
    return y - (erf(y) - x) / (kTwoOverSqrtPi * expSquare(y, -1));
}
inline double erfcinv(double x) {
    if (!(x >= 0 && x <= 2)) return kNaN;
    if (x == 0) return kInf;
    if (x == 2) return -kInf;
    if (x <= 0.5) return erfcinvTail(x);
    if (x >= 1.5) return -erfcinvTail(2 - x);   // exact
    return erfinv(1 - x);                       // exact
}
inline double normcdfinv(double p) {
    if (!(p >= 0 && p <= 1)) return kNaN;
    if (p == 0) return -kInf;
    if (p == 1) return kInf;
    const double s2 = 1.41421356237309504880;
    if (p < 0.25) return p < 1e-300 && 2 * p == 0 ? -kInf : -s2 * erfcinvTail(2 * p);
    if (p > 0.75) return s2 * erfcinvTail(2 * (1 - p));
    return s2 * erfinv(2 * (p - 0.5));          // p - 1/2 is exact
}
inline double normcdf(double x) {
    if (std::isnan(x)) return x;
    const double c = 0.70710678118654752440, cl = -4.833646656726457e-17;   // 1/sqrt(2) = c + cl
    double h = -x * c, l = std::isfinite(h) ? std::fma(-x, c, -h) - x * cl : 0;
    return 0.5 * erfcCorrected(h, l);
}

/// Modified Bessel functions: the power series (all terms positive) up to 30, then exp(x)/sqrt(2 pi x) times the
/// asymptotic series, whose terms at x >= 30 fall below 1e-17 long before they grow again.
inline double besselI(double x, int n) {   // n: 0 or 1; x >= 0
    if (x > 714) return std::isnan(x) ? x : kInf;
    if (x <= 30) {
        dd q = twoProd(0.5 * x, 0.5 * x), t = {1, 0}, s = {1, 0};
        for (int k = 1; k < 200; ++k) {
            double d = double(k) * (k + n), r = 1 / d, e = std::fma(-r, d, 1.0) * r;   // 1/d = r + e
            t = mul(mul(t, q), dd{r, e});
            s = add(s, t);
            if (t.h < 1e-20 * s.h) break;
        }
        return n ? s.h * (0.5 * x) + s.l * (0.5 * x) : s.h + s.l;
    }
    double mu = 4.0 * n * n, t = 1, s = 0;
    for (int k = 1; k < 60; ++k) {
        double o = 2 * k - 1, next = -t * (mu - o * o) / (k * 8.0 * x);
        if (std::fabs(next) >= std::fabs(t)) break;
        t = next; s += t;
        if (std::fabs(t) < 1e-18) break;
    }
    double e = std::exp(0.5 * x), f = 0.39894228040143267794 / std::sqrt(x);
    f = f + f * s;
    return e * f * e;
}
inline double cyl_bessel_i0(double x) { return besselI(std::fabs(x), 0); }
inline double cyl_bessel_i1(double x) { return std::isnan(x) ? x : std::copysign(besselI(std::fabs(x), 1), x); }

/// sqrt(sum v[i]^2) or its reciprocal, without overflow or underflow on the way: the values are scaled by a power of
/// two and their squares summed in double-double.
template <class P> inline double norm(const P* v, int n, bool reciprocal) {
    double m = 0; bool nan = false;
    for (int i = 0; i < n; ++i) {
        double a = std::fabs(double(v[i]));
        if (std::isinf(a)) return reciprocal ? 0 : kInf;   // as hypot: an infinity wins over a NaN
        if (std::isnan(a)) nan = true; else if (a > m) m = a;
    }
    if (nan) return kNaN;
    if (m == 0) return reciprocal ? kInf : 0;
    int k = std::ilogb(m);
    dd s = {0, 0};
    for (int i = 0; i < n; ++i) { double a = std::scalbn(double(v[i]), -k); s = add(s, twoProd(a, a)); }
    double r = std::sqrt(s.h);
    if (!reciprocal) { r += (std::fma(-r, r, s.h) + s.l) / (2 * r); return std::scalbn(r, k); }
    double y = 1 / r, p = y * y, pe = std::fma(y, y, -p);
    double e = std::fma(-s.h, p, 1.0) - s.h * pe - s.l * p;   // 1 - (sum) * y^2
    return std::scalbn(std::fma(0.5 * y, e, y), -k);
}
inline double rcbrt(double x) {
    if (x == 0 || !std::isfinite(x)) return 1 / x;
    int e; double m = std::frexp(x, &e);             // x = m * 2^e; the exponent becomes a multiple of three
    int r = ((e % 3) + 3) % 3; m = std::ldexp(m, r); e = (e - r) / 3;
    double y = 1 / std::cbrt(m);
    dd c = mul(mul(twoProd(y, y), y), m);            // m * y^3, near 1
    y -= y * (((c.h - 1) + c.l) / 3);
    return std::ldexp(y, -e);
}
/// sin(pi x) and cos(pi x): x is reduced exactly to |r| <= 1/4, and pi r is kept in two parts.
inline void sincospi(double x, double* s, double* c) {
    if (!std::isfinite(x)) { *s = *c = kNaN; return; }
    double a = std::fmod(x, 2.0);                    // exact
    double k = std::rint(2 * a), r = a - 0.5 * k;    // exact
    double h = r * 3.14159265358979323846, l = std::fma(r, 3.14159265358979323846, -h) + r * 1.2246467991473532e-16;
    double sn = std::sin(h), cs = std::cos(h), s1 = std::fma(l, cs, sn), c1 = std::fma(-l, sn, cs);
    switch (int(k) & 3) {
        case 0: *s = s1; *c = c1; break;
        case 1: *s = c1; *c = -s1; break;
        case 2: *s = -s1; *c = -c1; break;
        default: *s = -c1; *c = s1; break;
    }
    if (a == std::trunc(a)) *s = std::copysign(0.0, x);   // an integer: a zero with the sign of x
    if (*c == 0) *c = 0.0;                                // a half-integer: +0
}

// w31fp: j0, j1, y0 and y1 next to their zeros below 8. The C library's value there has an absolute error near 1e-16,
// which is many ulps of a small value (CUDA: at most 7 for |x| < 8). Within the given distance of a zero z = h + l the
// Taylor series about z is used instead: the coefficients of d, d^2, ... for d = x - z, made from Bessel's equation
// with 70 digits (src/bessel_zero.py).
template <int N> inline double nearZero(double d, const double (&c)[N]) {
    double p = c[N - 1];
    for (int i = N - 2; i > 0; --i) p = p * d + c[i];
    return std::fma(d, c[0], d * d * p);
}
inline double bessel_j0(double x) {   // |x| < 8: at most 7 ulp in CUDA, also next to a zero
    const double a = std::fabs(x);
    if (std::fabs(a - 2.404825557695773) < 0.5) {
        static const double c[] = {-0x1.09cdb36551280p-1, 0x1.ba1deea029494p-4, 0x1.cfae864368d70p-5, -0x1.1bb1cbe1a4071p-7, -0x1.1f992590d12bdp-9, 0x1.15382ba06cc47p-12, 0x1.6ed3b9f07eb28p-15, -0x1.232c77d228ab6p-18, -0x1.1cce302821846p-21, 0x1.7ff99166c20b8p-25, 0x1.2951bd4726a93p-28, -0x1.5c2c38b2a278cp-32, -0x1.bdc468c1a817ap-36, 0x1.cd41cf248a22ep-40, 0x1.f70b0201c12a4p-44};
        return nearZero((a - 0x1.33d152e971b40p+1) - -0x1.0f539d7da258ep-53, c);
    }
    if (std::fabs(a - 5.520078110286311) < 0.5) {
        static const double c[] = {0x1.5c6e60a097823p-2, -0x1.f8f72e7a848e0p-6, -0x1.b2150cb41e8c1p-5, 0x1.2f7ffe90256bbp-8, 0x1.27e31fe9a9779p-9, -0x1.6f641f41956f7p-13, -0x1.863f481a43036p-15, 0x1.ad77d748a06dbp-19, 0x1.32e6d99c6af7dp-21, -0x1.2da37e38435b9p-25, -0x1.41d72d9392e0ep-28, 0x1.1d0433d9a0e49p-32, 0x1.e2f3389aa5f69p-36, -0x1.8498ffdebdd63p-40, -0x1.10477aeae347ap-43};
        return nearZero((a - 0x1.6148f5b2c2e45p+2) - 0x1.75054cd60a517p-54, c);
    }
    return ::j0(x);
}
inline double bessel_j1(double x) {   // |x| < 8: at most 7 ulp in CUDA, also next to a zero
    const double a = std::fabs(x);
    if (std::fabs(a - 3.8317059702075125) < 0.5) {
        static const double c[] = {-0x1.9c6cf582cbf7fp-2, 0x1.ae8a39f51ad04p-5, 0x1.b589d1da13905p-5, -0x1.537544c331da7p-8, -0x1.24b3409959064p-9, 0x1.6e4c2d5354224p-13, 0x1.83a06e30c4109p-15, -0x1.9799d4c9f2549p-19, -0x1.33825cd2e2c16p-21, 0x1.17069233e916cp-25, 0x1.4569b22afc3c8p-28, -0x1.03b9e9651056ap-32, -0x1.ec62310af5f52p-36, 0x1.5ec84e47b6f4fp-40, 0x1.17a40c9422e17p-43};
        const double y = nearZero((a - 0x1.ea75575af6f09p+1) - -0x1.60155a9d1b256p-53, c); return x < 0 ? -y : y;
    }
    if (std::fabs(a - 7.015586669815619) < 0.5) {
        static const double c[] = {0x1.33518b3874e8ap-2, -0x1.5e70dc60362bfp-6, -0x1.80c83bdeee5b0p-5, 0x1.9a4b292e3de42p-9, 0x1.13fbc7d698217p-9, -0x1.07358bbdbff91p-13, -0x1.796a751f89051p-15, 0x1.4255b015aded4p-19, 0x1.3026e0ce97ab9p-21, -0x1.d48dcdae92f2cp-26, -0x1.44639d7eeb0a6p-28, 0x1.c62ccb4a32eb5p-33, 0x1.ecae92e854457p-36, -0x1.3bb6898d73cd2p-40, -0x1.183edbb8ef55ep-43};
        const double y = nearZero((a - 0x1.c0ff5f3b47250p+2) - -0x1.b226d9d243827p-54, c); return x < 0 ? -y : y;
    }
    return ::j1(x);
}
inline double bessel_y0(double x) {
    const double a = x;
    if (std::fabs(a - 0.8935769662791675) < 0.2) {
        static const double c[] = {0x1.c24371844b88ap-1, -0x1.f7e38a46d7102p-2, 0x1.c3b1338af3e97p-3, -0x1.cf18e6a4b3881p-3, 0x1.c068086c296ecp-3, -0x1.a396a8059fcbap-3, 0x1.9424b930d263dp-3, -0x1.8d35b48108266p-3, 0x1.8c08d04b60afbp-3, -0x1.8f7e336c4fe98p-3, 0x1.96de9bbc5ad8bp-3, -0x1.a1b6cbcb336a3p-3, 0x1.afc30b0d981f4p-3, -0x1.c0e0973535920p-3, 0x1.d504b7d176a69p-3, -0x1.ec373091e81a0p-3, 0x1.034761a63559bp-2, -0x1.121781fe6aac3p-2, 0x1.22a386895b5d5p-2, -0x1.3508672fbc67bp-2, 0x1.49686595e1a18p-2, -0x1.5feb16006fcbcp-2, 0x1.78bd896215674p-2, -0x1.94129321b3543p-2, 0x1.b2232751f1e76p-2, -0x1.d32ecf8f6608ap-2};
        return nearZero((a - 0x1.c982eb8d417eap-1) - 0x1.ea9d270347f83p-56, c);
    }
    if (std::fabs(a - 3.957678419314858) < 0.5) {
        static const double c[] = {-0x1.9c34256a12a0cp-2, 0x1.a09c9290367efp-5, 0x1.df6d59bf50ebdp-5, -0x1.c116fdc598096p-8, -0x1.1e32bc4ef8a41p-9, 0x1.9982765166254p-13, 0x1.ab2c1fecdcfc4p-15, -0x1.486371e6a663ep-18, -0x1.3b21684089b4cp-22, -0x1.777058741bf97p-26, 0x1.452ea00945a70p-26, -0x1.f6938829664f1p-29, 0x1.a5a1f3a2a293ep-31, -0x1.994e736de8ef8p-33, 0x1.88ae5c83467bcp-35, -0x1.75329361f19bbp-37, 0x1.643c7a49b7f43p-39, -0x1.55480c70f5929p-41, 0x1.47c1c44c1487ep-43};
        return nearZero((a - 0x1.fa9534d98569cp+1) - -0x1.f06ae7804384ep-54, c);
    }
    if (std::fabs(a - 7.086051060301773) < 0.5) {
        static const double c[] = {0x1.334cca0697a5bp-2, -0x1.5aef611fc4d57p-6, -0x1.8969c64cbf452p-5, 0x1.b2f14a95527cbp-9, 0x1.1d35e85fde2a3p-9, -0x1.26dd71e391c8bp-13, -0x1.8177e4fe52324p-15, 0x1.6a9227352f96ap-19, 0x1.34aa7573ef14ep-21, -0x1.0a2814d7ac448p-25, -0x1.442a3d3359ad9p-28, 0x1.fa6c509566c72p-33, 0x1.f14e5584823dbp-36, -0x1.714c292be3936p-40, -0x1.0679cd5855172p-43};
        return nearZero((a - 0x1.c581dc4e72103p+2) - -0x1.9774a495f56cfp-54, c);
    }
    return ::y0(x);
}
inline double bessel_y1(double x) {
    const double a = x;
    if (std::fabs(a - 2.197141326031017) < 0.4) {
        static const double c[] = {0x1.0aa48442f014bp-1, -0x1.e56f82217b8f1p-4, -0x1.0d2af4e932386p-5, -0x1.3a6dec37290aap-8, 0x1.e671c7d1196fdp-8, -0x1.5429dc5a45612p-9, 0x1.17ab4afac0735p-10, -0x1.0b2d877d5a29cp-11, 0x1.eea7bbb907646p-13, -0x1.c3fae3b0ad706p-14, 0x1.9d174c9ccecd9p-15, -0x1.7956ad3fe9783p-16, 0x1.5865d11ebb14dp-17, -0x1.3a27f1fd4ac6ep-18, 0x1.1e742c1cf6acbp-19, -0x1.051d134cb0a72p-20, 0x1.dbea846629267p-22, -0x1.b1a1682f5eb1fp-23, 0x1.8b0b08d8ccddfp-24, -0x1.67d8a7cc18981p-25, 0x1.47c0e174bc402p-26, -0x1.2a7fb50d94c09p-27, 0x1.0fd661ade45f0p-28, -0x1.ef1655b283bcap-30};
        return nearZero((a - 0x1.193bed4dff243p+1) - -0x1.bd1e50d219bfdp-55, c);
    }
    if (std::fabs(a - 5.429681040794135) < 0.5) {
        static const double c[] = {-0x1.5c7c556f0c19ap-2, 0x1.00b9f8571ca1fp-5, 0x1.a15d92dfe3e27p-5, -0x1.10a329e2c23fap-8, -0x1.1be6db9923acfp-9, 0x1.337c7e138f484p-13, 0x1.85b940eb607f9p-15, -0x1.80619147b78f2p-19, -0x1.255e6cf70cf33p-21, 0x1.b62cd02014989p-26, 0x1.80b1aac007d1dp-28, -0x1.a7ee05a568fe6p-32, 0x1.4065ca5f23bb5p-39, -0x1.3847684c7da93p-38, 0x1.4980895b5067ap-40, -0x1.c00f7d6be89d7p-43, 0x1.402fd58efd6fdp-45};
        return nearZero((a - 0x1.5b7fe4e87b02ep+2) - 0x1.dfe7bac228e8cp-52, c);
    }
    return ::y1(x);
}
}  // namespace mathfn
}  // namespace s2c

#define S2C_MF1(NAME)                                                                             \
    template <class = void> inline double NAME(double x) { return s2c::mathfn::NAME(x); }         \
    template <class = void> inline float NAME##f(float x) { return float(s2c::mathfn::NAME(double(x))); }
S2C_MF1(erfinv) S2C_MF1(erfcinv) S2C_MF1(normcdfinv) S2C_MF1(erfcx) S2C_MF1(cyl_bessel_i0) S2C_MF1(cyl_bessel_i1)
#undef S2C_MF1
template <class = void> inline double rcbrt(double x) { return s2c::mathfn::rcbrt(x); }
template <class = void> inline double exp10(double x) { return std::pow(10.0, x); }
template <class = void> inline void sincospi(double x, double* s, double* c) { s2c::mathfn::sincospi(x, s, c); }
template <class = void> inline void sincospi(float x, float* s, float* c) { double a, b; s2c::mathfn::sincospi(x, &a, &b); *s = float(a); *c = float(b); }
template <class = void> inline void sincos(float x, float* s, float* c) { *s = std::sin(x); *c = std::cos(x); }
// Bessel functions in float through the C library's double versions (their error near a zero is far below a float's ulp)
template <class = void> inline float j0f(float x) { return float(::j0(double(x))); }
template <class = void> inline float j1f(float x) { return float(::j1(double(x))); }
template <class = void> inline float jnf(int n, float x) { return n < 0 ? std::numeric_limits<float>::quiet_NaN() : float(::jn(n, double(x))); }
template <class = void> inline float y0f(float x) { return float(::y0(double(x))); }
template <class = void> inline float y1f(float x) { return float(::y1(double(x))); }
template <class = void> inline float ynf(int n, float x) { return n < 0 ? std::numeric_limits<float>::quiet_NaN() : float(::yn(n, double(x))); }
// w31fp: the names that s2cc writes in device code for the C library's erf, j0, j1, y0 and y1 (deviceMathW31fp): the double
// versions above; float arguments of erf stay with the C library's float version. Host code keeps the C library.
inline double __s2c_dev_erf(double x) { return s2c::mathfn::erf(x); }
inline float __s2c_dev_erf(float x) { return std::erf(x); }
inline long double __s2c_dev_erf(long double x) { return std::erf(x); }
template <class T> inline typename std::enable_if<std::is_integral<T>::value, double>::type __s2c_dev_erf(T x) { return s2c::mathfn::erf(double(x)); }
inline double __s2c_dev_j0(double x) { return s2c::mathfn::bessel_j0(x); }
inline double __s2c_dev_j1(double x) { return s2c::mathfn::bessel_j1(x); }
inline double __s2c_dev_y0(double x) { return s2c::mathfn::bessel_y0(x); }
inline double __s2c_dev_y1(double x) { return s2c::mathfn::bessel_y1(x); }
// Norms. norm and rnorm take the number of elements first, as in CUDA.
#define S2C_NORM(SFX, T)                                                                                                                    \
    template <class = void> inline T rhypot##SFX(T a, T b) { const T v[2] = {a, b}; return T(s2c::mathfn::norm(v, 2, true)); }             \
    template <class = void> inline T norm3d##SFX(T a, T b, T c) { const T v[3] = {a, b, c}; return T(s2c::mathfn::norm(v, 3, false)); }    \
    template <class = void> inline T rnorm3d##SFX(T a, T b, T c) { const T v[3] = {a, b, c}; return T(s2c::mathfn::norm(v, 3, true)); }    \
    template <class = void> inline T norm4d##SFX(T a, T b, T c, T d) { const T v[4] = {a, b, c, d}; return T(s2c::mathfn::norm(v, 4, false)); }  \
    template <class = void> inline T rnorm4d##SFX(T a, T b, T c, T d) { const T v[4] = {a, b, c, d}; return T(s2c::mathfn::norm(v, 4, true)); }  \
    template <class = void> inline T norm##SFX(int dim, const T* p) { return T(s2c::mathfn::norm(p, dim, false)); }                        \
    template <class = void> inline T rnorm##SFX(int dim, const T* p) { return T(s2c::mathfn::norm(p, dim, true)); }
S2C_NORM(, double) S2C_NORM(f, float)
#undef S2C_NORM
