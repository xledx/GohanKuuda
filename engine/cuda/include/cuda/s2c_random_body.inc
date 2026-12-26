// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA w14: the random number engines and distributions of <cuda/random> and <cuda/std/random> that the
// cuda-samples use, written once for Metal and for C++ (the CPU path), so both give the same numbers.
// Engines: cuda::pcg64 (PCG XSL-RR 128/64, the generator NumPy's PCG64 uses; seeding from one 64-bit number as in
// the PCG reference code, so the numbers are not libcu++'s) and cuda::std::philox4x32 (Philox 4x32-10, the key is
// the seed). Distributions (float math): uniform_real, normal (Box-Muller), poisson (counting unit exponential
// gaps), bernoulli. Their values follow the right laws; they are not bit-identical to libcu++.
namespace cuda {
namespace std {
typedef S2C_U32 uint32_t;
typedef S2C_U64 uint64_t;
}  // namespace std

class pcg64 {
public:
    typedef S2C_U64 result_type;
    explicit pcg64(S2C_U64 seed = 0xcafef00dd15ea5e5ul) {
        hi_ = lo_ = 0;
        incHi_ = 0x5851f42d4c957f2dul;
        incLo_ = 0x14057b7ef767814ful;
        step();
        S2C_U64 lo = lo_ + seed;
        hi_ += lo < lo_ ? 1u : 0u;
        lo_ = lo;
        step();
    }
    result_type operator()() {
        step();
        const S2C_U64 x = hi_ ^ lo_;
        const uint rot = uint(hi_ >> 58);
        return (x >> rot) | (x << ((64u - rot) & 63u));
    }
    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return ~S2C_U64(0); }
    void discard(S2C_U64 n) { for (S2C_U64 i = 0; i < n; ++i) step(); }
private:
    void step() {   // state = state * M + inc (mod 2^128)
        const S2C_U64 mHi = 0x2360ed051fc65da4ul, mLo = 0x4385df649fccf645ul;
        S2C_U64 lo = lo_ * mLo;
        S2C_U64 hi = S2C_MULHI64(lo_, mLo) + hi_ * mLo + lo_ * mHi;
        S2C_U64 l2 = lo + incLo_;
        hi += incHi_ + (l2 < lo ? 1u : 0u);
        hi_ = hi;
        lo_ = l2;
    }
    S2C_U64 hi_, lo_, incHi_, incLo_;
};

namespace std {
class philox4x32 {
public:
    typedef S2C_U32 result_type;
    explicit philox4x32(S2C_U32 seed = 20111115u) : k0_(seed), k1_(0), c0_(0), c1_(0), c2_(0), c3_(0), at_(4) {}
    result_type operator()() {
        if (at_ == 4) { block(); at_ = 0; }
        const S2C_U32 r = at_ == 0 ? o0_ : at_ == 1 ? o1_ : at_ == 2 ? o2_ : o3_;
        ++at_;
        return r;
    }
    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return 0xffffffffu; }
private:
    void block() {
        S2C_U32 c0 = c0_, c1 = c1_, c2 = c2_, c3 = c3_, k0 = k0_, k1 = k1_;
        for (int r = 0; r < 10; ++r) {
            const S2C_U32 hi0 = S2C_MULHI32(0xD2511F53u, c0), lo0 = 0xD2511F53u * c0;
            const S2C_U32 hi1 = S2C_MULHI32(0xCD9E8D57u, c2), lo1 = 0xCD9E8D57u * c2;
            c0 = hi1 ^ c1 ^ k0; c1 = lo1; c2 = hi0 ^ c3 ^ k1; c3 = lo0;
            k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
        }
        o0_ = c0; o1_ = c1; o2_ = c2; o3_ = c3;
        if (++c0_ == 0 && ++c1_ == 0 && ++c2_ == 0) ++c3_;
    }
    S2C_U32 k0_, k1_, c0_, c1_, c2_, c3_, o0_ = 0, o1_ = 0, o2_ = 0, o3_ = 0;
    int at_;
};

/// A float in [0, 1) from 24 high bits of one draw.
template <class G> inline float __s2c_canonical(S2C_THREAD G& g) {
    const auto x = g();
    return sizeof(x) == 8 ? float(S2C_U64(x) >> 40) * 5.9604644775390625e-08f
                          : float(S2C_U32(x) >> 8) * 5.9604644775390625e-08f;
}

template <class T = float> class uniform_real_distribution {
public:
    typedef T result_type;
    explicit uniform_real_distribution(T a = T(0), T b = T(1)) : a_(a), b_(b) {}
    template <class G> T operator()(S2C_THREAD G& g) { return a_ + (b_ - a_) * T(__s2c_canonical(g)); }
    T a() const { return a_; }
    T b() const { return b_; }
private:
    T a_, b_;
};

template <class T = float> class normal_distribution {
public:
    typedef T result_type;
    explicit normal_distribution(T mean = T(0), T stddev = T(1)) : m_(mean), s_(stddev) {}
    template <class G> T operator()(S2C_THREAD G& g) {
        const float u1 = 1.0f - __s2c_canonical(g), u2 = __s2c_canonical(g);
        const float r = S2C_SQRTF(-2.0f * S2C_LOGF(u1));
        return m_ + s_ * T(r * S2C_COSF(6.2831853071795864f * u2));
    }
private:
    T m_, s_;
};

template <class I = int> class poisson_distribution {
public:
    typedef I result_type;
    explicit poisson_distribution(float mean = 1.0f) : mean_(mean) {}
    template <class G> I operator()(S2C_THREAD G& g) {   // arrivals of a unit-rate process before time `mean`
        I k = 0;
        float t = 0.0f;
        for (;;) {
            t -= S2C_LOGF(1.0f - __s2c_canonical(g));
            if (t > mean_) return k;
            ++k;
        }
    }
    float mean() const { return mean_; }
private:
    float mean_;
};

class bernoulli_distribution {
public:
    typedef bool result_type;
    explicit bernoulli_distribution(float p = 0.5f) : p_(p) {}
    template <class G> bool operator()(S2C_THREAD G& g) { return __s2c_canonical(g) < p_; }
    float p() const { return p_; }
private:
    float p_;
};
}  // namespace std
}  // namespace cuda
