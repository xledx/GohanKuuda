// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA shim: the host API of cuRAND (curandCreateGenerator, curandGenerate*), written for SSD2CUDA.
// Every generator type is served by one XORWOW stream (curand_kernel.h): the numbers are valid random
// numbers but NOT the same as NVIDIA's cuRAND gives for the same seed, and quasi-random generators
// (Sobol) are not provided. Memory is shared between the CPU and the GPU here, so a "device" generator
// writes straight into the cudaMalloc'ed buffer.
#pragma once
#define CURAND_H_   // helper_cuda.h then also knows curandStatus_t

#include "s2c_runtime.h"

#include <cstddef>

enum curandStatus {
    CURAND_STATUS_SUCCESS = 0,
    CURAND_STATUS_VERSION_MISMATCH = 100,
    CURAND_STATUS_NOT_INITIALIZED = 101,
    CURAND_STATUS_ALLOCATION_FAILED = 102,
    CURAND_STATUS_TYPE_ERROR = 103,
    CURAND_STATUS_OUT_OF_RANGE = 104,
    CURAND_STATUS_LENGTH_NOT_MULTIPLE = 105,
    CURAND_STATUS_DOUBLE_PRECISION_REQUIRED = 106,
    CURAND_STATUS_LAUNCH_FAILURE = 201,
    CURAND_STATUS_PREEXISTING_FAILURE = 202,
    CURAND_STATUS_INITIALIZATION_FAILED = 203,
    CURAND_STATUS_ARCH_MISMATCH = 204,
    CURAND_STATUS_INTERNAL_ERROR = 999,
};
typedef enum curandStatus curandStatus_t;

enum curandRngType {
    CURAND_RNG_TEST = 0,
    CURAND_RNG_PSEUDO_DEFAULT = 100,
    CURAND_RNG_PSEUDO_XORWOW = 101,
    CURAND_RNG_PSEUDO_MRG32K3A = 121,
    CURAND_RNG_PSEUDO_MTGP32 = 141,
    CURAND_RNG_PSEUDO_MT19937 = 142,
    CURAND_RNG_PSEUDO_PHILOX4_32_10 = 161,
    CURAND_RNG_QUASI_DEFAULT = 200,
    CURAND_RNG_QUASI_SOBOL32 = 201,
    CURAND_RNG_QUASI_SCRAMBLED_SOBOL32 = 202,
    CURAND_RNG_QUASI_SOBOL64 = 203,
    CURAND_RNG_QUASI_SCRAMBLED_SOBOL64 = 204,
};
typedef enum curandRngType curandRngType_t;

struct curandGenerator_st;
typedef struct curandGenerator_st* curandGenerator_t;

#include "curand_kernel.h"

enum curandOrdering {   // w14
    CURAND_ORDERING_PSEUDO_BEST = 100,
    CURAND_ORDERING_PSEUDO_DEFAULT = 101,
    CURAND_ORDERING_PSEUDO_SEEDED = 102,
    CURAND_ORDERING_PSEUDO_LEGACY = 103,
    CURAND_ORDERING_PSEUDO_DYNAMIC = 104,
    CURAND_ORDERING_QUASI_DEFAULT = 201,
};
typedef enum curandOrdering curandOrdering_t;

struct curandGenerator_st {
    int type = CURAND_RNG_PSEUDO_DEFAULT;   // w14: Sobol for the quasi-random types
    unsigned int dims = 1;                  // w14: Sobol dimensions
    curandStateXORWOW_t state;
    unsigned long long seed = 0, offset = 0;
    bool fresh = false;   // state matches seed and offset
    curandStateXORWOW_t& ready() {
        if (!fresh) curand_init(seed, 0, offset, &state), fresh = true;
        return state;
    }
};

inline curandStatus_t curandCreateGenerator(curandGenerator_t* gen, curandRngType_t type) {
    if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
    // w14: Sobol (32 and 64 bits); the scrambled ones are not here
    if (type == CURAND_RNG_QUASI_SCRAMBLED_SOBOL32 || type == CURAND_RNG_QUASI_SCRAMBLED_SOBOL64) return CURAND_STATUS_TYPE_ERROR;
    *gen = new curandGenerator_st;
    (*gen)->type = type == CURAND_RNG_QUASI_DEFAULT ? CURAND_RNG_QUASI_SOBOL32 : type;
    return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandCreateGeneratorHost(curandGenerator_t* gen, curandRngType_t type) {
    return curandCreateGenerator(gen, type);
}
inline curandStatus_t curandDestroyGenerator(curandGenerator_t gen) {
    delete gen;
    return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandSetPseudoRandomGeneratorSeed(curandGenerator_t gen, unsigned long long seed) {
    if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
    gen->seed = seed;
    gen->fresh = false;
    return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandSetGeneratorOffset(curandGenerator_t gen, unsigned long long offset) {
    if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
    gen->offset = offset;
    gen->fresh = false;
    return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandSetStream(curandGenerator_t gen, cudaStream_t) {
    return gen ? CURAND_STATUS_SUCCESS : CURAND_STATUS_NOT_INITIALIZED;
}
inline curandStatus_t curandGenerateSeeds(curandGenerator_t gen) {
    if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
    gen->ready();
    return CURAND_STATUS_SUCCESS;
}

// w14: Sobol. Results are ordered by dimension (CURAND_ORDERING_QUASI_DEFAULT): n / dims values of dimension 0, then of 1, ...
inline bool __s2c_quasi(curandGenerator_t gen) { return gen->type >= CURAND_RNG_QUASI_DEFAULT; }
template <typename Out, typename F> inline curandStatus_t __s2c_sobol_fill(curandGenerator_t gen, Out* out, size_t n, F convert) {
    if (n % gen->dims) return CURAND_STATUS_LENGTH_NOT_MULTIPLE;
    cudaDeviceSynchronize();
    const size_t per = n / gen->dims;
    const bool b64 = gen->type == CURAND_RNG_QUASI_SOBOL64;
    for (unsigned int d = 0; d < gen->dims; ++d) {
        if (b64) {
            unsigned long long v[64]; __s2c_sobol_directions<unsigned long long, 64>(int(d), v);
            curandStateSobol64_t st; curand_init(v, gen->offset, &st);
            for (size_t i = 0; i < per; ++i) out[d * per + i] = convert(double(curand(&st)) * 5.4210108624275222e-20 + 5.4210108624275222e-20 / 2.0, (unsigned int)0);
        } else {
            unsigned int v[32]; __s2c_sobol_directions<unsigned int, 32>(int(d), v);
            curandStateSobol32_t st; curand_init(v, (unsigned int)gen->offset, &st);
            for (size_t i = 0; i < per; ++i) { const unsigned int x = curand(&st); out[d * per + i] = convert(x * 2.3283064365386963e-10 + 2.3283064365386963e-10 / 2.0, x); }
        }
    }
    gen->offset += per;   // the next call goes on along the sequence
    return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandSetQuasiRandomGeneratorDimensions(curandGenerator_t gen, unsigned int num_dimensions) {
    if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
    if (num_dimensions < 1 || num_dimensions > S2C_SOBOL_DIMENSIONS) return CURAND_STATUS_OUT_OF_RANGE;
    gen->dims = num_dimensions;
    return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandSetGeneratorOrdering(curandGenerator_t gen, curandOrdering_t order) {
    if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
    if (__s2c_quasi(gen) ? order != CURAND_ORDERING_QUASI_DEFAULT : order == CURAND_ORDERING_QUASI_DEFAULT) return CURAND_STATUS_OUT_OF_RANGE;
    return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandGetDirectionVectors32(curandDirectionVectors32_t** vectors, curandDirectionVectorSet_t set) {
    if (!vectors || set != CURAND_DIRECTION_VECTORS_32_JOEKUO6) return CURAND_STATUS_OUT_OF_RANGE;
    static curandDirectionVectors32_t table[S2C_SOBOL_DIMENSIONS];
    static bool made = false;
    if (!made) { for (int d = 0; d < S2C_SOBOL_DIMENSIONS; ++d) __s2c_sobol_directions<unsigned int, 32>(d, table[d]); made = true; }
    *vectors = table;
    return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandGetDirectionVectors64(curandDirectionVectors64_t** vectors, curandDirectionVectorSet_t set) {
    if (!vectors || set != CURAND_DIRECTION_VECTORS_64_JOEKUO6) return CURAND_STATUS_OUT_OF_RANGE;
    static curandDirectionVectors64_t table[S2C_SOBOL_DIMENSIONS];
    static bool made = false;
    if (!made) { for (int d = 0; d < S2C_SOBOL_DIMENSIONS; ++d) __s2c_sobol_directions<unsigned long long, 64>(d, table[d]); made = true; }
    *vectors = table;
    return CURAND_STATUS_SUCCESS;
}

inline curandStatus_t curandGenerate(curandGenerator_t gen, unsigned int* out, size_t n) {
    if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
    if (__s2c_quasi(gen)) {
        if (gen->type == CURAND_RNG_QUASI_SOBOL64) return CURAND_STATUS_TYPE_ERROR;
        return __s2c_sobol_fill(gen, out, n, [](double, unsigned int x) { return x; });
    }
    cudaDeviceSynchronize();   // kernels writing the same buffer finish first
    curandStateXORWOW_t& s = gen->ready();
    for (size_t i = 0; i < n; ++i) out[i] = curand(&s);
    return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandGenerateUniform(curandGenerator_t gen, float* out, size_t n) {
    if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
    if (__s2c_quasi(gen)) return __s2c_sobol_fill(gen, out, n, [](double u, unsigned int x) { return x ? float(x * 2.3283064e-10f + 2.3283064e-10f / 2.0f) : float(u); });
    cudaDeviceSynchronize();
    curandStateXORWOW_t& s = gen->ready();
    for (size_t i = 0; i < n; ++i) out[i] = curand_uniform(&s);
    return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandGenerateUniformDouble(curandGenerator_t gen, double* out, size_t n) {
    if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
    if (__s2c_quasi(gen)) return __s2c_sobol_fill(gen, out, n, [](double u, unsigned int) { return u; });
    cudaDeviceSynchronize();
    curandStateXORWOW_t& s = gen->ready();
    for (size_t i = 0; i < n; ++i) out[i] = curand_uniform_double(&s);
    return CURAND_STATUS_SUCCESS;
}
/// As in cuRAND, n must be even (Box-Muller makes values in pairs).
inline curandStatus_t curandGenerateNormal(curandGenerator_t gen, float* out, size_t n, float mean, float stddev) {
    if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
    if (__s2c_quasi(gen)) return CURAND_STATUS_TYPE_ERROR;   // w14: normal values from Sobol are not here
    if (n % 2) return CURAND_STATUS_LENGTH_NOT_MULTIPLE;
    cudaDeviceSynchronize();
    curandStateXORWOW_t& s = gen->ready();
    for (size_t i = 0; i < n; i += 2) {
        float2 r = curand_normal2(&s);
        out[i] = mean + stddev * r.x;
        out[i + 1] = mean + stddev * r.y;
    }
    return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandGenerateNormalDouble(curandGenerator_t gen, double* out, size_t n, double mean,
                                                 double stddev) {
    if (!gen) return CURAND_STATUS_NOT_INITIALIZED;
    if (__s2c_quasi(gen)) return CURAND_STATUS_TYPE_ERROR;   // w14
    if (n % 2) return CURAND_STATUS_LENGTH_NOT_MULTIPLE;
    cudaDeviceSynchronize();
    curandStateXORWOW_t& s = gen->ready();
    for (size_t i = 0; i < n; ++i) out[i] = mean + stddev * curand_normal_double(&s);
    return CURAND_STATUS_SUCCESS;
}
inline curandStatus_t curandGenerateLogNormal(curandGenerator_t gen, float* out, size_t n, float mean, float stddev) {
    curandStatus_t st = curandGenerateNormal(gen, out, n, mean, stddev);
    if (st == CURAND_STATUS_SUCCESS)
        for (size_t i = 0; i < n; ++i) out[i] = std::exp(out[i]);
    return st;
}
