// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA shim (w16): a small part of cuSPARSE, written for SSD2CUDA. The generic API for a CSR matrix times
// a dense vector (cusparseSpMV, float or double, 32- or 64-bit indices, base 0 or 1, A or its transpose) and
// the handle and descriptor calls around it. The work runs on the host (s2c_hostlib.h), summed in double.
// w16c: in GPU mode, the float CSR case with 32-bit indices and no transpose runs as a Metal kernel instead.
#pragma once
#ifndef CUSPARSEAPI
#define CUSPARSEAPI
#define CUSPARSE_H_

#include "s2c_hostlib.h"
#include "library_types.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

typedef enum {
    CUSPARSE_STATUS_SUCCESS = 0,
    CUSPARSE_STATUS_NOT_INITIALIZED = 1,
    CUSPARSE_STATUS_ALLOC_FAILED = 2,
    CUSPARSE_STATUS_INVALID_VALUE = 3,
    CUSPARSE_STATUS_ARCH_MISMATCH = 4,
    CUSPARSE_STATUS_MAPPING_ERROR = 5,
    CUSPARSE_STATUS_EXECUTION_FAILED = 6,
    CUSPARSE_STATUS_INTERNAL_ERROR = 7,
    CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED = 8,
    CUSPARSE_STATUS_ZERO_PIVOT = 9,
    CUSPARSE_STATUS_NOT_SUPPORTED = 10,
    CUSPARSE_STATUS_INSUFFICIENT_RESOURCES = 11
} cusparseStatus_t;
typedef enum { CUSPARSE_POINTER_MODE_HOST = 0, CUSPARSE_POINTER_MODE_DEVICE = 1 } cusparsePointerMode_t;
typedef enum { CUSPARSE_OPERATION_NON_TRANSPOSE = 0, CUSPARSE_OPERATION_TRANSPOSE = 1,
               CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE = 2 } cusparseOperation_t;
typedef enum { CUSPARSE_INDEX_BASE_ZERO = 0, CUSPARSE_INDEX_BASE_ONE = 1 } cusparseIndexBase_t;
typedef enum { CUSPARSE_INDEX_16U = 1, CUSPARSE_INDEX_32I = 2, CUSPARSE_INDEX_64I = 3 } cusparseIndexType_t;
typedef enum { CUSPARSE_MATRIX_TYPE_GENERAL = 0, CUSPARSE_MATRIX_TYPE_SYMMETRIC = 1, CUSPARSE_MATRIX_TYPE_HERMITIAN = 2,
               CUSPARSE_MATRIX_TYPE_TRIANGULAR = 3 } cusparseMatrixType_t;
typedef enum { CUSPARSE_FILL_MODE_LOWER = 0, CUSPARSE_FILL_MODE_UPPER = 1 } cusparseFillMode_t;
typedef enum { CUSPARSE_DIAG_TYPE_NON_UNIT = 0, CUSPARSE_DIAG_TYPE_UNIT = 1 } cusparseDiagType_t;
typedef enum { CUSPARSE_SPMV_ALG_DEFAULT = 0, CUSPARSE_SPMV_CSR_ALG1 = 2, CUSPARSE_SPMV_CSR_ALG2 = 3,
               CUSPARSE_SPMV_COO_ALG1 = 1, CUSPARSE_SPMV_COO_ALG2 = 4, CUSPARSE_SPMV_SELL_ALG1 = 5 } cusparseSpMVAlg_t;
#define CUSPARSE_MV_ALG_DEFAULT CUSPARSE_SPMV_ALG_DEFAULT
#define CUSPARSE_CSRMV_ALG1 CUSPARSE_SPMV_CSR_ALG1
#define CUSPARSE_CSRMV_ALG2 CUSPARSE_SPMV_CSR_ALG2

struct cusparseContext {
    cudaStream_t stream = 0;
    cusparsePointerMode_t mode = CUSPARSE_POINTER_MODE_HOST;
    float* scratch = nullptr;   // w16c: a GPU buffer to bind where a kernel takes a scalar by value
};
typedef struct cusparseContext* cusparseHandle_t;
struct cusparseMatDescr {
    cusparseMatrixType_t type = CUSPARSE_MATRIX_TYPE_GENERAL;
    cusparseIndexBase_t base = CUSPARSE_INDEX_BASE_ZERO;
    cusparseFillMode_t fill = CUSPARSE_FILL_MODE_LOWER;
    cusparseDiagType_t diag = CUSPARSE_DIAG_TYPE_NON_UNIT;
};
typedef struct cusparseMatDescr* cusparseMatDescr_t;
struct cusparseSpMatDescr {
    int64_t rows = 0, cols = 0, nnz = 0;
    void* rowOffsets = nullptr;
    void* colInd = nullptr;
    void* values = nullptr;
    cusparseIndexType_t rowType = CUSPARSE_INDEX_32I, colType = CUSPARSE_INDEX_32I;
    cusparseIndexBase_t base = CUSPARSE_INDEX_BASE_ZERO;
    cudaDataType valueType = CUDA_R_32F;
};
typedef struct cusparseSpMatDescr* cusparseSpMatDescr_t;
typedef const struct cusparseSpMatDescr* cusparseConstSpMatDescr_t;
struct cusparseDnVecDescr {
    int64_t size = 0;
    void* values = nullptr;
    cudaDataType valueType = CUDA_R_32F;
};
typedef struct cusparseDnVecDescr* cusparseDnVecDescr_t;
typedef const struct cusparseDnVecDescr* cusparseConstDnVecDescr_t;

inline cusparseStatus_t cusparseCreate(cusparseHandle_t* h) {
    if (!h) return CUSPARSE_STATUS_INVALID_VALUE;
    *h = new cusparseContext();
    return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseDestroy(cusparseHandle_t h) {
    if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
    cudaDeviceSynchronize();
    if (h->scratch) cudaFree(h->scratch);
    delete h;
    return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseGetVersion(cusparseHandle_t, int* v) { if (v) *v = 12500; return CUSPARSE_STATUS_SUCCESS; }
inline cusparseStatus_t cusparseSetStream(cusparseHandle_t h, cudaStream_t s) {
    if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
    h->stream = s;
    return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseGetStream(cusparseHandle_t h, cudaStream_t* s) {
    if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
    if (s) *s = h->stream;
    return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSetPointerMode(cusparseHandle_t h, cusparsePointerMode_t m) {
    if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
    h->mode = m;
    return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseGetPointerMode(cusparseHandle_t h, cusparsePointerMode_t* m) {
    if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
    if (m) *m = h->mode;
    return CUSPARSE_STATUS_SUCCESS;
}
inline const char* cusparseGetErrorName(cusparseStatus_t s) {
    switch (s) {
        case CUSPARSE_STATUS_SUCCESS: return "CUSPARSE_STATUS_SUCCESS";
        case CUSPARSE_STATUS_NOT_INITIALIZED: return "CUSPARSE_STATUS_NOT_INITIALIZED";
        case CUSPARSE_STATUS_INVALID_VALUE: return "CUSPARSE_STATUS_INVALID_VALUE";
        case CUSPARSE_STATUS_NOT_SUPPORTED: return "CUSPARSE_STATUS_NOT_SUPPORTED";
        default: return "CUSPARSE_STATUS_INTERNAL_ERROR";
    }
}
inline const char* cusparseGetErrorString(cusparseStatus_t s) { return cusparseGetErrorName(s); }

inline cusparseStatus_t cusparseCreateMatDescr(cusparseMatDescr_t* d) {
    if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
    *d = new cusparseMatDescr();
    return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseDestroyMatDescr(cusparseMatDescr_t d) { delete d; return CUSPARSE_STATUS_SUCCESS; }
inline cusparseStatus_t cusparseSetMatType(cusparseMatDescr_t d, cusparseMatrixType_t t) {
    if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
    d->type = t;
    return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseMatrixType_t cusparseGetMatType(const cusparseMatDescr_t d) { return d->type; }
inline cusparseStatus_t cusparseSetMatIndexBase(cusparseMatDescr_t d, cusparseIndexBase_t b) {
    if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
    d->base = b;
    return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseIndexBase_t cusparseGetMatIndexBase(const cusparseMatDescr_t d) { return d->base; }
inline cusparseStatus_t cusparseSetMatFillMode(cusparseMatDescr_t d, cusparseFillMode_t f) {
    if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
    d->fill = f;
    return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSetMatDiagType(cusparseMatDescr_t d, cusparseDiagType_t t) {
    if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
    d->diag = t;
    return CUSPARSE_STATUS_SUCCESS;
}

inline cusparseStatus_t cusparseCreateCsr(cusparseSpMatDescr_t* m, int64_t rows, int64_t cols, int64_t nnz, void* rowOffsets,
                                          void* colInd, void* values, cusparseIndexType_t rowType, cusparseIndexType_t colType,
                                          cusparseIndexBase_t base, cudaDataType valueType) {
    if (!m || rows < 0 || cols < 0 || nnz < 0) return CUSPARSE_STATUS_INVALID_VALUE;
    if ((rowType != CUSPARSE_INDEX_32I && rowType != CUSPARSE_INDEX_64I) || (colType != CUSPARSE_INDEX_32I && colType != CUSPARSE_INDEX_64I))
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    if (valueType != CUDA_R_32F && valueType != CUDA_R_64F) return CUSPARSE_STATUS_NOT_SUPPORTED;
    cusparseSpMatDescr* d = new cusparseSpMatDescr();
    d->rows = rows; d->cols = cols; d->nnz = nnz;
    d->rowOffsets = rowOffsets; d->colInd = colInd; d->values = values;
    d->rowType = rowType; d->colType = colType; d->base = base; d->valueType = valueType;
    *m = d;
    return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseDestroySpMat(cusparseConstSpMatDescr_t m) { delete m; return CUSPARSE_STATUS_SUCCESS; }
inline cusparseStatus_t cusparseCsrSetPointers(cusparseSpMatDescr_t m, void* rowOffsets, void* colInd, void* values) {
    if (!m) return CUSPARSE_STATUS_INVALID_VALUE;
    m->rowOffsets = rowOffsets; m->colInd = colInd; m->values = values;
    return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSpMatGetSize(cusparseConstSpMatDescr_t m, int64_t* rows, int64_t* cols, int64_t* nnz) {
    if (!m) return CUSPARSE_STATUS_INVALID_VALUE;
    if (rows) *rows = m->rows;
    if (cols) *cols = m->cols;
    if (nnz) *nnz = m->nnz;
    return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseCreateDnVec(cusparseDnVecDescr_t* v, int64_t size, void* values, cudaDataType valueType) {
    if (!v || size < 0) return CUSPARSE_STATUS_INVALID_VALUE;
    if (valueType != CUDA_R_32F && valueType != CUDA_R_64F) return CUSPARSE_STATUS_NOT_SUPPORTED;
    cusparseDnVecDescr* d = new cusparseDnVecDescr();
    d->size = size; d->values = values; d->valueType = valueType;
    *v = d;
    return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseDestroyDnVec(cusparseConstDnVecDescr_t v) { delete v; return CUSPARSE_STATUS_SUCCESS; }
inline cusparseStatus_t cusparseDnVecGetValues(cusparseDnVecDescr_t v, void** values) {
    if (!v || !values) return CUSPARSE_STATUS_INVALID_VALUE;
    *values = v->values;
    return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseDnVecSetValues(cusparseDnVecDescr_t v, void* values) {
    if (!v) return CUSPARSE_STATUS_INVALID_VALUE;
    v->values = values;
    return CUSPARSE_STATUS_SUCCESS;
}

namespace s2c_sparse {
inline int64_t index(const void* p, cusparseIndexType_t t, int64_t i) {
    return t == CUSPARSE_INDEX_64I ? static_cast<const int64_t*>(p)[i] : int64_t(static_cast<const int32_t*>(p)[i]);
}
inline double value(const void* p, cudaDataType t, int64_t i) {
    return t == CUDA_R_64F ? static_cast<const double*>(p)[i] : double(static_cast<const float*>(p)[i]);
}
inline void store(void* p, cudaDataType t, int64_t i, double v) {
    if (t == CUDA_R_64F) static_cast<double*>(p)[i] = v;
    else static_cast<float*>(p)[i] = float(v);
}
// A scalar of the compute type: a host pointer is read now, a device pointer when the work runs.
struct Scalar {
    double value;
    const void* ptr;
    cudaDataType type;
    double get() const { return ptr ? s2c_sparse::value(ptr, type, 0) : value; }
};
inline Scalar scalar(cusparseHandle_t h, const void* p, cudaDataType t) {
    if (h->mode == CUSPARSE_POINTER_MODE_HOST) return Scalar{s2c_sparse::value(p, t, 0), nullptr, t};
    return Scalar{0.0, p, t};
}
}  // namespace s2c_sparse


// ---- w16c: the GPU version of y = alpha * A * x + beta * y (CSR, float, 32-bit indices, A not transposed) ----
// One thread per row. Registered and launched as in s2c_hostlib.h. SSD2CUDA_CUSPARSE=host keeps it on the host.
namespace s2c_sparse {
inline const char* gpuSource() {
    return R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void s2c_sparse_csrmv(device const int* rowOff [[buffer(0)]], device const int* colInd [[buffer(1)]],
                             device const float* val [[buffer(2)]], device const float* x [[buffer(3)]], device float* y [[buffer(4)]],
                             device const float* aP [[buffer(5)]], device const float* bP [[buffer(6)]], constant float& aV [[buffer(7)]],
                             constant float& bV [[buffer(8)]], constant uint& useP [[buffer(9)]], constant uint& rows [[buffer(10)]],
                             constant int& base [[buffer(11)]],
                             uint3 tid [[thread_position_in_threadgroup]], uint3 bid [[threadgroup_position_in_grid]],
                             uint3 bdim [[threads_per_threadgroup]]) {
    const uint r = bid.x * bdim.x + tid.x;
    if (r >= rows) return;
    const float a = useP ? aP[0] : aV, b = useP ? bP[0] : bV;
    float s = 0.0f;
    for (int k = rowOff[r] - base, e = rowOff[r + 1] - base; k < e; ++k) s += val[k] * x[colInd[k] - base];
    y[r] = a * s + (b == 0.0f ? 0.0f : b * y[r]);
}
)MSL";
}
inline s2c::Program gpuProgram(gpuSource(), "s2c_cusparse_w16c.metal");
inline bool trace() { static const bool t = std::getenv("SSD2CUDA_CUSPARSE_TRACE") != nullptr; return t; }
inline bool gpuSpMV(cusparseHandle_t h, cusparseOperation_t op, const void* alpha, const cusparseSpMatDescr& m,
                    const cusparseDnVecDescr& x, const void* beta, const cusparseDnVecDescr& y, cudaDataType computeType) {
    if (op != CUSPARSE_OPERATION_NON_TRANSPOSE || computeType != CUDA_R_32F || m.valueType != CUDA_R_32F || x.valueType != CUDA_R_32F ||
        y.valueType != CUDA_R_32F || m.rowType != CUSPARSE_INDEX_32I || m.colType != CUSPARSE_INDEX_32I || m.rows > 0x7fffffff)
        return false;
    if (!s2c_hostlib::gpuOn("SSD2CUDA_CUSPARSE")) return false;
    if (!h->scratch && cudaMalloc(reinterpret_cast<void**>(&h->scratch), 16 * sizeof(float)) != cudaSuccess) { h->scratch = nullptr; return false; }
    using s2c_hostlib::word;
    const bool hostMode = h->mode == CUSPARSE_POINTER_MODE_HOST;
    const void* aP = hostMode ? static_cast<const void*>(h->scratch) : alpha;
    const void* bP = hostMode ? static_cast<const void*>(h->scratch) : beta;
    const float aV = hostMode ? *static_cast<const float*>(alpha) : 0.0f, bV = hostMode ? *static_cast<const float*>(beta) : 0.0f;
    return s2c_hostlib::launch("s2c_sparse_csrmv", "(see cusparse.h)", h->stream, unsigned(m.rows),
                               {m.rowOffsets, m.colInd, m.values, x.values, y.values, aP, bP},
                               {word(aV), word(bV), hostMode ? 0u : 1u, unsigned(m.rows), word(m.base == CUSPARSE_INDEX_BASE_ONE ? 1 : 0)});
}
}  // namespace s2c_sparse

inline cusparseStatus_t cusparseSpMV_bufferSize(cusparseHandle_t h, cusparseOperation_t, const void*, cusparseConstSpMatDescr_t,
                                                cusparseConstDnVecDescr_t, const void*, cusparseDnVecDescr_t, cudaDataType,
                                                cusparseSpMVAlg_t, size_t* bufferSize) {
    if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
    if (!bufferSize) return CUSPARSE_STATUS_INVALID_VALUE;
    *bufferSize = 16;   // no work space is needed; a small non-zero size keeps cudaMalloc(…, size) meaningful
    return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSpMV_preprocess(cusparseHandle_t h, cusparseOperation_t, const void*, cusparseConstSpMatDescr_t,
                                                cusparseConstDnVecDescr_t, const void*, cusparseDnVecDescr_t, cudaDataType,
                                                cusparseSpMVAlg_t, void*) {
    return h ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_NOT_INITIALIZED;
}
// y = alpha * op(A) * x + beta * y
inline cusparseStatus_t cusparseSpMV(cusparseHandle_t h, cusparseOperation_t op, const void* alpha, cusparseConstSpMatDescr_t A,
                                     cusparseConstDnVecDescr_t X, const void* beta, cusparseDnVecDescr_t Y, cudaDataType computeType,
                                     cusparseSpMVAlg_t, void*) {
    if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
    if (!A || !X || !Y || !alpha || !beta) return CUSPARSE_STATUS_INVALID_VALUE;
    if (computeType != CUDA_R_32F && computeType != CUDA_R_64F) return CUSPARSE_STATUS_NOT_SUPPORTED;
    const bool t = op != CUSPARSE_OPERATION_NON_TRANSPOSE;
    if (X->size != (t ? A->rows : A->cols) || Y->size != (t ? A->cols : A->rows)) return CUSPARSE_STATUS_INVALID_VALUE;
    const s2c_sparse::Scalar a = s2c_sparse::scalar(h, alpha, computeType), b = s2c_sparse::scalar(h, beta, computeType);
    const cusparseSpMatDescr m = *A;   // the descriptor's pointers as they are now
    const cusparseDnVecDescr x = *X, y = *Y;
    if (s2c_sparse::gpuSpMV(h, op, alpha, m, x, beta, y, computeType)) {   // w16c
        if (s2c_sparse::trace()) std::fprintf(stderr, "s2c cusparse: SpMV on the GPU\n");
        return CUSPARSE_STATUS_SUCCESS;
    }
    if (s2c_sparse::trace()) std::fprintf(stderr, "s2c cusparse: SpMV on the host\n");
    s2c_hostlib::run(h->stream, [=] {
        using namespace s2c_sparse;
        const double av = a.get(), bv = b.get();
        const int64_t base = m.base == CUSPARSE_INDEX_BASE_ONE ? 1 : 0;
        if (!t) {
            for (int64_t r = 0; r < m.rows; ++r) {
                double s = 0;
                for (int64_t k = index(m.rowOffsets, m.rowType, r) - base, e = index(m.rowOffsets, m.rowType, r + 1) - base; k < e; ++k)
                    s += value(m.values, m.valueType, k) * value(x.values, x.valueType, index(m.colInd, m.colType, k) - base);
                store(y.values, y.valueType, r, av * s + (bv == 0.0 ? 0.0 : bv * value(y.values, y.valueType, r)));
            }
        } else {
            std::vector<double> acc(size_t(m.cols), 0.0);
            for (int64_t r = 0; r < m.rows; ++r) {
                const double xr = value(x.values, x.valueType, r);
                for (int64_t k = index(m.rowOffsets, m.rowType, r) - base, e = index(m.rowOffsets, m.rowType, r + 1) - base; k < e; ++k)
                    acc[size_t(index(m.colInd, m.colType, k) - base)] += value(m.values, m.valueType, k) * xr;
            }
            for (int64_t c = 0; c < m.cols; ++c)
                store(y.values, y.valueType, c, av * acc[size_t(c)] + (bv == 0.0 ? 0.0 : bv * value(y.values, y.valueType, c)));
        }
    });
    return CUSPARSE_STATUS_SUCCESS;
}
#endif  // CUSPARSEAPI
