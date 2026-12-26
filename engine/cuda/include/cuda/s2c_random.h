// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
#pragma once
// SSD2CUDA w14: <cuda/random> and <cuda/std/random> for C++ (host code and the CPU path); see s2c_random_body.inc.
#include <cmath>
#include <cstdint>
#define S2C_U32 ::std::uint32_t
#define S2C_U64 ::std::uint64_t
#define S2C_THREAD
#define S2C_MULHI64(a, b) S2C_U64((unsigned __int128)(a) * (unsigned __int128)(b) >> 64)
#define S2C_MULHI32(a, b) S2C_U32(S2C_U64(a) * S2C_U64(b) >> 32)
#define S2C_SQRTF ::sqrtf
#define S2C_LOGF ::logf
#define S2C_COSF ::cosf
typedef unsigned int uint;
#include "s2c_random_body.inc"
#undef S2C_U32
#undef S2C_U64
#undef S2C_THREAD
#undef S2C_MULHI64
#undef S2C_MULHI32
#undef S2C_SQRTF
#undef S2C_LOGF
#undef S2C_COSF
