// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
#pragma once
// SSD2CUDA w14: cuda::std::identity and cuda::std::tuple for host code (libcu++ subset).
#include <functional>
#include <tuple>
#include <utility>
namespace cuda { namespace std {
using ::std::tuple; using ::std::get; using ::std::make_tuple; using ::std::pair; using ::std::plus; using ::std::minus; using ::std::less; using ::std::greater;
struct identity { template <class T> constexpr T&& operator()(T&& t) const noexcept { return static_cast<T&&>(t); } };
} }
