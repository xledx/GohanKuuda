// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA w14: a small Thrust for the cuda-samples. Written for SSD2CUDA; not NVIDIA's Thrust.
// Memory is shared between the CPU and the GPU here, so a device_vector keeps its elements in cudaMallocManaged
// memory (kernels read and write them through raw_pointer_cast), and the algorithms run on the CPU after the GPU's
// work so far has finished (cudaDeviceSynchronize), as Thrust's CPP back end does. They give Thrust's results
// (sort is stable here, which Thrust allows); they are not GPU-parallel.
#pragma once
#include "s2c_runtime.h"
#include "s2c_cpu.h"
#include <algorithm>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace thrust {

// Execution policies: accepted and ignored (everything runs as described above).
struct s2c_policy {};
struct device_execution_policy : s2c_policy {};
struct host_execution_policy : s2c_policy {};
static const device_execution_policy device{};
static const host_execution_policy host{};
namespace cuda { static const device_execution_policy par{}; }
static const device_execution_policy seq{};

template <class T> class device_ptr {
public:
    typedef T element_type;
    typedef T value_type;
    typedef std::ptrdiff_t difference_type;
    typedef T* pointer;
    typedef T& reference;
    typedef std::random_access_iterator_tag iterator_category;
    device_ptr() : p_(nullptr) {}
    explicit device_ptr(T* p) : p_(p) {}
    template <class U> device_ptr(const device_ptr<U>& o) : p_(o.get()) {}
    T* get() const { return p_; }
    T& operator*() const { return *p_; }
    T& operator[](std::ptrdiff_t i) const { return p_[i]; }
    T* operator->() const { return p_; }
    device_ptr& operator++() { ++p_; return *this; }
    device_ptr operator++(int) { device_ptr o = *this; ++p_; return o; }
    device_ptr& operator--() { --p_; return *this; }
    device_ptr operator--(int) { device_ptr o = *this; --p_; return o; }
    device_ptr& operator+=(std::ptrdiff_t n) { p_ += n; return *this; }
    device_ptr& operator-=(std::ptrdiff_t n) { p_ -= n; return *this; }
    device_ptr operator+(std::ptrdiff_t n) const { return device_ptr(p_ + n); }
    device_ptr operator-(std::ptrdiff_t n) const { return device_ptr(p_ - n); }
    std::ptrdiff_t operator-(const device_ptr& o) const { return p_ - o.p_; }
    bool operator==(const device_ptr& o) const { return p_ == o.p_; }
    bool operator!=(const device_ptr& o) const { return p_ != o.p_; }
    bool operator<(const device_ptr& o) const { return p_ < o.p_; }
    bool operator>(const device_ptr& o) const { return p_ > o.p_; }
    bool operator<=(const device_ptr& o) const { return p_ <= o.p_; }
    bool operator>=(const device_ptr& o) const { return p_ >= o.p_; }
private:
    T* p_;
};
template <> class device_ptr<void> {
public:
    typedef void element_type;
    device_ptr() : p_(nullptr) {}
    explicit device_ptr(void* p) : p_(p) {}
    template <class U> device_ptr(const device_ptr<U>& o) : p_((void*)o.get()) {}
    void* get() const { return p_; }
    bool operator==(const device_ptr& o) const { return p_ == o.p_; }
    bool operator!=(const device_ptr& o) const { return p_ != o.p_; }
private:
    void* p_;
};
template <class T> void swap(device_ptr<T>& a, device_ptr<T>& b) { device_ptr<T> t = a; a = b; b = t; }
inline device_ptr<void> device_malloc(std::size_t bytes) {
    void* p = nullptr;
    if (cudaMallocManaged(&p, bytes ? bytes : 1) != cudaSuccess) throw std::bad_alloc();
    return device_ptr<void>(p);
}
template <class T> device_ptr<T> device_pointer_cast(T* p) { return device_ptr<T>(p); }
template <class T> device_ptr<T> device_pointer_cast(device_ptr<T> p) { return p; }
template <class T> T* raw_pointer_cast(T* p) { return p; }
template <class T> T* raw_pointer_cast(device_ptr<T> p) { return p.get(); }
template <class T> device_ptr<T> device_malloc(std::size_t n) {
    T* p = nullptr;
    cudaMallocManaged((void**)&p, n * sizeof(T) ? n * sizeof(T) : 1);
    return device_ptr<T>(p);
}
template <class T> void device_free(device_ptr<T> p) { cudaFree(p.get()); }

/// A vector whose elements are in memory both the CPU and the GPU see. Iterators are plain pointers.
template <class T> class device_vector {
public:
    typedef T value_type;
    typedef T* iterator;
    typedef const T* const_iterator;
    typedef T& reference;
    typedef const T& const_reference;
    typedef std::size_t size_type;
    typedef device_ptr<T> pointer;
    device_vector() {}
    explicit device_vector(size_type n) { resize(n); }
    device_vector(std::initializer_list<T> l) { assign(l.begin(), l.end()); }
    device_vector(size_type n, const T& v) { resize(n, v); }
    device_vector(const device_vector& o) { assign(o.begin(), o.end()); }
    template <class It, class = typename std::iterator_traits<It>::value_type> device_vector(It a, It b) { assign(a, b); }
    template <class A> device_vector(const std::vector<T, A>& v) { assign(v.begin(), v.end()); }
    ~device_vector() { release(); }
    device_vector& operator=(const device_vector& o) { if (this != &o) assign(o.begin(), o.end()); return *this; }
    template <class A> device_vector& operator=(const std::vector<T, A>& v) { assign(v.begin(), v.end()); return *this; }
    template <class It> void assign(It a, It b) {
        cudaDeviceSynchronize();   // w17c
        std::vector<T> tmp(a, b);   // the source may be this vector's own memory, or a GPU result: copy first
        resize(tmp.size());
        std::copy(tmp.begin(), tmp.end(), data_);
    }
    void resize(size_type n, const T& v = T()) {
        if (n > cap_) {
            T* p = nullptr;
            cudaDeviceSynchronize();
            if (cudaMallocManaged((void**)&p, n * sizeof(T)) != cudaSuccess) throw std::bad_alloc();
            if (data_) std::copy(data_, data_ + size_, p);
            if (data_) cudaFree(data_);
            data_ = p;
            cap_ = n;
        }
        if (n > size_) { cudaDeviceSynchronize(); std::fill(data_ + size_, data_ + n, v); }
        size_ = n;
    }
    void clear() { size_ = 0; }
    void reserve(size_type n) { size_type s = size_; if (n > cap_) { resize(n); size_ = s; } }
    void push_back(const T& v) { resize(size_ + 1, v); }
    void pop_back() { if (size_) --size_; }
    void shrink_to_fit() {}
    void swap(device_vector& o) { std::swap(data_, o.data_); std::swap(size_, o.size_); std::swap(cap_, o.cap_); }
    size_type size() const { return size_; }
    size_type capacity() const { return cap_; }
    bool empty() const { return size_ == 0; }
    T* begin() { return data_; }
    T* end() { return data_ + size_; }
    const T* begin() const { return data_; }
    const T* end() const { return data_ + size_; }
    const T* cbegin() const { return data_; }
    const T* cend() const { return data_ + size_; }
    device_ptr<T> data() { return device_ptr<T>(data_); }
    device_ptr<const T> data() const { return device_ptr<const T>(data_); }
    T& operator[](size_type i) { cudaDeviceSynchronize(); return data_[i]; }
    const T& operator[](size_type i) const { cudaDeviceSynchronize(); return data_[i]; }
    T& front() { return (*this)[0]; }
    T& back() { return (*this)[size_ - 1]; }
    operator std::vector<T>() const { cudaDeviceSynchronize(); return std::vector<T>(data_, data_ + size_); }
private:
    void release() { if (data_) { cudaDeviceSynchronize(); cudaFree(data_); } data_ = nullptr; size_ = cap_ = 0; }
    T* data_ = nullptr;
    size_type size_ = 0, cap_ = 0;
};

template <class T, class A = std::allocator<T>> class host_vector : public std::vector<T, A> {
public:
    using std::vector<T, A>::vector;
    host_vector() {}
    host_vector(const std::vector<T, A>& v) : std::vector<T, A>(v) {}
    host_vector(const device_vector<T>& d) { cudaDeviceSynchronize(); std::vector<T, A>::assign(d.begin(), d.end()); }   // w17c: wait first
    template <class It, class = typename std::iterator_traits<It>::value_type> host_vector(It a, It b) { assign(a, b); }
    using std::vector<T, A>::assign;
    template <class It, class = typename std::iterator_traits<It>::value_type> void assign(It a, It b) { cudaDeviceSynchronize(); std::vector<T, A>::assign(a, b); }
    host_vector& operator=(const device_vector<T>& d) { cudaDeviceSynchronize(); this->assign(d.begin(), d.end()); return *this; }
};

template <class A, class B> using pair = std::pair<A, B>;
template <class A, class B> std::pair<A, B> make_pair(A a, B b) { return std::make_pair(a, b); }
template <class... T> using tuple = std::tuple<T...>;
using std::get;
using std::make_tuple;

/// Errors: never thrown here (cudaMallocManaged failing throws std::bad_alloc), present so that catch clauses compile.
class system_error : public std::runtime_error {
public:
    explicit system_error(const std::string& what) : std::runtime_error(what) {}
};

// Iterators: counting, discard, zip, transform, constant
template <class T> class counting_iterator {
public:
    typedef T value_type; typedef T reference; typedef std::ptrdiff_t difference_type; typedef const T* pointer;
    typedef std::random_access_iterator_tag iterator_category;
    counting_iterator() : v_() {}
    explicit counting_iterator(T v) : v_(v) {}
    T operator*() const { return v_; }
    T operator[](difference_type n) const { return T(v_ + n); }
    counting_iterator& operator++() { ++v_; return *this; }
    counting_iterator operator++(int) { counting_iterator o = *this; ++v_; return o; }
    counting_iterator& operator+=(difference_type n) { v_ = T(v_ + n); return *this; }
    counting_iterator operator+(difference_type n) const { return counting_iterator(T(v_ + n)); }
    difference_type operator-(const counting_iterator& o) const { return difference_type(v_) - difference_type(o.v_); }
    bool operator==(const counting_iterator& o) const { return v_ == o.v_; }
    bool operator!=(const counting_iterator& o) const { return v_ != o.v_; }
private:
    T v_;
};
template <class T> counting_iterator<T> make_counting_iterator(T v) { return counting_iterator<T>(v); }
struct s2c_discard_ref { template <class T> const s2c_discard_ref& operator=(const T&) const { return *this; } };
class discard_iterator {
public:
    typedef s2c_discard_ref value_type; typedef s2c_discard_ref reference; typedef std::ptrdiff_t difference_type;
    typedef void pointer; typedef std::random_access_iterator_tag iterator_category;
    discard_iterator(difference_type i = 0) : i_(i) {}
    s2c_discard_ref operator*() const { return {}; }
    s2c_discard_ref operator[](difference_type) const { return {}; }
    discard_iterator& operator++() { ++i_; return *this; }
    discard_iterator operator++(int) { discard_iterator o = *this; ++i_; return o; }
    discard_iterator operator+(difference_type n) const { return discard_iterator(i_ + n); }
    difference_type operator-(const discard_iterator& o) const { return i_ - o.i_; }
    bool operator==(const discard_iterator& o) const { return i_ == o.i_; }
    bool operator!=(const discard_iterator& o) const { return i_ != o.i_; }
private:
    difference_type i_;
};
inline discard_iterator make_discard_iterator(std::ptrdiff_t i = 0) { return discard_iterator(i); }

/// A zip iterator's element: references to one element of each sequence; reads as, and assigns from, a tuple.
template <class... R> struct s2c_zip_ref {
    std::tuple<R...> r;
    typedef std::tuple<typename std::decay<R>::type...> value;
    operator value() const { return value(r); }
    template <class Tup> s2c_zip_ref& operator=(const Tup& t) { r = t; return *this; }
    s2c_zip_ref& operator=(const s2c_zip_ref& o) { r = value(o.r); return *this; }
};
template <class... It> class zip_iterator {
public:
    typedef std::tuple<typename std::iterator_traits<It>::value_type...> value_type;
    typedef s2c_zip_ref<typename std::iterator_traits<It>::reference...> reference;
    typedef std::ptrdiff_t difference_type; typedef void pointer;
    typedef std::random_access_iterator_tag iterator_category;
    zip_iterator() {}
    explicit zip_iterator(const std::tuple<It...>& t) : t_(t) {}
    reference operator*() const { return deref(std::index_sequence_for<It...>{}, 0); }
    reference operator[](difference_type n) const { return deref(std::index_sequence_for<It...>{}, n); }
    zip_iterator& operator++() { return *this += 1; }
    zip_iterator operator++(int) { zip_iterator o = *this; *this += 1; return o; }
    zip_iterator& operator+=(difference_type n) { add(std::index_sequence_for<It...>{}, n); return *this; }
    zip_iterator operator+(difference_type n) const { zip_iterator o = *this; return o += n; }
    difference_type operator-(const zip_iterator& o) const { return std::get<0>(t_) - std::get<0>(o.t_); }
    bool operator==(const zip_iterator& o) const { return std::get<0>(t_) == std::get<0>(o.t_); }
    bool operator!=(const zip_iterator& o) const { return !(*this == o); }
    const std::tuple<It...>& get_iterator_tuple() const { return t_; }
private:
    template <std::size_t... K> reference deref(std::index_sequence<K...>, difference_type n) const {
        return reference{std::tuple<typename std::iterator_traits<It>::reference...>(std::get<K>(t_)[n]...)};
    }
    template <std::size_t... K> void add(std::index_sequence<K...>, difference_type n) { (void)std::initializer_list<int>{((std::get<K>(t_) += n), 0)...}; }
    std::tuple<It...> t_;
};
template <class... It> zip_iterator<It...> make_zip_iterator(It... it) { return zip_iterator<It...>(std::make_tuple(it...)); }
template <class... It> zip_iterator<It...> make_zip_iterator(const std::tuple<It...>& t) { return zip_iterator<It...>(t); }

template <class F, class It> class transform_iterator {
public:
    typedef typename std::decay<decltype(std::declval<F>()(*std::declval<It>()))>::type value_type;
    typedef value_type reference; typedef std::ptrdiff_t difference_type; typedef void pointer;
    typedef std::random_access_iterator_tag iterator_category;
    transform_iterator(It it, F f) : it_(it), f_(f) {}
    value_type operator*() const { return f_(*it_); }
    value_type operator[](difference_type n) const { return f_(it_[n]); }
    transform_iterator& operator++() { ++it_; return *this; }
    transform_iterator operator++(int) { transform_iterator o = *this; ++it_; return o; }
    transform_iterator& operator+=(difference_type n) { it_ += n; return *this; }
    transform_iterator operator+(difference_type n) const { transform_iterator o = *this; return o += n; }
    difference_type operator-(const transform_iterator& o) const { return it_ - o.it_; }
    bool operator==(const transform_iterator& o) const { return it_ == o.it_; }
    bool operator!=(const transform_iterator& o) const { return it_ != o.it_; }
private:
    It it_; F f_;
};
template <class It, class F> transform_iterator<F, It> make_transform_iterator(It it, F f) { return transform_iterator<F, It>(it, f); }

// Function objects
#define S2C_THRUST_BINARY(name, expr) \
    template <class T = void> struct name { \
        typedef T first_argument_type; typedef T second_argument_type; \
        __host__ __device__ auto operator()(const T& a, const T& b) const { return expr; } };
S2C_THRUST_BINARY(plus, a + b)
S2C_THRUST_BINARY(minus, a - b)
S2C_THRUST_BINARY(multiplies, a * b)
S2C_THRUST_BINARY(divides, a / b)
S2C_THRUST_BINARY(modulus, a % b)
S2C_THRUST_BINARY(maximum, a < b ? b : a)
S2C_THRUST_BINARY(minimum, b < a ? b : a)
S2C_THRUST_BINARY(less, a < b)
S2C_THRUST_BINARY(greater, b < a)
S2C_THRUST_BINARY(less_equal, !(b < a))
S2C_THRUST_BINARY(greater_equal, !(a < b))
S2C_THRUST_BINARY(equal_to, a == b)
S2C_THRUST_BINARY(not_equal_to, !(a == b))
S2C_THRUST_BINARY(logical_and, a && b)
S2C_THRUST_BINARY(logical_or, a || b)
S2C_THRUST_BINARY(bit_and, a & b)
S2C_THRUST_BINARY(bit_or, a | b)
S2C_THRUST_BINARY(bit_xor, a ^ b)
#undef S2C_THRUST_BINARY
template <class T = void> struct negate { __host__ __device__ T operator()(const T& a) const { return -a; } };
template <class T = void> struct logical_not { __host__ __device__ bool operator()(const T& a) const { return !a; } };
template <class T = void> struct identity { __host__ __device__ const T& operator()(const T& a) const { return a; } };

namespace s2c_detail {
inline void sync() { cudaDeviceSynchronize(); }
template <class I> using V = typename std::iterator_traits<I>::value_type;
template <class I> std::vector<V<I>> load(I a, I b) {   // copies values out (works for proxy iterators: zip, counting)
    std::vector<V<I>> v;
    for (; a != b; ++a) v.push_back(V<I>(*a));
    return v;
}
// w17c: whether an iterator writes device memory (zip: its first one)
template <class T> bool onDevice(T* p) {
    cudaPointerAttributes a;
    return p && cudaPointerGetAttributes(&a, (const void*)p) == cudaSuccess && (a.type == cudaMemoryTypeDevice || a.type == cudaMemoryTypeManaged);
}
template <class T> bool onDevice(const device_ptr<T>&) { return true; }
template <class... It> bool onDevice(const zip_iterator<It...>& z) { return onDevice(std::get<0>(z.get_iterator_tuple())); }
inline bool onDevice(...) { return false; }
// w17c: element k of n is made by a CUDA thread of its own, as in thrust's device algorithms (256 threads per block)
struct DeviceView {
    ::s2c::cpu::Thread th; ::s2c::cpu::Thread* const before; const bool on;
    DeviceView(bool device, std::size_t n) : th(), before(::s2c::cpu::t), on(device && !before) {
        th.blockDim = dim3(256); th.gridDim = dim3((unsigned)((n + 255) / 256));
    }
    void at(std::size_t k) { if (on) { th.threadIdx.x = (unsigned)(k % 256); th.blockIdx.x = (unsigned)(k / 256); ::s2c::cpu::t = &th; } }
    void off() { if (on) ::s2c::cpu::t = before; }
    ~DeviceView() { off(); }
};
template <class I, class G> I generate(I a, std::size_t n, G& g) {
    DeviceView view(onDevice(a), n);
    for (std::size_t k = 0; k < n; ++k, ++a) { view.at(k); V<I> x = g(); view.off(); *a = x; }
    return a;
}
template <class I, class T> void store(I out, const std::vector<T>& v) { for (const T& x : v) { *out = x; ++out; } }
}  // namespace s2c_detail

// Algorithms: plain loops over values, so that zip, counting and discard iterators work as well as pointers.
template <class I, class O> O copy(I a, I b, O out) { s2c_detail::sync(); auto v = s2c_detail::load(a, b); for (auto& x : v) { *out = x; ++out; } return out; }
template <class I, class S, class O> O copy_n(I a, S n, O out) { return thrust::copy(a, a + n, out); }
template <class I, class O, class F> O copy_if(I a, I b, O out, F f) {
    s2c_detail::sync(); for (; a != b; ++a) { auto x = *a; if (f(x)) { *out = x; ++out; } } return out;
}
template <class I, class St, class O, class F> O copy_if(I a, I b, St st, O out, F f) {
    s2c_detail::sync(); for (; a != b; ++a, ++st) if (f(*st)) { *out = *a; ++out; } return out;
}
template <class I, class T> void fill(I a, I b, const T& v) { s2c_detail::sync(); for (; a != b; ++a) *a = v; }
template <class I, class S, class T> I fill_n(I a, S n, const T& v) { s2c_detail::sync(); for (S k = 0; k < n; ++k, ++a) *a = v; return a; }
template <class I> void sequence(I a, I b) {
    s2c_detail::sync(); typedef s2c_detail::V<I> T; T v = T(0); for (; a != b; ++a, v = v + T(1)) *a = v;
}
template <class I, class T> void sequence(I a, I b, T init) { s2c_detail::sync(); for (; a != b; ++a, init = init + T(1)) *a = init; }
template <class I, class T> void sequence(I a, I b, T init, T step) { s2c_detail::sync(); for (; a != b; ++a, init = init + step) *a = init; }
template <class I, class G> void generate(I a, I b, G g) { s2c_detail::sync(); s2c_detail::generate(a, (std::size_t)(b - a), g); }
template <class I, class S, class G> I generate_n(I a, S n, G g) { s2c_detail::sync(); return s2c_detail::generate(a, n > 0 ? (std::size_t)n : 0, g); }
template <class I, class O, class F> O transform(I a, I b, O out, F f) { s2c_detail::sync(); for (; a != b; ++a, ++out) *out = f(*a); return out; }
template <class I, class J, class O, class F> O transform(I a, I b, J c, O out, F f) { s2c_detail::sync(); for (; a != b; ++a, ++c, ++out) *out = f(*a, *c); return out; }
template <class I, class F> I for_each(I a, I b, F f) { s2c_detail::sync(); for (; a != b; ++a) f(*a); return b; }
template <class I, class S, class F> I for_each_n(I a, S n, F f) { s2c_detail::sync(); for (S k = 0; k < n; ++k, ++a) f(*a); return a; }
template <class I, class T, class F> T reduce(I a, I b, T init, F f) { s2c_detail::sync(); for (; a != b; ++a) init = f(init, *a); return init; }
template <class I, class T> T reduce(I a, I b, T init) { return thrust::reduce(a, b, init, plus<T>()); }
template <class I> s2c_detail::V<I> reduce(I a, I b) { typedef s2c_detail::V<I> T; return thrust::reduce(a, b, T(0), plus<T>()); }
template <class I, class F, class T, class R> T transform_reduce(I a, I b, F f, T init, R r) {
    s2c_detail::sync(); for (; a != b; ++a) init = r(init, f(*a)); return init;
}
template <class I, class O, class F> O inclusive_scan(I a, I b, O out, F f) {
    s2c_detail::sync(); auto v = s2c_detail::load(a, b);
    for (std::size_t i = 1; i < v.size(); ++i) v[i] = f(v[i - 1], v[i]);
    s2c_detail::store(out, v); return out + (std::ptrdiff_t)v.size();
}
template <class I, class O> O inclusive_scan(I a, I b, O out) { return thrust::inclusive_scan(a, b, out, plus<s2c_detail::V<I>>()); }
template <class I, class O, class T, class F> O exclusive_scan(I a, I b, O out, T init, F f) {
    s2c_detail::sync(); auto v = s2c_detail::load(a, b);
    std::vector<T> r(v.size()); T acc = init;
    for (std::size_t i = 0; i < v.size(); ++i) { r[i] = acc; acc = f(acc, T(v[i])); }
    s2c_detail::store(out, r); return out + (std::ptrdiff_t)r.size();
}
template <class I, class O, class T> O exclusive_scan(I a, I b, O out, T init) { return thrust::exclusive_scan(a, b, out, init, plus<T>()); }
template <class I, class O> O exclusive_scan(I a, I b, O out) { typedef s2c_detail::V<I> T; return thrust::exclusive_scan(a, b, out, T(0), plus<T>()); }
/// Thrust's rule: element i continues the segment of i-1 when pred(key[i-1], key[i]).
template <class K, class I, class O, class P, class F> O inclusive_scan_by_key(K ka, K kb, I a, O out, P pred, F f) {
    s2c_detail::sync(); auto k = s2c_detail::load(ka, kb); auto v = s2c_detail::load(a, a + (std::ptrdiff_t)k.size());
    for (std::size_t i = 1; i < v.size(); ++i) if (pred(k[i - 1], k[i])) v[i] = f(v[i - 1], v[i]);
    s2c_detail::store(out, v); return out + (std::ptrdiff_t)v.size();
}
template <class K, class I, class O, class P> O inclusive_scan_by_key(K ka, K kb, I a, O out, P pred) {
    return thrust::inclusive_scan_by_key(ka, kb, a, out, pred, plus<s2c_detail::V<I>>());
}
template <class K, class I, class O> O inclusive_scan_by_key(K ka, K kb, I a, O out) {
    return thrust::inclusive_scan_by_key(ka, kb, a, out, equal_to<s2c_detail::V<K>>(), plus<s2c_detail::V<I>>());
}
template <class K, class I, class O, class T, class P, class F> O exclusive_scan_by_key(K ka, K kb, I a, O out, T init, P pred, F f) {
    s2c_detail::sync(); auto k = s2c_detail::load(ka, kb); auto v = s2c_detail::load(a, a + (std::ptrdiff_t)k.size());
    std::vector<T> r(v.size()); T acc = init;
    for (std::size_t i = 0; i < v.size(); ++i) { if (i && !pred(k[i - 1], k[i])) acc = init; r[i] = acc; acc = f(acc, T(v[i])); }
    s2c_detail::store(out, r); return out + (std::ptrdiff_t)r.size();
}
template <class K, class I, class O, class T> O exclusive_scan_by_key(K ka, K kb, I a, O out, T init) {
    return thrust::exclusive_scan_by_key(ka, kb, a, out, init, equal_to<s2c_detail::V<K>>(), plus<T>());
}
template <class K, class I, class O> O exclusive_scan_by_key(K ka, K kb, I a, O out) {
    typedef s2c_detail::V<I> T; return thrust::exclusive_scan_by_key(ka, kb, a, out, T(0), equal_to<s2c_detail::V<K>>(), plus<T>());
}
template <class I, class C> void stable_sort(I a, I b, C c) {
    s2c_detail::sync(); auto v = s2c_detail::load(a, b); std::stable_sort(v.begin(), v.end(), c); s2c_detail::store(a, v);
}
template <class I> void stable_sort(I a, I b) { thrust::stable_sort(a, b, less<s2c_detail::V<I>>()); }
template <class I, class C> void sort(I a, I b, C c) { thrust::stable_sort(a, b, c); }
template <class I> void sort(I a, I b) { thrust::stable_sort(a, b, less<s2c_detail::V<I>>()); }
template <class K, class Vi, class C> void sort_by_key(K ka, K kb, Vi va, C c) {
    s2c_detail::sync();
    auto k = s2c_detail::load(ka, kb); auto v = s2c_detail::load(va, va + (std::ptrdiff_t)k.size());
    std::vector<std::size_t> idx(k.size());
    for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](std::size_t x, std::size_t y) { return c(k[x], k[y]); });
    for (std::size_t i = 0; i < idx.size(); ++i) { ka[i] = k[idx[i]]; va[i] = v[idx[i]]; }
}
template <class K, class Vi> void sort_by_key(K ka, K kb, Vi va) { thrust::sort_by_key(ka, kb, va, less<s2c_detail::V<K>>()); }
template <class K, class Vi> void stable_sort_by_key(K ka, K kb, Vi va) { thrust::sort_by_key(ka, kb, va); }
template <class K, class Vi, class C> void stable_sort_by_key(K ka, K kb, Vi va, C c) { thrust::sort_by_key(ka, kb, va, c); }
template <class I, class C> bool is_sorted(I a, I b, C c) {
    s2c_detail::sync(); auto v = s2c_detail::load(a, b);
    for (std::size_t i = 1; i < v.size(); ++i) if (c(v[i], v[i - 1])) return false;
    return true;
}
template <class I> bool is_sorted(I a, I b) { return thrust::is_sorted(a, b, less<s2c_detail::V<I>>()); }
template <class I, class F> typename std::iterator_traits<I>::difference_type count_if(I a, I b, F f) {
    s2c_detail::sync(); typename std::iterator_traits<I>::difference_type n = 0; for (; a != b; ++a) if (f(*a)) ++n; return n;
}
template <class I, class T> typename std::iterator_traits<I>::difference_type count(I a, I b, const T& v) {
    s2c_detail::sync(); typename std::iterator_traits<I>::difference_type n = 0; for (; a != b; ++a) if (*a == v) ++n; return n;
}
template <class I, class C> I min_element(I a, I b, C c) { s2c_detail::sync(); I m = a; for (; a != b; ++a) if (c(*a, *m)) m = a; return m; }
template <class I, class C> I max_element(I a, I b, C c) { s2c_detail::sync(); I m = a; for (; a != b; ++a) if (c(*m, *a)) m = a; return m; }
template <class I> I min_element(I a, I b) { return thrust::min_element(a, b, less<s2c_detail::V<I>>()); }
template <class I> I max_element(I a, I b) { return thrust::max_element(a, b, less<s2c_detail::V<I>>()); }
template <class I, class F> I find_if(I a, I b, F f) { s2c_detail::sync(); for (; a != b; ++a) if (f(*a)) return a; return b; }
template <class I, class T> I find(I a, I b, const T& v) { s2c_detail::sync(); for (; a != b; ++a) if (*a == v) return a; return b; }
template <class I, class J> bool equal(I a, I b, J c) { s2c_detail::sync(); for (; a != b; ++a, ++c) if (!(*a == *c)) return false; return true; }
template <class I, class P> I unique(I a, I b, P p) {
    s2c_detail::sync(); auto v = s2c_detail::load(a, b); std::vector<s2c_detail::V<I>> r;
    for (std::size_t i = 0; i < v.size(); ++i) if (!i || !p(r.back(), v[i])) r.push_back(v[i]);
    s2c_detail::store(a, r); return a + (std::ptrdiff_t)r.size();
}
template <class I> I unique(I a, I b) { return thrust::unique(a, b, equal_to<s2c_detail::V<I>>()); }
/// Keeps the first element of each run of keys (a run: keys for which pred(run's first key, key)).
template <class K, class Vi, class KO, class VO, class P>
pair<KO, VO> unique_by_key_copy(K ka, K kb, Vi va, KO ko, VO vo, P p) {
    s2c_detail::sync(); auto k = s2c_detail::load(ka, kb); auto v = s2c_detail::load(va, va + (std::ptrdiff_t)k.size());
    std::size_t first = 0;
    for (std::size_t i = 0; i < k.size(); ++i) {
        if (i && p(k[first], k[i])) continue;
        first = i; *ko = k[i]; ++ko; *vo = v[i]; ++vo;
    }
    return pair<KO, VO>(ko, vo);
}
template <class K, class Vi, class KO, class VO> pair<KO, VO> unique_by_key_copy(K ka, K kb, Vi va, KO ko, VO vo) {
    return thrust::unique_by_key_copy(ka, kb, va, ko, vo, equal_to<s2c_detail::V<K>>());
}
template <class I, class O, class F> O adjacent_difference(I a, I b, O out, F f) {
    s2c_detail::sync(); auto v = s2c_detail::load(a, b);
    for (std::size_t i = 0; i < v.size(); ++i) { if (i) out[(std::ptrdiff_t)i] = f(v[i], v[i - 1]); else out[0] = v[0]; }
    return out + (std::ptrdiff_t)v.size();
}
template <class I, class O> O adjacent_difference(I a, I b, O out) { return thrust::adjacent_difference(a, b, out, minus<s2c_detail::V<I>>()); }
template <class M, class I, class O> O gather(M ma, M mb, I in, O out) { s2c_detail::sync(); for (; ma != mb; ++ma, ++out) *out = in[*ma]; return out; }
template <class I, class M, class O> void scatter(I a, I b, M m, O out) { s2c_detail::sync(); for (; a != b; ++a, ++m) out[*m] = *a; }

#define S2C_THRUST_POLICY_FORWARD(name) \
    template <class P, class... A, class = typename std::enable_if<std::is_base_of<s2c_policy, P>::value>::type> \
    auto name(const P&, A&&... a) -> decltype(thrust::name(std::forward<A>(a)...)) { return thrust::name(std::forward<A>(a)...); }
S2C_THRUST_POLICY_FORWARD(copy) S2C_THRUST_POLICY_FORWARD(copy_n) S2C_THRUST_POLICY_FORWARD(copy_if)
S2C_THRUST_POLICY_FORWARD(fill) S2C_THRUST_POLICY_FORWARD(fill_n) S2C_THRUST_POLICY_FORWARD(sequence)
S2C_THRUST_POLICY_FORWARD(generate) S2C_THRUST_POLICY_FORWARD(transform) S2C_THRUST_POLICY_FORWARD(for_each)
S2C_THRUST_POLICY_FORWARD(reduce) S2C_THRUST_POLICY_FORWARD(transform_reduce) S2C_THRUST_POLICY_FORWARD(inclusive_scan)
S2C_THRUST_POLICY_FORWARD(exclusive_scan) S2C_THRUST_POLICY_FORWARD(inclusive_scan_by_key) S2C_THRUST_POLICY_FORWARD(exclusive_scan_by_key)
S2C_THRUST_POLICY_FORWARD(sort) S2C_THRUST_POLICY_FORWARD(stable_sort)
S2C_THRUST_POLICY_FORWARD(sort_by_key) S2C_THRUST_POLICY_FORWARD(is_sorted) S2C_THRUST_POLICY_FORWARD(count)
S2C_THRUST_POLICY_FORWARD(count_if) S2C_THRUST_POLICY_FORWARD(max_element) S2C_THRUST_POLICY_FORWARD(min_element)
S2C_THRUST_POLICY_FORWARD(find) S2C_THRUST_POLICY_FORWARD(find_if) S2C_THRUST_POLICY_FORWARD(equal)
S2C_THRUST_POLICY_FORWARD(unique) S2C_THRUST_POLICY_FORWARD(unique_by_key_copy) S2C_THRUST_POLICY_FORWARD(adjacent_difference)
S2C_THRUST_POLICY_FORWARD(gather) S2C_THRUST_POLICY_FORWARD(scatter)
#undef S2C_THRUST_POLICY_FORWARD

// Random numbers: Thrust's engines and distributions are those of the C++ library here (numbers not identical to Thrust's).
typedef std::minstd_rand default_random_engine;
typedef std::minstd_rand minstd_rand;
template <class T = double> using uniform_real_distribution = std::uniform_real_distribution<T>;
template <class T = int> using uniform_int_distribution = std::uniform_int_distribution<T>;
template <class T = double> using normal_distribution = std::normal_distribution<T>;
namespace random {
typedef std::minstd_rand default_random_engine;
typedef std::minstd_rand minstd_rand;
template <class T = double> using uniform_real_distribution = std::uniform_real_distribution<T>;
template <class T = int> using uniform_int_distribution = std::uniform_int_distribution<T>;
template <class T = double> using normal_distribution = std::normal_distribution<T>;
}  // namespace random

namespace detail {
template <class T> struct is_floating_point : std::is_floating_point<T> {};
template <bool B> struct integral_constant_bool : std::integral_constant<bool, B> {};
}  // namespace detail
}  // namespace thrust

// w14: cuda::std::get on a zip_iterator's element (particles: cuda::std::get<0>(t) in a thrust::for_each functor)
namespace cuda { namespace std {
template <::std::size_t I, class... R> auto get(::thrust::s2c_zip_ref<R...>& z) -> decltype(::std::get<I>(z.r)) { return ::std::get<I>(z.r); }
template <::std::size_t I, class... R> auto get(const ::thrust::s2c_zip_ref<R...>& z) -> decltype(::std::get<I>(z.r)) { return ::std::get<I>(z.r); }
} }
namespace thrust {
template <::std::size_t I, class... R> auto get(s2c_zip_ref<R...>& z) -> decltype(::std::get<I>(z.r)) { return ::std::get<I>(z.r); }
template <::std::size_t I, class... R> auto get(const s2c_zip_ref<R...>& z) -> decltype(::std::get<I>(z.r)) { return ::std::get<I>(z.r); }
}
