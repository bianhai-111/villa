#pragma once
#include "volume_grid.hpp"
namespace vcr::transforms::volume_detail {
// Mixed-radix (4/2/3/5) Stockham auto-sort FFT with precomputed twiddles and
// Bluestein fallback for prime factors > 5. CUDA uses cuFFT with the same convention.
template<class T> struct ComplexT {
    T re=0,im=0;
    VCR_HD ComplexT operator+(ComplexT b) const{return {re+b.re,im+b.im};}
    VCR_HD ComplexT operator-(ComplexT b) const{return {re-b.re,im-b.im};}
    VCR_HD ComplexT operator*(ComplexT b) const{return {re*b.re-im*b.im,re*b.im+im*b.re};}
    VCR_HD ComplexT scale(T x) const{return {re*x,im*x};}
};
using Complex=ComplexT<double>;

namespace fft_cpu_detail {

// Namespace-scope free function templates with VCR_TARGET_CLONES (GCC AVX2 dispatch).
template<class T> VCR_TARGET_CLONES inline void dit_r2_1(
    const ComplexT<T>* __restrict src, ComplexT<T>* __restrict dst,
    std::size_t n, std::size_t m, const ComplexT<T>* __restrict tw) {
    const std::size_t q = n / (2 * m), stride_leg = q * m;
    for (std::size_t k = 0; k < q; ++k) {
        const ComplexT<T>* __restrict s0 = src + k * m;
        const ComplexT<T>* __restrict s1 = s0 + stride_leg;
        ComplexT<T>* __restrict d0 = dst + (2 * k) * m;
        ComplexT<T>* __restrict d1 = d0 + m;
        for (std::size_t j = 0; j < m; ++j) {
            const T wr = tw[j].re, wi = tw[j].im;
            const T a0r = s0[j].re, a0i = s0[j].im;
            const T br = wr * s1[j].re - wi * s1[j].im;
            const T bi = wr * s1[j].im + wi * s1[j].re;
            d0[j] = {a0r + br, a0i + bi};
            d1[j] = {a0r - br, a0i - bi};
        }
    }
}

template<class T, bool Inv> VCR_TARGET_CLONES inline void dit_r4_1(
    const ComplexT<T>* __restrict src, ComplexT<T>* __restrict dst,
    std::size_t n, std::size_t m, const ComplexT<T>* __restrict tw) {
    const std::size_t q = n / (4 * m), step = q * m;
    for (std::size_t k = 0; k < q; ++k) {
        const ComplexT<T>* __restrict s0 = src + k * m;
        const ComplexT<T>* __restrict s1 = s0 + step;
        const ComplexT<T>* __restrict s2 = s1 + step;
        const ComplexT<T>* __restrict s3 = s2 + step;
        ComplexT<T>* __restrict d0 = dst + (4 * k) * m;
        ComplexT<T>* __restrict d1 = d0 + m;
        ComplexT<T>* __restrict d2 = d1 + m;
        ComplexT<T>* __restrict d3 = d2 + m;
        for (std::size_t j = 0; j < m; ++j) {
            const T w1r = tw[3 * j].re,     w1i = tw[3 * j].im;
            const T w2r = tw[3 * j + 1].re, w2i = tw[3 * j + 1].im;
            const T w3r = tw[3 * j + 2].re, w3i = tw[3 * j + 2].im;
            const T a0r = s0[j].re, a0i = s0[j].im;
            const T a1r = w1r * s1[j].re - w1i * s1[j].im, a1i = w1r * s1[j].im + w1i * s1[j].re;
            const T a2r = w2r * s2[j].re - w2i * s2[j].im, a2i = w2r * s2[j].im + w2i * s2[j].re;
            const T a3r = w3r * s3[j].re - w3i * s3[j].im, a3i = w3r * s3[j].im + w3i * s3[j].re;
            const T p0r = a0r + a2r, p0i = a0i + a2i;
            const T p1r = a0r - a2r, p1i = a0i - a2i;
            const T p2r = a1r + a3r, p2i = a1i + a3i;
            const T p3r = a1r - a3r, p3i = a1i - a3i;
            d0[j] = {p0r + p2r, p0i + p2i};
            d2[j] = {p0r - p2r, p0i - p2i};
            if constexpr (Inv) { d1[j] = {p1r - p3i, p1i + p3r}; d3[j] = {p1r + p3i, p1i - p3r}; }
            else               { d1[j] = {p1r + p3i, p1i - p3r}; d3[j] = {p1r - p3i, p1i + p3r}; }
        }
    }
}

template<class T, bool Inv> VCR_TARGET_CLONES inline void dit_r3_1(
    const ComplexT<T>* __restrict src, ComplexT<T>* __restrict dst,
    std::size_t n, std::size_t m, const ComplexT<T>* __restrict tw) {
    constexpr T c3 = T(-0.5);
    constexpr T s3 = Inv ? T(0.86602540378443864676) : T(-0.86602540378443864676);
    const std::size_t q = n / (3 * m), step = q * m;
    for (std::size_t k = 0; k < q; ++k) {
        const ComplexT<T>* __restrict s0 = src + k * m;
        const ComplexT<T>* __restrict s1 = s0 + step;
        const ComplexT<T>* __restrict s2 = s1 + step;
        ComplexT<T>* __restrict d0 = dst + (3 * k) * m;
        ComplexT<T>* __restrict d1 = d0 + m;
        ComplexT<T>* __restrict d2 = d1 + m;
        for (std::size_t j = 0; j < m; ++j) {
            const T w1r = tw[2 * j].re, w1i = tw[2 * j].im;
            const T w2r = tw[2 * j + 1].re, w2i = tw[2 * j + 1].im;
            const T a0r = s0[j].re, a0i = s0[j].im;
            const T a1r = w1r * s1[j].re - w1i * s1[j].im, a1i = w1r * s1[j].im + w1i * s1[j].re;
            const T a2r = w2r * s2[j].re - w2i * s2[j].im, a2i = w2r * s2[j].im + w2i * s2[j].re;
            const T sr = a1r + a2r, si = a1i + a2i;
            const T dr = a1r - a2r, di = a1i - a2i;
            const T mr = a0r + c3 * sr, mi = a0i + c3 * si;
            const T vr = -s3 * di, vi = s3 * dr;
            d0[j] = {a0r + sr, a0i + si};
            d1[j] = {mr + vr, mi + vi};
            d2[j] = {mr - vr, mi - vi};
        }
    }
}

template<class T, bool Inv> VCR_TARGET_CLONES inline void dit_r5_1(
    const ComplexT<T>* __restrict src, ComplexT<T>* __restrict dst,
    std::size_t n, std::size_t m, const ComplexT<T>* __restrict tw) {
    constexpr T c1 = T(0.30901699437494742410), c2 = T(-0.80901699437494742410);
    constexpr T s1 = Inv ? T(0.95105651629515357212) : T(-0.95105651629515357212);
    constexpr T s2 = Inv ? T(0.58778525229247312917) : T(-0.58778525229247312917);
    const std::size_t q = n / (5 * m), step = q * m;
    for (std::size_t k = 0; k < q; ++k) {
        const ComplexT<T>* __restrict p0 = src + k * m;
        const ComplexT<T>* __restrict p1 = p0 + step;
        const ComplexT<T>* __restrict p2 = p1 + step;
        const ComplexT<T>* __restrict p3 = p2 + step;
        const ComplexT<T>* __restrict p4 = p3 + step;
        ComplexT<T>* __restrict d0 = dst + (5 * k) * m;
        ComplexT<T>* __restrict d1 = d0 + m, * __restrict d2 = d1 + m, * __restrict d3 = d2 + m, * __restrict d4 = d3 + m;
        for (std::size_t j = 0; j < m; ++j) {
            const T w1r = tw[4 * j].re, w1i = tw[4 * j].im;
            const T w2r = tw[4 * j + 1].re, w2i = tw[4 * j + 1].im;
            const T w3r = tw[4 * j + 2].re, w3i = tw[4 * j + 2].im;
            const T w4r = tw[4 * j + 3].re, w4i = tw[4 * j + 3].im;
            const T a0r = p0[j].re, a0i = p0[j].im;
            const T a1r = w1r * p1[j].re - w1i * p1[j].im, a1i = w1r * p1[j].im + w1i * p1[j].re;
            const T a2r = w2r * p2[j].re - w2i * p2[j].im, a2i = w2r * p2[j].im + w2i * p2[j].re;
            const T a3r = w3r * p3[j].re - w3i * p3[j].im, a3i = w3r * p3[j].im + w3i * p3[j].re;
            const T a4r = w4r * p4[j].re - w4i * p4[j].im, a4i = w4r * p4[j].im + w4i * p4[j].re;
            const T t1r = a1r + a4r, t1i = a1i + a4i, t2r = a2r + a3r, t2i = a2i + a3i;
            const T t3r = a1r - a4r, t3i = a1i - a4i, t4r = a2r - a3r, t4i = a2i - a3i;
            const T m1r = a0r + c1 * t1r + c2 * t2r, m1i = a0i + c1 * t1i + c2 * t2i;
            const T m2r = a0r + c2 * t1r + c1 * t2r, m2i = a0i + c2 * t1i + c1 * t2i;
            const T v1r = -(s1 * t3i + s2 * t4i), v1i = (s1 * t3r + s2 * t4r);
            const T v2r = -(s2 * t3i - s1 * t4i), v2i = (s2 * t3r - s1 * t4r);
            d0[j] = {a0r + t1r + t2r, a0i + t1i + t2i};
            d1[j] = {m1r + v1r, m1i + v1i}; d4[j] = {m1r - v1r, m1i - v1i};
            d2[j] = {m2r + v2r, m2i + v2i}; d3[j] = {m2r - v2r, m2i - v2i};
        }
    }
}

template<class T> VCR_TARGET_CLONES inline void dit_r2_batch(
    const ComplexT<T>* __restrict src, ComplexT<T>* __restrict dst,
    std::size_t n, std::size_t m, std::size_t ncols, const ComplexT<T>* __restrict tw) {
    const std::size_t q = n / (2 * m), step = q * m * ncols, mstride = m * ncols;
    for (std::size_t k = 0; k < q; ++k) {
        for (std::size_t j = 0; j < m; ++j) {
            const T wr = tw[j].re, wi = tw[j].im;
            const ComplexT<T>* __restrict s0 = src + (k * m + j) * ncols;
            const ComplexT<T>* __restrict s1 = s0 + step;
            ComplexT<T>* __restrict d0 = dst + ((2 * k) * m + j) * ncols;
            ComplexT<T>* __restrict d1 = d0 + mstride;
            for (std::size_t c = 0; c < ncols; ++c) {
                const T a0r = s0[c].re, a0i = s0[c].im;
                const T br = wr * s1[c].re - wi * s1[c].im;
                const T bi = wr * s1[c].im + wi * s1[c].re;
                d0[c] = {a0r + br, a0i + bi};
                d1[c] = {a0r - br, a0i - bi};
            }
        }
    }
}

template<class T, bool Inv> VCR_TARGET_CLONES inline void dit_r4_batch(
    const ComplexT<T>* __restrict src, ComplexT<T>* __restrict dst,
    std::size_t n, std::size_t m, std::size_t ncols, const ComplexT<T>* __restrict tw) {
    const std::size_t q = n / (4 * m), step = q * m * ncols, mstride = m * ncols;
    for (std::size_t k = 0; k < q; ++k) {
        for (std::size_t j = 0; j < m; ++j) {
            const T w1r = tw[3 * j].re,     w1i = tw[3 * j].im;
            const T w2r = tw[3 * j + 1].re, w2i = tw[3 * j + 1].im;
            const T w3r = tw[3 * j + 2].re, w3i = tw[3 * j + 2].im;
            const ComplexT<T>* __restrict s0 = src + (k * m + j) * ncols;
            const ComplexT<T>* __restrict s1 = s0 + step;
            const ComplexT<T>* __restrict s2 = s1 + step;
            const ComplexT<T>* __restrict s3 = s2 + step;
            ComplexT<T>* __restrict d0 = dst + ((4 * k) * m + j) * ncols;
            ComplexT<T>* __restrict d1 = d0 + mstride;
            ComplexT<T>* __restrict d2 = d1 + mstride;
            ComplexT<T>* __restrict d3 = d2 + mstride;
            for (std::size_t c = 0; c < ncols; ++c) {
                const T a0r = s0[c].re, a0i = s0[c].im;
                const T a1r = w1r * s1[c].re - w1i * s1[c].im, a1i = w1r * s1[c].im + w1i * s1[c].re;
                const T a2r = w2r * s2[c].re - w2i * s2[c].im, a2i = w2r * s2[c].im + w2i * s2[c].re;
                const T a3r = w3r * s3[c].re - w3i * s3[c].im, a3i = w3r * s3[c].im + w3i * s3[c].re;
                const T p0r = a0r + a2r, p0i = a0i + a2i;
                const T p1r = a0r - a2r, p1i = a0i - a2i;
                const T p2r = a1r + a3r, p2i = a1i + a3i;
                const T p3r = a1r - a3r, p3i = a1i - a3i;
                d0[c] = {p0r + p2r, p0i + p2i};
                d2[c] = {p0r - p2r, p0i - p2i};
                if constexpr (Inv) { d1[c] = {p1r - p3i, p1i + p3r}; d3[c] = {p1r + p3i, p1i - p3r}; }
                else               { d1[c] = {p1r + p3i, p1i - p3r}; d3[c] = {p1r - p3i, p1i + p3r}; }
            }
        }
    }
}

template<class T, bool Inv> VCR_TARGET_CLONES inline void dit_r3_batch(
    const ComplexT<T>* __restrict src, ComplexT<T>* __restrict dst,
    std::size_t n, std::size_t m, std::size_t ncols, const ComplexT<T>* __restrict tw) {
    constexpr T c3 = T(-0.5);
    constexpr T s3 = Inv ? T(0.86602540378443864676) : T(-0.86602540378443864676);
    const std::size_t q = n / (3 * m), step = q * m * ncols, mstride = m * ncols;
    for (std::size_t k = 0; k < q; ++k) {
        for (std::size_t j = 0; j < m; ++j) {
            const T w1r = tw[2 * j].re, w1i = tw[2 * j].im;
            const T w2r = tw[2 * j + 1].re, w2i = tw[2 * j + 1].im;
            const ComplexT<T>* __restrict s0 = src + (k * m + j) * ncols;
            const ComplexT<T>* __restrict s1 = s0 + step;
            const ComplexT<T>* __restrict s2 = s1 + step;
            ComplexT<T>* __restrict d0 = dst + ((3 * k) * m + j) * ncols;
            ComplexT<T>* __restrict d1 = d0 + mstride;
            ComplexT<T>* __restrict d2 = d1 + mstride;
            for (std::size_t c = 0; c < ncols; ++c) {
                const T a0r = s0[c].re, a0i = s0[c].im;
                const T a1r = w1r * s1[c].re - w1i * s1[c].im, a1i = w1r * s1[c].im + w1i * s1[c].re;
                const T a2r = w2r * s2[c].re - w2i * s2[c].im, a2i = w2r * s2[c].im + w2i * s2[c].re;
                const T sr = a1r + a2r, si = a1i + a2i;
                const T dr = a1r - a2r, di = a1i - a2i;
                const T mr = a0r + c3 * sr, mi = a0i + c3 * si;
                const T vr = -s3 * di, vi = s3 * dr;
                d0[c] = {a0r + sr, a0i + si};
                d1[c] = {mr + vr, mi + vi};
                d2[c] = {mr - vr, mi - vi};
            }
        }
    }
}

template<class T, bool Inv> VCR_TARGET_CLONES inline void dit_r5_batch(
    const ComplexT<T>* __restrict src, ComplexT<T>* __restrict dst,
    std::size_t n, std::size_t m, std::size_t ncols, const ComplexT<T>* __restrict tw) {
    constexpr T c1 = T(0.30901699437494742410), c2 = T(-0.80901699437494742410);
    constexpr T s1 = Inv ? T(0.95105651629515357212) : T(-0.95105651629515357212);
    constexpr T s2 = Inv ? T(0.58778525229247312917) : T(-0.58778525229247312917);
    const std::size_t q = n / (5 * m), step = q * m * ncols, mstride = m * ncols;
    for (std::size_t k = 0; k < q; ++k) {
        for (std::size_t j = 0; j < m; ++j) {
            const T w1r = tw[4 * j].re, w1i = tw[4 * j].im;
            const T w2r = tw[4 * j + 1].re, w2i = tw[4 * j + 1].im;
            const T w3r = tw[4 * j + 2].re, w3i = tw[4 * j + 2].im;
            const T w4r = tw[4 * j + 3].re, w4i = tw[4 * j + 3].im;
            const ComplexT<T>* __restrict p0 = src + (k * m + j) * ncols;
            const ComplexT<T>* __restrict p1 = p0 + step;
            const ComplexT<T>* __restrict p2 = p1 + step;
            const ComplexT<T>* __restrict p3 = p2 + step;
            const ComplexT<T>* __restrict p4 = p3 + step;
            ComplexT<T>* __restrict d0 = dst + ((5 * k) * m + j) * ncols;
            ComplexT<T>* __restrict d1 = d0 + mstride, * __restrict d2 = d1 + mstride;
            ComplexT<T>* __restrict d3 = d2 + mstride, * __restrict d4 = d3 + mstride;
            for (std::size_t c = 0; c < ncols; ++c) {
                const T a0r = p0[c].re, a0i = p0[c].im;
                const T a1r = w1r * p1[c].re - w1i * p1[c].im, a1i = w1r * p1[c].im + w1i * p1[c].re;
                const T a2r = w2r * p2[c].re - w2i * p2[c].im, a2i = w2r * p2[c].im + w2i * p2[c].re;
                const T a3r = w3r * p3[c].re - w3i * p3[c].im, a3i = w3r * p3[c].im + w3i * p3[c].re;
                const T a4r = w4r * p4[c].re - w4i * p4[c].im, a4i = w4r * p4[c].im + w4i * p4[c].re;
                const T t1r = a1r + a4r, t1i = a1i + a4i, t2r = a2r + a3r, t2i = a2i + a3i;
                const T t3r = a1r - a4r, t3i = a1i - a4i, t4r = a2r - a3r, t4i = a2i - a3i;
                const T m1r = a0r + c1 * t1r + c2 * t2r, m1i = a0i + c1 * t1i + c2 * t2i;
                const T m2r = a0r + c2 * t1r + c1 * t2r, m2i = a0i + c2 * t1i + c1 * t2i;
                const T v1r = -(s1 * t3i + s2 * t4i), v1i = (s1 * t3r + s2 * t4r);
                const T v2r = -(s2 * t3i - s1 * t4i), v2i = (s2 * t3r - s1 * t4r);
                d0[c] = {a0r + t1r + t2r, a0i + t1i + t2i};
                d1[c] = {m1r + v1r, m1i + v1i}; d4[c] = {m1r - v1r, m1i - v1i};
                d2[c] = {m2r + v2r, m2i + v2i}; d3[c] = {m2r - v2r, m2i - v2i};
            }
        }
    }
}

template<class T> struct StockhamPlan {
    struct Stage { int radix; std::size_t m; std::vector<ComplexT<T>> tw; };
    std::size_t n = 1;
    bool inverse = false;
    bool is_smooth = true;
    std::vector<Stage> stages;
    std::size_t bm = 0;
    std::vector<ComplexT<T>> chirp, bkernel;
    std::unique_ptr<StockhamPlan<T>> b_fwd, b_inv;

    StockhamPlan() = default;
    StockhamPlan(std::size_t length, bool inv) : n(length), inverse(inv) {
        if (n <= 1) return;
        std::size_t rem = n;
        std::vector<int> radices;
        while (rem % 4 == 0) { radices.push_back(4); rem /= 4; }
        while (rem % 2 == 0) { radices.push_back(2); rem /= 2; }
        while (rem % 3 == 0) { radices.push_back(3); rem /= 3; }
        while (rem % 5 == 0) { radices.push_back(5); rem /= 5; }
        if (rem == 1) {
            is_smooth = true;
            const double sign = inverse ? 2.0 * pi : -2.0 * pi;
            std::size_t m = 1;
            for (int r : radices) {
                Stage st;
                st.radix = r;
                st.m = m;
                const double denom = double(std::size_t(r) * m);
                st.tw.resize(m * std::size_t(r - 1));
                for (std::size_t j = 0; j < m; ++j) {
                    for (int leg = 1; leg < r; ++leg) {
                        const double ang = sign * double(std::size_t(leg) * j) / denom;
                        st.tw[j * std::size_t(r - 1) + std::size_t(leg - 1)] = {T(std::cos(ang)), T(std::sin(ang))};
                    }
                }
                stages.push_back(std::move(st));
                m *= std::size_t(r);
            }
        } else {
            is_smooth = false;
            bm = 1;
            while (bm < 2 * n - 1) bm *= 2;
            chirp.resize(n);
            bkernel.assign(bm, {0, 0});
            const double sign = inverse ? 1.0 : -1.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double ang = sign * pi * (double(i) * double(i) / double(n));
                chirp[i] = {T(std::cos(ang)), T(std::sin(ang))};
                bkernel[i] = {T(std::cos(-ang)), T(std::sin(-ang))};
                if (i) bkernel[bm - i] = bkernel[i];
            }
            b_fwd = std::make_unique<StockhamPlan<T>>(bm, false);
            b_inv = std::make_unique<StockhamPlan<T>>(bm, true);
            std::vector<ComplexT<T>> tmp(bm);
            b_fwd->exec_1(bkernel.data(), tmp.data());
        }
    }

    std::size_t scratch_size() const { return is_smooth ? n : (2 * bm); }

    void exec_1(ComplexT<T>* data, ComplexT<T>* tmp) const {
        if (n <= 1) return;
        if (!is_smooth) {
            ComplexT<T>* buf = tmp;
            ComplexT<T>* btmp = tmp + bm;
            for (std::size_t i = 0; i < n; ++i) buf[i] = data[i] * chirp[i];
            std::fill(buf + n, buf + bm, ComplexT<T>{0, 0});
            b_fwd->exec_1(buf, btmp);
            for (std::size_t i = 0; i < bm; ++i) buf[i] = buf[i] * bkernel[i];
            b_inv->exec_1(buf, btmp);
            const T inv_scale = inverse ? (T(1) / T(n)) : T(1);
            for (std::size_t i = 0; i < n; ++i) data[i] = (buf[i] * chirp[i]).scale(inv_scale);
            return;
        }
        ComplexT<T>* src = data;
        ComplexT<T>* dst = tmp;
        for (const auto& st : stages) {
            if (st.radix == 4) {
                if (inverse) dit_r4_1<T, true>(src, dst, n, st.m, st.tw.data());
                else         dit_r4_1<T, false>(src, dst, n, st.m, st.tw.data());
            } else if (st.radix == 2) {
                dit_r2_1<T>(src, dst, n, st.m, st.tw.data());
            } else if (st.radix == 3) {
                if (inverse) dit_r3_1<T, true>(src, dst, n, st.m, st.tw.data());
                else         dit_r3_1<T, false>(src, dst, n, st.m, st.tw.data());
            } else {
                if (inverse) dit_r5_1<T, true>(src, dst, n, st.m, st.tw.data());
                else         dit_r5_1<T, false>(src, dst, n, st.m, st.tw.data());
            }
            std::swap(src, dst);
        }
        if (src != data) std::memcpy(data, src, n * sizeof(ComplexT<T>));
        if (inverse) {
            const T s = T(1) / T(n);
            for (std::size_t i = 0; i < n; ++i) { data[i].re *= s; data[i].im *= s; }
        }
    }

    void exec_batch_small(ComplexT<T>* data, ComplexT<T>* tmp, std::size_t ncols) const {
        ComplexT<T>* src = data;
        ComplexT<T>* dst = tmp;
        for (const auto& st : stages) {
            if (st.radix == 4) {
                if (inverse) dit_r4_batch<T, true>(src, dst, n, st.m, ncols, st.tw.data());
                else         dit_r4_batch<T, false>(src, dst, n, st.m, ncols, st.tw.data());
            } else if (st.radix == 2) {
                dit_r2_batch<T>(src, dst, n, st.m, ncols, st.tw.data());
            } else if (st.radix == 3) {
                if (inverse) dit_r3_batch<T, true>(src, dst, n, st.m, ncols, st.tw.data());
                else         dit_r3_batch<T, false>(src, dst, n, st.m, ncols, st.tw.data());
            } else {
                if (inverse) dit_r5_batch<T, true>(src, dst, n, st.m, ncols, st.tw.data());
                else         dit_r5_batch<T, false>(src, dst, n, st.m, ncols, st.tw.data());
            }
            std::swap(src, dst);
        }
        const std::size_t total = n * ncols;
        if (src != data) std::memcpy(data, src, total * sizeof(ComplexT<T>));
        if (inverse) {
            const T s = T(1) / T(n);
            for (std::size_t i = 0; i < total; ++i) { data[i].re *= s; data[i].im *= s; }
        }
    }

    // L1/L2-tiled batched execution on contiguous [n][ncols]: keeps scratch tiny (<= 64 KB)
    // and avoids cache thrashing when ncols is large (e.g., Z-axis with thousands of columns).
    void exec_batch(ComplexT<T>* data, std::size_t ncols) const {
        if (n <= 1 || ncols == 0) return;
        if (ncols == 1) { std::vector<ComplexT<T>> tmp(scratch_size()); exec_1(data, tmp.data()); return; }
        if (!is_smooth) {
            std::vector<ComplexT<T>> line(n), ltmp(scratch_size());
            for (std::size_t c = 0; c < ncols; ++c) {
                for (std::size_t i = 0; i < n; ++i) line[i] = data[i * ncols + c];
                exec_1(line.data(), ltmp.data());
                for (std::size_t i = 0; i < n; ++i) data[i * ncols + c] = line[i];
            }
            return;
        }
        constexpr std::size_t kTileCols = 32;
        if (ncols <= kTileCols) {
            std::vector<ComplexT<T>> tmp(n * ncols);
            exec_batch_small(data, tmp.data(), ncols);
            return;
        }
        std::vector<ComplexT<T>> tile(n * kTileCols), ttmp(n * kTileCols);
        for (std::size_t c0 = 0; c0 < ncols; c0 += kTileCols) {
            const std::size_t w = std::min(kTileCols, ncols - c0);
            for (std::size_t i = 0; i < n; ++i)
                std::memcpy(tile.data() + i * w, data + i * ncols + c0, w * sizeof(ComplexT<T>));
            exec_batch_small(tile.data(), ttmp.data(), w);
            for (std::size_t i = 0; i < n; ++i)
                std::memcpy(data + i * ncols + c0, tile.data() + i * w, w * sizeof(ComplexT<T>));
        }
    }
};

inline std::size_t max_kept_freq(std::size_t n, double fraction) {
    const double limit = fraction * double(n) / 2.0;
    std::size_t kmax = 0;
    for (std::size_t k = 0; k <= n / 2; ++k) {
        if (double(k) <= limit) kmax = k;
        else break;
    }
    return kmax;
}

inline std::vector<std::size_t> kept_freq_indices(std::size_t n, double fraction) {
    const double limit = fraction * double(n) / 2.0;
    std::vector<std::size_t> out;
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t f = k < n - k ? k : n - k;
        if (double(f) <= limit) out.push_back(k);
    }
    return out;
}

template<class T, int D>
inline std::vector<ComplexT<T>> rfft_low_box(const T* real_in, const GridND<D>& g, double fraction,
                                             const StockhamPlan<T>& plan_x,
                                             const StockhamPlan<T>& plan_y,
                                             const StockhamPlan<T>* plan_z,
                                             const std::vector<std::size_t>& ky_list,
                                             const std::vector<std::size_t>& kz_list) {
    const std::size_t nx = g.n[D - 1];
    const std::size_t wx = max_kept_freq(nx, fraction) + 1;
    const std::size_t ny = g.n[D - 2];
    const std::size_t nz = (D == 3) ? g.n[0] : 1;
    const std::size_t nky = ky_list.size();
    const std::size_t nkz = (D == 3) ? kz_list.size() : 1;

    std::vector<ComplexT<T>> xbuf(nx), xtmp(plan_x.scratch_size());
    std::vector<ComplexT<T>> ybuf(ny * wx);
    std::vector<ComplexT<T>> zfull((D == 3) ? (nz * nky * wx) : (nky * wx));

    for (std::size_t z = 0; z < nz; ++z) {
        const T* slice = real_in + z * ny * nx;
        std::size_t y = 0;
        for (; y + 1 < ny; y += 2) {
            const T* r0 = slice + y * nx;
            const T* r1 = slice + (y + 1) * nx;
            for (std::size_t x = 0; x < nx; ++x) xbuf[x] = {r0[x], r1[x]};
            plan_x.exec_1(xbuf.data(), xtmp.data());
            ComplexT<T>* o0 = ybuf.data() + y * wx;
            ComplexT<T>* o1 = ybuf.data() + (y + 1) * wx;
            o0[0] = {xbuf[0].re, T(0)};
            o1[0] = {xbuf[0].im, T(0)};
            for (std::size_t k = 1; k < wx; ++k) {
                const ComplexT<T> zk = xbuf[k], zm = xbuf[nx - k];
                o0[k] = {T(0.5) * (zk.re + zm.re), T(0.5) * (zk.im - zm.im)};
                o1[k] = {T(0.5) * (zk.im + zm.im), T(-0.5) * (zk.re - zm.re)};
            }
        }
        if (y < ny) {
            const T* r0 = slice + y * nx;
            for (std::size_t x = 0; x < nx; ++x) xbuf[x] = {r0[x], T(0)};
            plan_x.exec_1(xbuf.data(), xtmp.data());
            ComplexT<T>* o0 = ybuf.data() + y * wx;
            for (std::size_t k = 0; k < wx; ++k) o0[k] = xbuf[k];
        }
        plan_y.exec_batch(ybuf.data(), wx);
        ComplexT<T>* zrow = zfull.data() + z * nky * wx;
        if (nky == ny) {
            std::memcpy(zrow, ybuf.data(), ny * wx * sizeof(ComplexT<T>));
        } else {
            for (std::size_t ik = 0; ik < nky; ++ik)
                std::memcpy(zrow + ik * wx, ybuf.data() + ky_list[ik] * wx, wx * sizeof(ComplexT<T>));
        }
    }

    if constexpr (D == 2) {
        return zfull;
    } else {
        const std::size_t n_zcols = nky * wx;
        plan_z->exec_batch(zfull.data(), n_zcols);
        if (nkz == nz) return zfull;
        std::vector<ComplexT<T>> out(nkz * n_zcols);
        for (std::size_t iz = 0; iz < nkz; ++iz)
            std::memcpy(out.data() + iz * n_zcols, zfull.data() + kz_list[iz] * n_zcols, n_zcols * sizeof(ComplexT<T>));
        return out;
    }
}

template<class T, int D, bool AddToDest>
inline void irfft_low_box(std::vector<ComplexT<T>>& box, T* real_out, const GridND<D>& g, double fraction,
                          const StockhamPlan<T>& iplan_x,
                          const StockhamPlan<T>& iplan_y,
                          const StockhamPlan<T>* iplan_z,
                          const std::vector<std::size_t>& ky_list,
                          const std::vector<std::size_t>& kz_list) {
    const std::size_t nx = g.n[D - 1];
    const std::size_t wx = max_kept_freq(nx, fraction) + 1;
    const std::size_t ny = g.n[D - 2];
    const std::size_t nz = (D == 3) ? g.n[0] : 1;
    const std::size_t nky = ky_list.size();
    const std::size_t nkz = (D == 3) ? kz_list.size() : 1;
    const std::size_t n_zcols = nky * wx;

    std::vector<ComplexT<T>> zfull;
    const ComplexT<T>* zbase = box.data();
    if constexpr (D == 3) {
        if (nkz == nz) {
            iplan_z->exec_batch(box.data(), n_zcols);
            zbase = box.data();
        } else {
            zfull.assign(nz * n_zcols, {0, 0});
            for (std::size_t iz = 0; iz < nkz; ++iz)
                std::memcpy(zfull.data() + kz_list[iz] * n_zcols, box.data() + iz * n_zcols, n_zcols * sizeof(ComplexT<T>));
            iplan_z->exec_batch(zfull.data(), n_zcols);
            zbase = zfull.data();
        }
    }

    std::vector<ComplexT<T>> ybuf(ny * wx);
    std::vector<ComplexT<T>> xbuf(nx), xtmp(iplan_x.scratch_size());
    for (std::size_t z = 0; z < nz; ++z) {
        const ComplexT<T>* zsrc = (D == 3) ? (zbase + z * n_zcols) : box.data();
        if (nky == ny) {
            std::memcpy(ybuf.data(), zsrc, ny * wx * sizeof(ComplexT<T>));
        } else {
            std::fill(ybuf.begin(), ybuf.end(), ComplexT<T>{0, 0});
            for (std::size_t ik = 0; ik < nky; ++ik)
                std::memcpy(ybuf.data() + ky_list[ik] * wx, zsrc + ik * wx, wx * sizeof(ComplexT<T>));
        }
        iplan_y.exec_batch(ybuf.data(), wx);

        T* slice = real_out + z * ny * nx;
        std::size_t y = 0;
        for (; y + 1 < ny; y += 2) {
            const ComplexT<T>* r0 = ybuf.data() + y * wx;
            const ComplexT<T>* r1 = ybuf.data() + (y + 1) * wx;
            std::fill(xbuf.begin(), xbuf.end(), ComplexT<T>{0, 0});
            xbuf[0] = {r0[0].re - r1[0].im, r0[0].im + r1[0].re};
            for (std::size_t k = 1; k < wx; ++k) {
                const ComplexT<T> a = r0[k], b = r1[k];
                xbuf[k] = {a.re - b.im, a.im + b.re};
                if (2 * k != nx) xbuf[nx - k] = {a.re + b.im, -a.im + b.re};
            }
            iplan_x.exec_1(xbuf.data(), xtmp.data());
            T* o0 = slice + y * nx;
            T* o1 = slice + (y + 1) * nx;
            if constexpr (AddToDest) {
                for (std::size_t x = 0; x < nx; ++x) { o0[x] += xbuf[x].re; o1[x] += xbuf[x].im; }
            } else {
                for (std::size_t x = 0; x < nx; ++x) { o0[x] = xbuf[x].re; o1[x] = xbuf[x].im; }
            }
        }
        if (y < ny) {
            const ComplexT<T>* r0 = ybuf.data() + y * wx;
            std::fill(xbuf.begin(), xbuf.end(), ComplexT<T>{0, 0});
            xbuf[0] = r0[0];
            for (std::size_t k = 1; k < wx; ++k) {
                xbuf[k] = r0[k];
                if (2 * k != nx) xbuf[nx - k] = {r0[k].re, -r0[k].im};
            }
            iplan_x.exec_1(xbuf.data(), xtmp.data());
            T* o0 = slice + y * nx;
            if constexpr (AddToDest) {
                for (std::size_t x = 0; x < nx; ++x) o0[x] += xbuf[x].re;
            } else {
                for (std::size_t x = 0; x < nx; ++x) o0[x] = xbuf[x].re;
            }
        }
    }
}

} // namespace fft_cpu_detail

template<class T, int D> inline void fft_volume(std::vector<ComplexT<T>>& data, const GridND<D>& g, bool inverse) {
    for (int a = 0; a < D; ++a) {
        const auto len = g.n[a], stride = g.stride[a], block = len * stride;
        fft_cpu_detail::StockhamPlan<T> plan(len, inverse);
        if (stride == 1) {
            std::vector<ComplexT<T>> tmp(plan.scratch_size());
            for (std::size_t base = 0; base < g.size; base += len)
                plan.exec_1(data.data() + base, tmp.data());
        } else {
            for (std::size_t base = 0; base < g.size; base += block)
                plan.exec_batch(data.data() + base, stride);
        }
    }
}

template<int D> VCR_HD inline bool low_frequency(const GridND<D>& g, std::size_t i, double fraction) {
    for (int a = 0; a < D; ++a) { auto k = g.coord(i, a); k = k < g.n[a] - k ? k : g.n[a] - k; if (double(k) > fraction * double(g.n[a]) / 2) return false; } return true;
}
} // namespace vcr::transforms::volume_detail
