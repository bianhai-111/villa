#pragma once
#include "../core.hpp"

namespace vcr::transforms::median_detail {
struct Comparator { std::size_t low, high; bool minimum = false, maximum = false; };

// Generate an odd-even merge selector, eliminate maximum padding values,
// and prune backwards to the requested rank. SortedGroup permits callers to
// reuse sorted columns instead of sorting every overlapping window again.
template<std::size_t W> struct Network {
    std::array<Comparator, W * 9> comparisons{};
    std::size_t count = 0, output = 0;
};
template<std::size_t N, std::size_t SortedGroup = 1>
constexpr auto make_network() {
    constexpr auto group_width = std::bit_ceil(SortedGroup);
    constexpr auto width = std::bit_ceil((N + SortedGroup - 1) / SortedGroup * group_width);
    Network<width> result;
    std::array<std::size_t, width> wires{};
    for (std::size_t i = 0; i < width; ++i)
        wires[i] = i % group_width < SortedGroup ? i / group_width * SortedGroup + i % group_width : N;
    auto compare = [&](std::size_t low, std::size_t high) {
        if (wires[high] >= N) return;
        if (wires[low] >= N) { std::swap(wires[low], wires[high]); return; }
        result.comparisons[result.count++] = {wires[low], wires[high]};
    };
    auto merge = [&](auto&& self, std::size_t first, std::size_t size, std::size_t stride) -> void {
        const auto step = 2 * stride;
        if (step < size) {
            self(self, first, size, step);
            self(self, first + stride, size, step);
            for (auto i = first + stride; i + stride < first + size; i += step) compare(i, i + stride);
        } else compare(first, first + stride);
    };
    auto sort = [&](auto&& self, std::size_t first, std::size_t size) -> void {
        if (size == group_width) return;
        self(self, first, size / 2);
        self(self, first + size / 2, size / 2);
        merge(merge, first, size, 1);
    };
    sort(sort, 0, width);
    result.output = wires[N / 2];
    std::array<bool, width> needed{}; needed[result.output] = true;
    for (std::size_t i = result.count; i-- > 0;) {
        auto& c = result.comparisons[i];
        c.minimum = needed[c.low]; c.maximum = needed[c.high];
        if (c.minimum || c.maximum) needed[c.low] = needed[c.high] = true;
    }
    std::size_t count = 0;
    for (std::size_t i = 0; i < result.count; ++i)
        if (result.comparisons[i].minimum || result.comparisons[i].maximum)
            result.comparisons[count++] = result.comparisons[i];
    result.count = count;
    return result;
}
inline constexpr auto network = make_network<27>();
inline constexpr auto column_network = make_network<27, 3>();
inline constexpr auto plane_network = make_network<9, 3>();

// By value, with std::min/std::max's exact comparisons ((b < a) ? b : a and (a < b) ? b : a).
template<class T> inline T lesser(T a, T b) { return b < a ? b : a; }
template<class T> inline T greater(T a, T b) { return a < b ? b : a; }
template<class T> inline void exchange(T& a, T& b) { const T low = lesser(a, b), high = greater(a, b); a = low; b = high; }
template<class T> inline T median9(T p0, T p1, T p2, T p3, T p4, T p5, T p6, T p7, T p8) {
    exchange(p1, p2); exchange(p4, p5); exchange(p7, p8);
    exchange(p0, p1); exchange(p3, p4); exchange(p6, p7);
    exchange(p1, p2); exchange(p4, p5); exchange(p7, p8);
    exchange(p0, p3); exchange(p5, p8); exchange(p4, p7);
    exchange(p3, p6); exchange(p1, p4); exchange(p2, p5);
    exchange(p4, p7); exchange(p4, p2); exchange(p6, p4);
    exchange(p4, p2);
    return p4;
}
template<class T> inline T median3_of(T a, T b, T c) { return greater(lesser(a, b), lesser(greater(a, b), c)); }
template<class T> inline void sort3_in(T& a, T& b, T& c) { exchange(a, b); exchange(b, c); exchange(a, b); }

// Each vertical triple is sorted once and shared by the three windows containing it: the
// median of nine is then med3(max of lows, med3 of middles, min of highs), exactly.
template<class T, class Output, class Decode, bool CheckZeros = false>
VCR_TARGET_CLONES bool median9_plane(const T* source, Output& values, std::size_t ny, std::size_t nx,
                                     const std::vector<std::size_t>& iy, const std::vector<std::size_t>& ix, Decode decode) {
    using Bits = std::conditional_t<sizeof(T) == 8, std::uint64_t, std::uint32_t>;
    Bits positive = 0, negative = 0;
    std::vector<T> scratch(3 * nx);
    T* __restrict low = scratch.data(); T* __restrict middle = low + nx; T* __restrict high = middle + nx;
    for (std::size_t y = 0; y < ny; ++y) {
        const T* __restrict a = source + iy[y * 3];
        const T* __restrict b = source + iy[y * 3 + 1];
        const T* __restrict c = source + iy[y * 3 + 2];
        for (std::size_t x = 0; x < nx; ++x) {
            T p = a[x], q = b[x], r = c[x];
            if constexpr (CheckZeros) {
                constexpr Bits sign = Bits(1) << (8 * sizeof(T) - 1);
                const auto bits = std::bit_cast<Bits>(q);
                positive |= Bits(bits == 0); negative |= Bits(bits == sign);
            }
            sort3_in(p, q, r);
            low[x] = p; middle[x] = q; high[x] = r;
        }
        const auto pixel = [&](std::size_t l, std::size_t m, std::size_t r) {
            return median3_of(greater(greater(low[l], low[m]), low[r]), median3_of(middle[l], middle[m], middle[r]),
                              lesser(lesser(high[l], high[m]), high[r]));
        };
        const std::size_t row = y * nx;
        values[row] = decode(pixel(ix[0], ix[1], ix[2]));
        if constexpr (std::is_pointer_v<std::remove_reference_t<decltype(&values[0])>> && std::is_same_v<std::remove_cvref_t<decltype(values[0])>, T>) {
            T* __restrict out = &values[row];
            for (std::size_t x = 1; x + 1 < nx; ++x) out[x] = decode(pixel(x - 1, x, x + 1));
        } else for (std::size_t x = 1; x + 1 < nx; ++x) values[row + x] = decode(pixel(x - 1, x, x + 1));
        if (nx > 1) values[row + nx - 1] = decode(pixel(ix[(nx - 1) * 3], ix[(nx - 1) * 3 + 1], ix[(nx - 1) * 3 + 2]));
    }
    return positive && negative;
}

template<class T>
VCR_TARGET_CLONES void median9_plane_inplace(T* data, std::size_t ny, std::size_t nx,
                                             const std::vector<std::size_t>& iy, const std::vector<std::size_t>& ix) {
    std::vector<T> scratch(5 * nx);
    T* __restrict low = scratch.data(); T* __restrict middle = low + nx; T* __restrict high = middle + nx;
    T* previous = high + nx; T* row = previous + nx;
    for (std::size_t y = 0; y < ny; ++y) {
      {
        const auto source = [&](std::size_t offset) -> const T* { return offset / nx < y ? previous : data + offset; };
        const T* __restrict a = source(iy[y * 3]); const T* __restrict b = source(iy[y * 3 + 1]); const T* __restrict c = source(iy[y * 3 + 2]);
        for (std::size_t x = 0; x < nx; ++x) {
            T p = a[x], q = b[x], r = c[x];
            sort3_in(p, q, r);
            low[x] = p; middle[x] = q; high[x] = r;
        }
        const auto pixel = [&](std::size_t l, std::size_t m, std::size_t r) {
            return median3_of(greater(greater(low[l], low[m]), low[r]), median3_of(middle[l], middle[m], middle[r]),
                              lesser(lesser(high[l], high[m]), high[r]));
        };
        T* __restrict out = row;
        out[0] = pixel(ix[0], ix[1], ix[2]);
        for (std::size_t x = 1; x + 1 < nx; ++x) out[x] = pixel(x - 1, x, x + 1);
        if (nx > 1) out[nx - 1] = pixel(ix[(nx - 1) * 3], ix[(nx - 1) * 3 + 1], ix[(nx - 1) * 3 + 2]);
      }
        std::copy_n(data + y * nx, nx, previous);
        std::copy_n(row, nx, data + y * nx);
    }
}

// Separable 3-stage 3x3x3 median selector (exact for all finite non-mixed-zero inputs):
// 1. Sort each 3-element Z-pencil once per (z, y, x) and reuse across 3 Y rows (3 compares).
// 2. Merge 3 sorted Z-triples across Y into a sorted 9-vector per (z, y, x) (17 compares).
// 3. Monotone-pruned median of 3 adjacent sorted 9-vectors along X (46 compares: 27 -> 15 -> 9 -> 1).
// Writing raw T into a contiguous row buffer keeps the core 46-compare loop 100% SIMD-vectorized
// even when decoding uint8 codes through a float lookup table.
template<class T>
VCR_TARGET_CLONES inline void sort_z_triple_row(
    const T* __restrict a, const T* __restrict b, const T* __restrict c,
    T* __restrict z0, T* __restrict z1, T* __restrict z2, std::size_t nx) {
    for (std::size_t x = 0; x < nx; ++x) {
        T p = a[x], q = b[x], r = c[x];
        sort3_in(p, q, r);
        z0[x] = p; z1[x] = q; z2[x] = r;
    }
}

template<class T>
VCR_TARGET_CLONES inline void merge_3x3_row(
    const T* __restrict a0, const T* __restrict a1, const T* __restrict a2,
    const T* __restrict b0, const T* __restrict b1, const T* __restrict b2,
    const T* __restrict c0, const T* __restrict c1, const T* __restrict c2,
    T* __restrict s0, T* __restrict s1, T* __restrict s2,
    T* __restrict s3, T* __restrict s4, T* __restrict s5,
    T* __restrict s6, T* __restrict s7, T* __restrict s8, std::size_t nx) {
    for (std::size_t x = 0; x < nx; ++x) {
        T u0 = a0[x], u1 = b0[x], u2 = c0[x]; sort3_in(u0, u1, u2);
        T v0 = a1[x], v1 = b1[x], v2 = c1[x]; sort3_in(v0, v1, v2);
        T w0 = a2[x], w1 = b2[x], w2 = c2[x]; sort3_in(w0, w1, w2);
        T x0 = u1, x1 = v0, x2 = u2, x3 = v1, x4 = w0, x5 = v2, x6 = w1;
        exchange(x0, x1);
        exchange(x5, x6);
        exchange(x2, x4);
        exchange(x1, x2);
        exchange(x4, x5);
        sort3_in(x2, x3, x4);
        s0[x] = u0; s1[x] = x0; s2[x] = x1;
        s3[x] = x2; s4[x] = x3; s5[x] = x4;
        s6[x] = x5; s7[x] = x6; s8[x] = w2;
    }
}

template<class T> inline T median_3x9_at(const T* __restrict s, std::size_t nx, std::size_t l, std::size_t m, std::size_t r) {
    const T* c0 = s;          const T* c1 = s + nx;     const T* c2 = s + 2 * nx;
    const T* c3 = s + 3 * nx; const T* c4 = s + 4 * nx; const T* c5 = s + 5 * nx;
    const T* c6 = s + 6 * nx; const T* c7 = s + 7 * nx; const T* c8 = s + 8 * nx;
    const T p0 = greater(greater(c0[l], c0[m]), c0[r]);
    const T p1 = greater(greater(c1[l], c1[m]), c1[r]);
    T t0 = c2[l], q0 = c2[m], p2 = c2[r]; sort3_in(t0, q0, p2);
    T t1 = c3[l], q1 = c3[m], p3 = c3[r]; sort3_in(t1, q1, p3);
    T r0 = c4[l], q2 = c4[m], p4 = c4[r]; sort3_in(r0, q2, p4);
    T r1 = c5[l], q3 = c5[m], t2 = c5[r]; sort3_in(r1, q3, t2);
    T r2 = c6[l], q4 = c6[m], t3 = c6[r]; sort3_in(r2, q4, t3);
    const T r3 = lesser(lesser(c7[l], c7[m]), c7[r]);
    const T r4 = lesser(lesser(c8[l], c8[m]), c8[r]);
    const T x0 = greater(greater(p0, q0), r0);
    T u0 = p1, y0 = q1, x1 = r1; sort3_in(u0, y0, x1);
    T z0 = p2, y1 = q2, x2 = r2; sort3_in(z0, y1, x2);
    T z1 = p3, y2 = q3, u1 = r3; sort3_in(z1, y2, u1);
    const T z2 = lesser(lesser(p4, q4), r4);
    return median3_of(greater(greater(x0, y0), z0), median3_of(x1, y1, z1), lesser(lesser(x2, y2), z2));
}

template<class T>
VCR_TARGET_CLONES inline void median_3x9_row_raw(
    const T* __restrict s, std::size_t nx, const std::size_t* __restrict ix, T* __restrict out) {
    out[0] = median_3x9_at(s, nx, ix[0], ix[1], ix[2]);
    for (std::size_t x = 1; x + 1 < nx; ++x)
        out[x] = median_3x9_at(s, nx, x - 1, x, x + 1);
    if (nx > 1)
        out[nx - 1] = median_3x9_at(s, nx, ix[(nx - 1) * 3], ix[(nx - 1) * 3 + 1], ix[(nx - 1) * 3 + 2]);
}

template<class T, class Output, class Decode>
void median27_volume(const T* source, Output& values, std::size_t nz, std::size_t ny, std::size_t nx,
                     const std::vector<std::size_t>& iz, const std::vector<std::size_t>& iy,
                     const std::vector<std::size_t>& ix, Decode decode) {
    constexpr bool direct_out = std::is_pointer_v<std::remove_reference_t<decltype(&values[0])>> &&
                                std::is_same_v<std::remove_cvref_t<decltype(values[0])>, T>;
    std::vector<T> zcache(9 * nx);
    std::vector<T> sbuf(9 * nx);
    std::vector<T> rowbuf(direct_out ? 0 : nx);
    for (std::size_t z = 0; z < nz; ++z) {
        const T* p0 = source + iz[z * 3];
        const T* p1 = source + iz[z * 3 + 1];
        const T* p2 = source + iz[z * 3 + 2];
        std::array<std::size_t, 3> cached{std::size_t(-1), std::size_t(-1), std::size_t(-1)};
        auto ensure_row = [&](std::size_t r) -> const T* {
            const std::size_t slot = r % 3;
            T* base = zcache.data() + slot * 3 * nx;
            if (cached[slot] != r) {
                const std::size_t roff = r * nx;
                sort_z_triple_row(p0 + roff, p1 + roff, p2 + roff, base, base + nx, base + 2 * nx, nx);
                cached[slot] = r;
            }
            return base;
        };
        for (std::size_t y = 0; y < ny; ++y) {
            const std::size_t r0 = iy[y * 3] / nx;
            const std::size_t r1 = iy[y * 3 + 1] / nx;
            const std::size_t r2 = iy[y * 3 + 2] / nx;
            const T* a = ensure_row(r0);
            const T* b = ensure_row(r1);
            const T* c = ensure_row(r2);
            T* s = sbuf.data();
            merge_3x3_row(a, a + nx, a + 2 * nx, b, b + nx, b + 2 * nx, c, c + nx, c + 2 * nx,
                          s, s + nx, s + 2 * nx, s + 3 * nx, s + 4 * nx, s + 5 * nx,
                          s + 6 * nx, s + 7 * nx, s + 8 * nx, nx);
            const std::size_t row_base = (z * ny + y) * nx;
            if constexpr (direct_out) {
                T* __restrict out = &values[row_base];
                median_3x9_row_raw(s, nx, ix.data(), out);
                for (std::size_t x = 0; x < nx; ++x) out[x] = decode(out[x]);
            } else {
                median_3x9_row_raw(s, nx, ix.data(), rowbuf.data());
                for (std::size_t x = 0; x < nx; ++x) values[row_base + x] = decode(rowbuf[x]);
            }
        }
    }
}

// 16-bin SIMD helpers + 4-level parallel reduction tree for lazy two-level Perreault-Hebert histograms.
template<class H>
VCR_TARGET_CLONES inline void hist16_slide(
    H* __restrict h, const std::uint8_t* __restrict pl, const std::uint8_t* __restrict pe) {
    for (std::size_t i = 0; i < 16; ++i)
        h[i] = static_cast<H>(static_cast<int>(h[i]) + static_cast<int>(pe[i]) - static_cast<int>(pl[i]));
}

template<class H>
VCR_TARGET_CLONES inline void hist16_add(H* __restrict h, const std::uint8_t* __restrict p) {
    for (std::size_t i = 0; i < 16; ++i) h[i] = static_cast<H>(h[i] + p[i]);
}

template<class H>
inline std::pair<std::size_t, std::size_t> find16_tree(const H* __restrict h, std::size_t target) {
    const std::size_t p0 = std::size_t(h[0]) + h[1],   p1 = std::size_t(h[2]) + h[3];
    const std::size_t p2 = std::size_t(h[4]) + h[5],   p3 = std::size_t(h[6]) + h[7];
    const std::size_t p4 = std::size_t(h[8]) + h[9],   p5 = std::size_t(h[10]) + h[11];
    const std::size_t p6 = std::size_t(h[12]) + h[13];
    const std::size_t q0 = p0 + p1, q1 = p2 + p3, q2 = p4 + p5;
    const std::size_t h0 = q0 + q1;
    std::size_t idx = 0, acc = 0;
    if (acc + h0 <= target) { acc += h0; idx += 8; }
    const std::size_t q = (idx == 0) ? q0 : q2;
    if (acc + q <= target) { acc += q; idx += 4; }
    const std::size_t p = (idx == 0) ? p0 : (idx == 4) ? p2 : (idx == 8) ? p4 : p6;
    if (acc + p <= target) { acc += p; idx += 2; }
    if (acc + h[idx] <= target) { acc += h[idx]; idx += 1; }
    return {idx, acc};
}

template<class H>
inline void sync_fine_slice(
    H* __restrict fine_g, int& last, std::size_t x, std::size_t k,
    const std::size_t* __restrict ix, const std::uint8_t* __restrict pencils, std::size_t g) {
    const int xi = int(x);
    if (last == xi) return;
    const std::size_t goff = g << 4;
    if (last >= 0 && last == xi - 1) {
        const std::size_t leave = ix[(x - 1) * k];
        const std::size_t enter = ix[x * k + k - 1];
        if (leave != enter)
            hist16_slide(fine_g, pencils + leave * 256 + goff, pencils + enter * 256 + goff);
    } else if (last >= 0 && xi - last < int(k)) {
        for (int p = last; p < xi; ++p) {
            const std::size_t leave = ix[std::size_t(p) * k];
            const std::size_t enter = ix[std::size_t(p + 1) * k + k - 1];
            if (leave != enter)
                hist16_slide(fine_g, pencils + leave * 256 + goff, pencils + enter * 256 + goff);
        }
    } else {
        std::memset(fine_g, 0, 16 * sizeof(H));
        for (std::size_t dx = 0; dx < k; ++dx)
            hist16_add(fine_g, pencils + ix[x * k + dx] * 256 + goff);
    }
    last = xi;
}

template<std::size_t lanes = 32, class T, class Output, class Decode>
void median3_filter(const T* source, Output& values, const Grid& grid,
                    const std::vector<std::size_t>& iz, const std::vector<std::size_t>& iy,
                    const std::vector<std::size_t>& ix, Decode decode) {
    if (grid.shape.size() == 2) {
        median9_plane(source, values, grid.shape[0], grid.shape[1], iy, ix, decode);
        return;
    }
    median27_volume(source, values, grid.shape[0], grid.shape[1], grid.shape[2], iz, iy, ix, decode);
}

template<class T> VCR_TARGET_CLONES bool mixed_zeros(const T* values, std::size_t n) {
    if constexpr (std::is_floating_point_v<T>) {
        using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        constexpr Bits sign = Bits(1) << (8 * sizeof(T) - 1);
        Bits positive = 0, negative = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto bits = std::bit_cast<Bits>(values[i]);
            positive |= Bits(bits == 0); negative |= Bits(bits == sign);
        }
        return positive && negative;
    } else return false;
}
template<class T>
bool median3(std::vector<T>& values, const Grid& grid,
             const std::vector<std::size_t>& iz, const std::vector<std::size_t>& iy,
             const std::vector<std::size_t>& ix) {
    if (mixed_zeros(values.data(), values.size())) return false;
    const auto source = values;
    median3_filter(source.data(), values, grid, iz, iy, ix, [](T value) { return value; });
    return true;
}
} // namespace vcr::transforms::median_detail
