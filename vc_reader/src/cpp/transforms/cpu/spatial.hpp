#pragma once
#include "../ops/spatial.hpp"
#include "../shared/resize_plan.hpp"
#include "intensity.hpp"
#include "../shared/elastic.hpp"
#include "../../directional_math.hpp"
#include "../../sampling_math.hpp"

namespace vcr::transforms {
using Matrix = std::vector<double>;
inline Matrix identity(std::size_t d) { Matrix m(d * d); for (std::size_t i = 0; i < d; ++i) m[i * d + i] = 1; return m; }
inline Matrix multiply(const Matrix& a, const Matrix& b, std::size_t d) {
    Matrix out(d * d); for (std::size_t i = 0; i < d; ++i) for (std::size_t j = 0; j < d; ++j)
        for (std::size_t k = 0; k < d; ++k) out[i * d + j] += a[i * d + k] * b[k * d + j];
    return out;
}
inline Matrix inverse(Matrix a, std::size_t d) {
    auto out = identity(d);
    for (std::size_t j = 0; j < d; ++j) {
        std::size_t pivot = j; for (std::size_t i = j + 1; i < d; ++i) if (std::abs(a[i * d + j]) > std::abs(a[pivot * d + j])) pivot = i;
        require(std::isfinite(a[pivot * d + j]) && std::abs(a[pivot * d + j]) > 1e-12, "singular spatial transform");
        for (std::size_t k = 0; k < d; ++k) { std::swap(a[j * d + k], a[pivot * d + k]); std::swap(out[j * d + k], out[pivot * d + k]); }
        double scale = a[j * d + j]; for (std::size_t k = 0; k < d; ++k) { a[j * d + k] /= scale; out[j * d + k] /= scale; }
        for (std::size_t i = 0; i < d; ++i) if (i != j) {
            double factor = a[i * d + j]; for (std::size_t k = 0; k < d; ++k) { a[i * d + k] -= factor * a[j * d + k]; out[i * d + k] -= factor * out[j * d + k]; }
        }
    }
    return out;
}
using Point = std::array<double, 3>;
inline Point matvec(const Matrix& m, Point v, std::size_t d) {
    vcr::direction::apply(m.data(), v.data(), int(d));
    for (std::size_t i=0; i<3; ++i) if (i>=d) v[i]=0;
    return v;
}
inline std::int64_t nearest_index(double q, int mode) {
    auto lo = std::int64_t(std::floor(q)); auto fraction = q - lo;
    return mode == 2 ? lo : lo + nearest_rounds_up(fraction);
}
template<std::size_t D = 0, bool Validity = false, class Real, class F> Real linear_value(const Grid& g, std::array<Real,3> q, bool border, double fill, F&& get) {
    std::int64_t lo[3]; Real fraction[3]; const auto d = D ? D : g.shape.size();
    for (std::size_t a = 0; a < d; ++a) {
        require(std::isfinite(q[a]), "nonfinite sampling coordinate");
        if (border) q[a] = std::clamp(q[a], Real(0), Real(g.shape[a] - 1));
        if (q[a] < -1 || q[a] > Real(g.shape[a])) return fill;
        sampling::splitCoordinate(q[a], 0, lo[a], fraction[a]);
    }
    const auto finish = [&](Real value) -> Real {
        if constexpr(std::is_same_v<Real,float>) if(!std::isfinite(value)) {
            const Point wide{double(q[0]),double(q[1]),double(q[2])};
            return Real(linear_value<D,Validity>(g,wide,border,fill,[&](auto at){return double(get(at));}));
        }
        return value;
    };
    // Interior stencils need no per-corner bounds checks. Keep the corner and
    // weight multiplication order identical to the boundary path below.
    bool interior = true;
    std::size_t base = 0;
    for (std::size_t a = 0; a < d; ++a) {
        interior &= lo[a] >= 0 && lo[a] + 1 < std::int64_t(g.shape[a]);
        if (lo[a] >= 0) base += std::size_t(lo[a]) * g.stride[a];
    }
    Real result = 0;
    if (interior) {
        for (std::size_t corner = 0; corner < (std::size_t(1) << d); ++corner) {
            std::size_t at = base; Real weight = 1;
            for (std::size_t a = 0; a < d; ++a) {
                auto bit = (corner >> a) & 1;
                weight *= bit ? fraction[a] : 1 - fraction[a];
                if (bit) at += g.stride[a];
            }
            if (weight) {
                if constexpr (Validity) { if (get(at) < 1.) return 0.; }
                else result += weight * get(at);
            }
        }
        return finish(Validity ? Real(1) : result);
    }
    for (std::size_t corner = 0; corner < (std::size_t(1) << d); ++corner) {
        bool valid = true; std::size_t at = 0; Real weight = 1;
        for (std::size_t a = 0; a < d; ++a) {
            auto bit = (corner >> a) & 1; auto x = lo[a] + std::int64_t(bit);
            weight *= bit ? fraction[a] : 1 - fraction[a];
            if (x < 0 || x >= std::int64_t(g.shape[a])) valid = false;
            else at += std::size_t(x) * g.stride[a];
        }
        if (weight) {
            if constexpr (Validity) { if ((valid ? Real(get(at)) : Real(fill)) < 1.) return 0.; }
            else result += weight * (valid ? Real(get(at)) : Real(fill));
        }
    }
    return finish(Validity ? Real(1) : result);
}
inline Point backward(const Parameters& p, Point out) {
    auto d = p.shape.size(); auto q = matvec(p.matrix, out, d);
    for (std::size_t a = 0; a < d; ++a) q[a] += p.offset[a];
    if (!p.field.empty()) {
        Grid g(p.shape);
        for (std::size_t a = 0; a < d; ++a) q[a] += linear_value(g, out, true, 0, [&](auto i) { return p.field[i * d + a]; });
    }
    return q;
}
inline Matrix jacobian(const Parameters& p, Point out) {
    auto d = p.shape.size(); auto j = p.matrix;
    if (!p.field.empty()) {
        for (std::size_t a = 0; a < d; ++a) {
            Point lo = out, hi = out; lo[a] -= .5; hi[a] += .5;
            auto v0 = backward(p, lo), v1 = backward(p, hi);
            for (std::size_t b = 0; b < d; ++b) j[b * d + a] = v1[b] - v0[b];
        }
    }
    return j;
}
inline Point forward(const Parameters& p, Point source) {
    auto d = p.shape.size(); Point offset = source;
    for (std::size_t a = 0; a < d; ++a) offset[a] -= p.offset[a];
    Point out = matvec(inverse(p.matrix, d), offset, d);
    if (p.field.empty()) return out;
    for (int iteration = 0; iteration < 50; ++iteration) {
        auto q = backward(p, out); double error = 0;
        for (std::size_t a = 0; a < d; ++a) { q[a] -= source[a]; error = std::max(error, std::abs(q[a])); }
        if (error < 1e-7) return out;
        auto step = matvec(inverse(jacobian(p, out), d), q, d);
        for (std::size_t a = 0; a < d; ++a) out[a] -= step[a];
    }
    throw std::invalid_argument("deformation inverse failed to converge for a point; reduce deformation strength");
}
// Exact geometry is a signed axis permutation plus an integer translation.
// Compute row addresses once, then copy contiguous runs or gather by stride.
inline bool resample_exact(const Array& src, Array& out, const Parameters& p, double fill, bool validity) {
    if (!p.exact || !p.field.empty() || p.border) return false;
    Grid input(src.spatial()), output(p.shape);
    const auto d = p.shape.size();
    std::array<std::vector<std::ptrdiff_t>, 3> offsets;
    constexpr auto invalid = std::numeric_limits<std::ptrdiff_t>::min();
    std::ptrdiff_t xstep = 0;
    for (std::size_t b = 0; b < d; ++b) {
        std::size_t a = 0;
        while (a < d && p.matrix[a * d + b] == 0) ++a;
        if (a == d || std::abs(p.matrix[a * d + b]) != 1 || std::floor(p.offset[a]) != p.offset[a]) return false;
        for (std::size_t j = 0; j < d; ++j)
            if (j != b && p.matrix[a * d + j] != 0) return false;
        auto sign = std::ptrdiff_t(p.matrix[a * d + b]);
        if (b + 1 == d) xstep = sign * std::ptrdiff_t(input.stride[a]);
        offsets[b].resize(p.shape[b]);
        for (std::size_t x = 0; x < p.shape[b]; ++x) {
            auto at = std::ptrdiff_t(p.offset[a]) + sign * std::ptrdiff_t(x);
            offsets[b][x] = at >= 0 && at < std::ptrdiff_t(input.shape[a]) ? at * std::ptrdiff_t(input.stride[a]) : invalid;
        }
    }
    const auto nx = p.shape.back(), ny = p.shape[d - 2], nz = d == 3 ? p.shape[0] : 1;
    const auto& xs = offsets[d - 1];
    std::size_t begin = 0, end = nx;
    while (begin < nx && xs[begin] == invalid) ++begin;
    while (end > begin && xs[end - 1] == invalid) --end;
    // Validate the fill only when padding is actually required, as in resample.
    bool padding = false;
    for (std::size_t a = 0; a < d; ++a)
        padding |= std::find(offsets[a].begin(), offsets[a].end(), invalid) != offsets[a].end();
    if (padding) out.set(0, validity ? double(fill >= 1.) : fill);
    src.typed([&](const auto* source) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(source)>>;
        auto* dest = static_cast<T*>(out.data());
        T pad = padding ? dest[0] : T{};
        for (std::size_t c = 0; c < src.shape[0]; ++c)
            for (std::size_t z = 0; z < nz; ++z) for (std::size_t y = 0; y < ny; ++y) {
                auto* row = dest + c * output.size + (z * ny + y) * nx;
                auto zo = d == 3 ? offsets[0][z] : 0, yo = offsets[d - 2][y];
                if (zo == invalid || yo == invalid || begin == end) { std::fill(row, row + nx, pad); continue; }
                std::fill(row, row + begin, pad); std::fill(row + end, row + nx, pad);
                const auto* from = source + c * input.size + zo + yo + xs[begin];
                if (xstep == 1) std::copy_n(from, end - begin, row + begin);
                else if (xstep == -1) std::reverse_copy(from - (end - begin - 1), from + 1, row + begin);
                else for (std::size_t x = begin; x < end; ++x) row[x] = from[std::ptrdiff_t(x - begin) * xstep];
            }
    });
    return true;
}
// Infer this from the dense field so saved replay plans need no new metadata.
// General deformations normally fail the check within their first voxel.
inline std::size_t displacement_axis(const Parameters& p) {
    const auto d = p.shape.size();
    if (p.field.empty() || p.matrix != identity(d) ||
        std::any_of(p.offset.begin(), p.offset.end(), [](double v) { return v != 0; })) return d;
    std::size_t chosen = d;
    for (std::size_t i = 0; i < p.field.size(); i += d)
        for (std::size_t a = 0; a < d; ++a) if (p.field[i + a] != 0) {
            if (chosen != d && chosen != a) return d;
            chosen = a;
        }
    return chosen == d ? 0 : chosen;
}
template<class Real> inline void resample_axis_displacement(const Array& src, Array& out, const Parameters& p,
                                       std::size_t axis, bool nearest, double fill) {
    Grid grid(p.shape), line({p.shape[axis]});
    const auto d = p.shape.size(), extent = p.shape[axis], step = grid.stride[axis];
    src.typed([&](const auto* source) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(source)>>;
        auto* destination = static_cast<T*>(out.data());
        for (std::size_t block = 0; block < grid.size; block += extent * step)
            for (std::size_t x = 0; x < extent; ++x)
                for (std::size_t j = 0; j < step; ++j) {
                    const auto i = block + x * step + j, base = block + j;
                    std::array<Real,3> q{Real(x) + p.field[i * d + axis], 0, 0};
                    if (nearest) {
                        require(std::isfinite(q[0]), "nonfinite sampling coordinate");
                        if (p.border) q[0] = std::clamp(q[0], Real(0), Real(extent - 1));
                        auto at = q[0] < -1 || q[0] > Real(extent) ? -1 : nearest_index(q[0], p.nearest_mode);
                        for (std::size_t c = 0; c < src.shape[0]; ++c)
                            if (at >= 0 && at < std::int64_t(extent)) destination[c * grid.size + i] = source[c * grid.size + base + std::size_t(at) * step];
                            else out.set(c * grid.size + i, fill);
                    } else {
                        for (std::size_t c = 0; c < src.shape[0]; ++c) {
                            // The omitted axes have fraction zero, so their
                            // weights are exactly one. Keep low/high corner
                            // accumulation (including the initial +0) unchanged.
                            // A literal border flag keeps this inlined; a runtime one is ~3x slower.
                            const auto get = [&](auto at) { return Real(source[c * grid.size + base + at * step]); };
                            Real value = p.border ? linear_value<1>(line, q, true, fill, get) : linear_value<1>(line, q, false, fill, get);
                            if constexpr (std::is_floating_point_v<T>) destination[c * grid.size + i] = static_cast<T>(value);
                            else out.set(c * grid.size + i, value);
                        }
                    }
                }
    });
}
// Float32 has enough resolution for ordinary crop-local resampling. Use a
// conservative absolute error budget; large coordinates/cancelling affine terms
// need more mantissa bits.
inline bool geometry_float32(const Parameters& p, const Shape& input) {
    constexpr double budget = 1e-3, roundoff = 8 * std::numeric_limits<float>::epsilon();
    for (std::size_t a=0;a<p.shape.size();++a) {
        double bound=std::abs(p.offset[a]);
        for (std::size_t b=0;b<p.shape.size();++b) bound += std::abs(p.matrix[a*p.shape.size()+b])*double(p.shape[b]-1);
        // For in-bounds samples, |displacement| <= |affine| + input extent.
        // Coordinates far outside the input require no subvoxel precision.
        bound = 2*bound + double(input[a]) + 1;
        if (bound*roundoff > budget) return false;
    }
    return true;
}
namespace spatial_detail {
template<class T> inline bool all_finite(const T* values, std::size_t n) {
    if constexpr (std::is_same_v<T, float>) {
        std::uint32_t bad = 0;
        for (std::size_t i = 0; i < n; ++i)
            bad |= std::uint32_t((std::bit_cast<std::uint32_t>(values[i]) & 0x7f800000u) == 0x7f800000u);
        return bad == 0;
    } else if constexpr (std::is_same_v<T, double>) {
        std::uint64_t bad = 0;
        for (std::size_t i = 0; i < n; ++i)
            bad |= std::uint64_t((std::bit_cast<std::uint64_t>(values[i]) & UINT64_C(0x7ff0000000000000)) == UINT64_C(0x7ff0000000000000));
        return bad == 0;
    } else {
        return true;
    }
}
template<class Real> inline bool affine_coords_finite(const Parameters& p, std::size_t d) {
    double max_dim = 0;
    for (std::size_t a = 0; a < d; ++a) max_dim = std::max(max_dim, double(p.shape[a]));
    const double lim = double(std::numeric_limits<Real>::max()) / 16.0;
    for (std::size_t a = 0; a < d; ++a) {
        if (!std::isfinite(p.offset[a])) return false;
        double bound = std::abs(p.offset[a]);
        for (std::size_t b = 0; b < d; ++b) {
            if (!std::isfinite(p.matrix[a * d + b])) return false;
            bound += std::abs(p.matrix[a * d + b]) * max_dim;
        }
        if (!(bound < lim)) return false;
    }
    return true;
}
template<class Real, class T> VCR_TARGET_CLONES inline void affine_3d_nearest_interior_1c(
    const T* __restrict source, T* __restrict dst_row, std::size_t in_b, std::size_t in_e,
    std::size_t s0, std::size_t s1, Real b0, Real b1, Real b2,
    Real m0, Real m1, Real m2, Real o0, Real o1, Real o2, int nmode) {
    if (nmode == 2) {
        for (std::size_t x = in_b; x < in_e; ++x) {
            const Real rx = Real(x);
            const std::size_t i0 = std::size_t(std::floor((b0 + m0 * rx) + o0));
            const std::size_t i1 = std::size_t(std::floor((b1 + m1 * rx) + o1));
            const std::size_t i2 = std::size_t(std::floor((b2 + m2 * rx) + o2));
            dst_row[x] = source[i0 * s0 + i1 * s1 + i2];
        }
    } else {
        for (std::size_t x = in_b; x < in_e; ++x) {
            const Real rx = Real(x);
            const Real q0 = (b0 + m0 * rx) + o0;
            const Real q1 = (b1 + m1 * rx) + o1;
            const Real q2 = (b2 + m2 * rx) + o2;
            const Real fl0 = std::floor(q0), fl1 = std::floor(q1), fl2 = std::floor(q2);
            const std::size_t i0 = std::size_t(fl0) + std::size_t(vcr::nearest_rounds_up(q0 - fl0));
            const std::size_t i1 = std::size_t(fl1) + std::size_t(vcr::nearest_rounds_up(q1 - fl1));
            const std::size_t i2 = std::size_t(fl2) + std::size_t(vcr::nearest_rounds_up(q2 - fl2));
            dst_row[x] = source[i0 * s0 + i1 * s1 + i2];
        }
    }
}
template<class Real, class T> VCR_TARGET_CLONES inline void affine_2d_nearest_interior_1c(
    const T* __restrict source, T* __restrict dst_row, std::size_t in_b, std::size_t in_e,
    std::size_t s0, Real b0, Real b1, Real m0, Real m1, Real o0, Real o1, int nmode) {
    if (nmode == 2) {
        for (std::size_t x = in_b; x < in_e; ++x) {
            const Real rx = Real(x);
            const std::size_t i0 = std::size_t(std::floor((b0 + m0 * rx) + o0));
            const std::size_t i1 = std::size_t(std::floor((b1 + m1 * rx) + o1));
            dst_row[x] = source[i0 * s0 + i1];
        }
    } else {
        for (std::size_t x = in_b; x < in_e; ++x) {
            const Real rx = Real(x);
            const Real q0 = (b0 + m0 * rx) + o0;
            const Real q1 = (b1 + m1 * rx) + o1;
            const Real fl0 = std::floor(q0), fl1 = std::floor(q1);
            const std::size_t i0 = std::size_t(fl0) + std::size_t(vcr::nearest_rounds_up(q0 - fl0));
            const std::size_t i1 = std::size_t(fl1) + std::size_t(vcr::nearest_rounds_up(q1 - fl1));
            dst_row[x] = source[i0 * s0 + i1];
        }
    }
}
template<class Real, bool Border, class T> VCR_TARGET_CLONES inline void affine_3d_linear_interior_1c(
    const T* __restrict source, T* __restrict dst_row, std::size_t in_b, std::size_t in_e,
    std::size_t s0, std::size_t s1, Real b0, Real b1, Real b2,
    Real m0, Real m1, Real m2, Real o0, Real o1, Real o2,
    const Grid& input, double fill) {
    for (std::size_t x = in_b; x < in_e; ++x) {
        const Real rx = Real(x);
        const Real q0 = (b0 + m0 * rx) + o0;
        const Real q1 = (b1 + m1 * rx) + o1;
        const Real q2 = (b2 + m2 * rx) + o2;
        const Real fl0 = std::floor(q0), fl1 = std::floor(q1), fl2 = std::floor(q2);
        const Real f0 = q0 - fl0, f1 = q1 - fl1, f2 = q2 - fl2;
        const Real g0 = Real(1) - f0, g1 = Real(1) - f1, g2 = Real(1) - f2;
        const Real w00 = g0 * g1, w10 = f0 * g1, w01 = g0 * f1, w11 = f0 * f1;
        const T* p00 = source + std::size_t(fl0) * s0 + std::size_t(fl1) * s1 + std::size_t(fl2);
        const T* p10 = p00 + s0;
        const T* p01 = p00 + s1;
        const T* p11 = p10 + s1;
        Real res = 0;
        res += (w00 * g2) * Real(p00[0]);
        res += (w10 * g2) * Real(p10[0]);
        res += (w01 * g2) * Real(p01[0]);
        res += (w11 * g2) * Real(p11[0]);
        res += (w00 * f2) * Real(p00[1]);
        res += (w10 * f2) * Real(p10[1]);
        res += (w01 * f2) * Real(p01[1]);
        res += (w11 * f2) * Real(p11[1]);
        if constexpr (std::is_same_v<Real, float>) {
            if (!std::isfinite(res)) [[unlikely]] {
                auto get = [&](auto at) { return double(source[at]); };
                res = Real(linear_value<3>(input, Point{double(q0), double(q1), double(q2)}, Border, fill, get));
            }
        }
        dst_row[x] = static_cast<T>(res);
    }
}
template<class Real, bool Border, class T> VCR_TARGET_CLONES inline void affine_2d_linear_interior_1c(
    const T* __restrict source, T* __restrict dst_row, std::size_t in_b, std::size_t in_e,
    std::size_t s0, Real b0, Real b1, Real m0, Real m1, Real o0, Real o1,
    const Grid& input, double fill) {
    for (std::size_t x = in_b; x < in_e; ++x) {
        const Real rx = Real(x);
        const Real q0 = (b0 + m0 * rx) + o0;
        const Real q1 = (b1 + m1 * rx) + o1;
        const Real fl0 = std::floor(q0), fl1 = std::floor(q1);
        const Real f0 = q0 - fl0, f1 = q1 - fl1;
        const Real g0 = Real(1) - f0, g1 = Real(1) - f1;
        const T* p0 = source + std::size_t(fl0) * s0 + std::size_t(fl1);
        const T* p1 = p0 + s0;
        Real res = 0;
        res += (g0 * g1) * Real(p0[0]);
        res += (f0 * g1) * Real(p1[0]);
        res += (g0 * f1) * Real(p0[1]);
        res += (f0 * f1) * Real(p1[1]);
        if constexpr (std::is_same_v<Real, float>) {
            if (!std::isfinite(res)) [[unlikely]] {
                auto get = [&](auto at) { return double(source[at]); };
                res = Real(linear_value<2>(input, Point{double(q0), double(q1), 0.0}, Border, fill, get));
            }
        }
        dst_row[x] = static_cast<T>(res);
    }
}
template<std::size_t D, class Real, bool Border, bool Nearest, bool HasField, bool DisplacedId, class T>
inline void resample_specialized(const T* __restrict source, T* __restrict destination,
                                 const Grid& input, const Grid& output,
                                 const Parameters& p, std::size_t channels,
                                 double fill, Array& out) {
    const std::size_t nz = D == 3 ? p.shape[0] : 1;
    const std::size_t ny = p.shape[D - 2];
    const std::size_t nx = p.shape[D - 1];
    const std::size_t in_size = input.size;
    const std::size_t out_size = output.size;

    Real mat[D][D]{};
    Real off[D]{};
    std::int64_t in_n[D]{};
    std::uint64_t u_lim[D]{};
    Real in_max[D]{};
    Real in_hi[D]{};
    std::size_t in_s[D]{};
    for (std::size_t a = 0; a < D; ++a) {
        off[a] = Real(p.offset[a]);
        in_n[a] = std::int64_t(input.shape[a]);
        u_lim[a] = input.shape[a] > 1 ? std::uint64_t(input.shape[a] - 1) : 0;
        in_max[a] = Real(input.shape[a] - 1);
        in_hi[a] = Real(input.shape[a]);
        in_s[a] = input.stride[a];
        for (std::size_t b = 0; b < D; ++b) mat[a][b] = Real(p.matrix[a * D + b]);
    }
    const float* __restrict field = HasField ? p.field.data() : nullptr;
    const int nmode = p.nearest_mode;
    const bool finite_src = !Nearest ? all_finite(source, channels * in_size) : true;
    bool safe_coords = affine_coords_finite<Real>(p, D);
    if constexpr (HasField) {
        if (safe_coords) {
            safe_coords = all_finite(field, p.field.size()) &&
                          !magnitude_exceeds(field, p.field.size(), double(std::numeric_limits<Real>::max()) / 16.0);
        }
    }
    const Real rfill = Real(fill);
    bool fill_ready = false;
    T fill_val{};
    auto get_fill = [&]() -> T {
        if constexpr (std::is_floating_point_v<T>) {
            return static_cast<T>(Nearest ? fill : double(rfill));
        } else {
            if (!fill_ready) {
                fill_val = Array::checked_cast<T>(Nearest ? fill : double(rfill));
                fill_ready = true;
            }
            return fill_val;
        }
    };

    const std::size_t s0 = in_s[0];
    const std::size_t s1 = D == 3 ? in_s[1] : 1;

    for (std::size_t z = 0; z < nz; ++z) {
        const Real rz = Real(z);
        for (std::size_t y = 0; y < ny; ++y) {
            const Real ry = Real(y);
            Real base_q[D]{};
            if constexpr (!DisplacedId) {
                for (std::size_t a = 0; a < D; ++a) {
                    if constexpr (D == 3) base_q[a] = (Real(0) + mat[a][0] * rz) + mat[a][1] * ry;
                    else base_q[a] = Real(0) + mat[a][0] * ry;
                }
            }
            const std::size_t row_i = (z * ny + y) * nx;

            // Pure affine row-level OOB skip and strictly-interior interval [in_b, in_e).
            std::size_t in_b = 0, in_e = 0;
            if constexpr (!HasField && !DisplacedId) {
                if (safe_coords) {
                    if constexpr (!Border) {
                        bool all_oob = false;
                        for (std::size_t a = 0; a < D; ++a) {
                            const Real q_start = (base_q[a] + mat[a][D - 1] * Real(0)) + off[a];
                            const Real q_end = (base_q[a] + mat[a][D - 1] * Real(nx - 1)) + off[a];
                            if ((q_start < Real(-1) && q_end < Real(-1)) || (q_start > in_hi[a] && q_end > in_hi[a])) {
                                all_oob = true; break;
                            }
                        }
                        if (all_oob) {
                            const T fv = get_fill();
                            for (std::size_t c = 0; c < channels; ++c)
                                std::fill_n(destination + c * out_size + row_i, nx, fv);
                            continue;
                        }
                    }
                    double lo_x = 0.0, hi_x = double(nx) - 1.0;
                    const double eps = 1e-4;
                    bool ok = true;
                    for (std::size_t a = 0; a < D; ++a) {
                        const double b0 = double(base_q[a]) + double(off[a]);
                        const double dm = double(mat[a][D - 1]);
                        const double amin = eps;
                        const double amax = double(in_n[a] - 1) - (Nearest ? 0.5 + eps : eps);
                        if (amin > amax) { ok = false; break; }
                        if (std::abs(dm) < 1e-12) {
                            if (b0 < amin || b0 > amax) { ok = false; break; }
                        } else if (dm > 0) {
                            lo_x = std::max(lo_x, (amin - b0) / dm);
                            hi_x = std::min(hi_x, (amax - b0) / dm);
                        } else {
                            lo_x = std::max(lo_x, (amax - b0) / dm);
                            hi_x = std::min(hi_x, (amin - b0) / dm);
                        }
                    }
                    if (ok && lo_x <= hi_x) {
                        in_b = std::size_t(std::ceil(std::max(0.0, lo_x)));
                        in_e = std::min(nx, std::size_t(std::floor(std::min(double(nx - 1), hi_x))) + 1);
                        auto check_pt = [&](std::size_t xx) {
                            for (std::size_t a = 0; a < D; ++a) {
                                const Real qa = (base_q[a] + mat[a][D - 1] * Real(xx)) + off[a];
                                if (qa < Real(0) || qa >= in_max[a]) return false;
                            }
                            return true;
                        };
                        while (in_b < in_e && !check_pt(in_b)) ++in_b;
                        while (in_e > in_b && !check_pt(in_e - 1)) --in_e;
                    }
                }
            }

            auto eval_general = [&](std::size_t x) {
                const std::size_t i = row_i + x;
                std::array<Real, 3> q{};
                if constexpr (DisplacedId) {
                    if constexpr (D == 3) { q[0] = rz + off[0]; q[1] = ry + off[1]; q[2] = Real(x) + off[2]; }
                    else { q[0] = ry + off[0]; q[1] = Real(x) + off[1]; }
                } else {
                    const Real rx = Real(x);
                    for (std::size_t a = 0; a < D; ++a) q[a] = (base_q[a] + mat[a][D - 1] * rx) + off[a];
                }
                if constexpr (HasField) {
                    const float* fp = field + i * D;
                    for (std::size_t a = 0; a < D; ++a) q[a] += fp[a];
                }
                if constexpr (Nearest) {
                    bool valid = true;
                    std::size_t at = 0;
                    for (std::size_t a = 0; a < D; ++a) {
                        Real qa = q[a];
                        if (!safe_coords) [[unlikely]] require(std::isfinite(qa), "nonfinite sampling coordinate");
                        if constexpr (Border) qa = qa < Real(0) ? Real(0) : (qa > in_max[a] ? in_max[a] : qa);
                        if (qa < Real(-1) || qa > in_hi[a]) { valid = false; continue; }
                        const Real fl = std::floor(qa);
                        const auto lo = std::int64_t(fl);
                        const auto idx = nmode == 2 ? lo : lo + std::int64_t(vcr::nearest_rounds_up(qa - fl));
                        if (idx < 0 || idx >= in_n[a]) valid = false;
                        else at += std::size_t(idx) * in_s[a];
                    }
                    if (valid) {
                        for (std::size_t c = 0; c < channels; ++c) destination[c * out_size + i] = source[c * in_size + at];
                    } else {
                        const T fv = get_fill();
                        for (std::size_t c = 0; c < channels; ++c) destination[c * out_size + i] = fv;
                    }
                } else {
                    std::int64_t lo[D]; Real frac[D];
                    bool oob = false, interior = true;
                    std::size_t base = 0;
                    for (std::size_t a = 0; a < D; ++a) {
                        Real qa = q[a];
                        if (!safe_coords) [[unlikely]] require(std::isfinite(qa), "nonfinite sampling coordinate");
                        if constexpr (Border) qa = qa < Real(0) ? Real(0) : (qa > in_max[a] ? in_max[a] : qa);
                        if (qa < Real(-1) || qa > in_hi[a]) { oob = true; break; }
                        const Real fl = std::floor(qa);
                        lo[a] = std::int64_t(fl); frac[a] = qa - fl;
                        interior &= std::uint64_t(lo[a]) < u_lim[a];
                        if (lo[a] >= 0) base += std::size_t(lo[a]) * in_s[a];
                    }
                    if (oob) {
                        const T fv = get_fill();
                        for (std::size_t c = 0; c < channels; ++c) destination[c * out_size + i] = fv;
                        return;
                    }
                    if (interior && finite_src) [[likely]] {
                        if constexpr (D == 3) {
                            const Real f0 = frac[0], g0 = Real(1) - f0;
                            const Real f1 = frac[1], g1 = Real(1) - f1;
                            const Real f2 = frac[2], g2 = Real(1) - f2;
                            const Real w00 = g0 * g1, w10 = f0 * g1, w01 = g0 * f1, w11 = f0 * f1;
                            const Real w000 = w00 * g2, w100 = w10 * g2, w010 = w01 * g2, w110 = w11 * g2;
                            const Real w001 = w00 * f2, w101 = w10 * f2, w011 = w01 * f2, w111 = w11 * f2;
                            for (std::size_t c = 0; c < channels; ++c) {
                                const T* p00 = source + c * in_size + base;
                                const T* p10 = p00 + s0;
                                const T* p01 = p00 + s1;
                                const T* p11 = p10 + s1;
                                Real res = 0;
                                res += w000 * Real(p00[0]); res += w100 * Real(p10[0]);
                                res += w010 * Real(p01[0]); res += w110 * Real(p11[0]);
                                res += w001 * Real(p00[1]); res += w101 * Real(p10[1]);
                                res += w011 * Real(p01[1]); res += w111 * Real(p11[1]);
                                if constexpr (std::is_same_v<Real, float>) {
                                    if (!std::isfinite(res)) [[unlikely]] {
                                        auto get = [&](auto at) { return double(source[c * in_size + at]); };
                                        res = Real(linear_value<3>(input, Point{double(q[0]), double(q[1]), double(q[2])}, Border, fill, get));
                                    }
                                }
                                if constexpr (std::is_floating_point_v<T>) destination[c * out_size + i] = static_cast<T>(res);
                                else out.set(c * out_size + i, res);
                            }
                        } else {
                            const Real f0 = frac[0], g0 = Real(1) - f0, f1 = frac[1], g1 = Real(1) - f1;
                            const Real w00 = g0 * g1, w10 = f0 * g1, w01 = g0 * f1, w11 = f0 * f1;
                            for (std::size_t c = 0; c < channels; ++c) {
                                const T* p0 = source + c * in_size + base; const T* p1 = p0 + s0;
                                Real res = 0;
                                res += w00 * Real(p0[0]); res += w10 * Real(p1[0]);
                                res += w01 * Real(p0[1]); res += w11 * Real(p1[1]);
                                if constexpr (std::is_same_v<Real, float>) {
                                    if (!std::isfinite(res)) [[unlikely]] {
                                        auto get = [&](auto at) { return double(source[c * in_size + at]); };
                                        res = Real(linear_value<2>(input, Point{double(q[0]), double(q[1]), 0.0}, Border, fill, get));
                                    }
                                }
                                if constexpr (std::is_floating_point_v<T>) destination[c * out_size + i] = static_cast<T>(res);
                                else out.set(c * out_size + i, res);
                            }
                        }
                    } else {
                        for (std::size_t c = 0; c < channels; ++c) {
                            auto get = [&](auto at) { return Real(source[c * in_size + at]); };
                            Real res = linear_value<D>(input, q, Border, fill, get);
                            if constexpr (std::is_floating_point_v<T>) destination[c * out_size + i] = static_cast<T>(res);
                            else out.set(c * out_size + i, res);
                        }
                    }
                }
            };

            if constexpr (!HasField && !DisplacedId) {
                if (in_e > in_b && (Nearest || (finite_src && std::is_floating_point_v<T>))) {
                    for (std::size_t x = 0; x < in_b; ++x) eval_general(x);
                    if (channels == 1) {
                        if constexpr (Nearest) {
                            if constexpr (D == 3)
                                affine_3d_nearest_interior_1c(source, destination + row_i, in_b, in_e, s0, s1,
                                                              base_q[0], base_q[1], base_q[2],
                                                              mat[0][2], mat[1][2], mat[2][2],
                                                              off[0], off[1], off[2], nmode);
                            else
                                affine_2d_nearest_interior_1c(source, destination + row_i, in_b, in_e, s0,
                                                              base_q[0], base_q[1], mat[0][1], mat[1][1],
                                                              off[0], off[1], nmode);
                        } else {
                            if constexpr (D == 3)
                                affine_3d_linear_interior_1c<Real, Border>(source, destination + row_i, in_b, in_e, s0, s1,
                                                                           base_q[0], base_q[1], base_q[2],
                                                                           mat[0][2], mat[1][2], mat[2][2],
                                                                           off[0], off[1], off[2], input, fill);
                            else
                                affine_2d_linear_interior_1c<Real, Border>(source, destination + row_i, in_b, in_e, s0,
                                                                           base_q[0], base_q[1], mat[0][1], mat[1][1],
                                                                           off[0], off[1], input, fill);
                        }
                    } else if constexpr (Nearest) {
                        // Compute source address once per voxel and gather all channels.
                        for (std::size_t x = in_b; x < in_e; ++x) {
                            const Real rx = Real(x);
                            std::size_t at = 0;
                            if constexpr (D == 3) {
                                const Real q0 = (base_q[0] + mat[0][2] * rx) + off[0];
                                const Real q1 = (base_q[1] + mat[1][2] * rx) + off[1];
                                const Real q2 = (base_q[2] + mat[2][2] * rx) + off[2];
                                const Real fl0 = std::floor(q0), fl1 = std::floor(q1), fl2 = std::floor(q2);
                                const std::size_t i0 = std::size_t(fl0) + (nmode == 2 ? 0 : std::size_t(vcr::nearest_rounds_up(q0 - fl0)));
                                const std::size_t i1 = std::size_t(fl1) + (nmode == 2 ? 0 : std::size_t(vcr::nearest_rounds_up(q1 - fl1)));
                                const std::size_t i2 = std::size_t(fl2) + (nmode == 2 ? 0 : std::size_t(vcr::nearest_rounds_up(q2 - fl2)));
                                at = i0 * s0 + i1 * s1 + i2;
                            } else {
                                const Real q0 = (base_q[0] + mat[0][1] * rx) + off[0];
                                const Real q1 = (base_q[1] + mat[1][1] * rx) + off[1];
                                const Real fl0 = std::floor(q0), fl1 = std::floor(q1);
                                const std::size_t i0 = std::size_t(fl0) + (nmode == 2 ? 0 : std::size_t(vcr::nearest_rounds_up(q0 - fl0)));
                                const std::size_t i1 = std::size_t(fl1) + (nmode == 2 ? 0 : std::size_t(vcr::nearest_rounds_up(q1 - fl1)));
                                at = i0 * s0 + i1;
                            }
                            for (std::size_t c = 0; c < channels; ++c)
                                destination[c * out_size + row_i + x] = source[c * in_size + at];
                        }
                    } else {
                        // Compute trilinear/bilinear weights once per voxel across all channels.
                        for (std::size_t x = in_b; x < in_e; ++x) {
                            const Real rx = Real(x);
                            if constexpr (D == 3) {
                                const Real q0 = (base_q[0] + mat[0][2] * rx) + off[0];
                                const Real q1 = (base_q[1] + mat[1][2] * rx) + off[1];
                                const Real q2 = (base_q[2] + mat[2][2] * rx) + off[2];
                                const Real fl0 = std::floor(q0), fl1 = std::floor(q1), fl2 = std::floor(q2);
                                const Real f0 = q0 - fl0, f1 = q1 - fl1, f2 = q2 - fl2;
                                const Real g0 = Real(1) - f0, g1 = Real(1) - f1, g2 = Real(1) - f2;
                                const Real w00 = g0 * g1, w10 = f0 * g1, w01 = g0 * f1, w11 = f0 * f1;
                                const Real w000 = w00 * g2, w100 = w10 * g2, w010 = w01 * g2, w110 = w11 * g2;
                                const Real w001 = w00 * f2, w101 = w10 * f2, w011 = w01 * f2, w111 = w11 * f2;
                                const std::size_t base = std::size_t(fl0) * s0 + std::size_t(fl1) * s1 + std::size_t(fl2);
                                for (std::size_t c = 0; c < channels; ++c) {
                                    const T* p00 = source + c * in_size + base;
                                    const T* p10 = p00 + s0; const T* p01 = p00 + s1; const T* p11 = p10 + s1;
                                    Real res = 0;
                                    res += w000 * Real(p00[0]); res += w100 * Real(p10[0]);
                                    res += w010 * Real(p01[0]); res += w110 * Real(p11[0]);
                                    res += w001 * Real(p00[1]); res += w101 * Real(p10[1]);
                                    res += w011 * Real(p01[1]); res += w111 * Real(p11[1]);
                                    if constexpr (std::is_same_v<Real, float>) {
                                        if (!std::isfinite(res)) [[unlikely]] {
                                            auto get = [&](auto at) { return double(source[c * in_size + at]); };
                                            res = Real(linear_value<3>(input, Point{double(q0), double(q1), double(q2)}, Border, fill, get));
                                        }
                                    }
                                    destination[c * out_size + row_i + x] = static_cast<T>(res);
                                }
                            } else {
                                const Real q0 = (base_q[0] + mat[0][1] * rx) + off[0];
                                const Real q1 = (base_q[1] + mat[1][1] * rx) + off[1];
                                const Real fl0 = std::floor(q0), fl1 = std::floor(q1);
                                const Real f0 = q0 - fl0, f1 = q1 - fl1;
                                const Real g0 = Real(1) - f0, g1 = Real(1) - f1;
                                const Real w00 = g0 * g1, w10 = f0 * g1, w01 = g0 * f1, w11 = f0 * f1;
                                const std::size_t base = std::size_t(fl0) * s0 + std::size_t(fl1);
                                for (std::size_t c = 0; c < channels; ++c) {
                                    const T* p0 = source + c * in_size + base; const T* p1 = p0 + s0;
                                    Real res = 0;
                                    res += w00 * Real(p0[0]); res += w10 * Real(p1[0]);
                                    res += w01 * Real(p0[1]); res += w11 * Real(p1[1]);
                                    if constexpr (std::is_same_v<Real, float>) {
                                        if (!std::isfinite(res)) [[unlikely]] {
                                            auto get = [&](auto at) { return double(source[c * in_size + at]); };
                                            res = Real(linear_value<2>(input, Point{double(q0), double(q1), 0.0}, Border, fill, get));
                                        }
                                    }
                                    destination[c * out_size + row_i + x] = static_cast<T>(res);
                                }
                            }
                        }
                    }
                    for (std::size_t x = in_e; x < nx; ++x) eval_general(x);
                    continue;
                }
            }
            if constexpr (DisplacedId && HasField && D == 2) {
                if (safe_coords && (Nearest || (finite_src && std::is_floating_point_v<T>))) {
                    const Real yb = ry + off[0], o1 = off[1];
                    const float* __restrict frow = field + row_i * 2;
                    const std::uint64_t u0 = u_lim[0], u1 = u_lim[1];
                    const std::uint64_t un0 = std::uint64_t(in_n[0]), un1 = std::uint64_t(in_n[1]);
                    for (std::size_t x = 0; x < nx; ++x) {
                        Real q0 = yb + frow[x * 2];
                        Real q1 = (Real(x) + o1) + frow[x * 2 + 1];
                        if constexpr (Border) {
                            q0 = q0 < Real(0) ? Real(0) : (q0 > in_max[0] ? in_max[0] : q0);
                            q1 = q1 < Real(0) ? Real(0) : (q1 > in_max[1] ? in_max[1] : q1);
                        } else if (q0 < Real(-1) || q0 > in_hi[0] || q1 < Real(-1) || q1 > in_hi[1]) {
                            const T fv = get_fill();
                            for (std::size_t c = 0; c < channels; ++c) destination[c * out_size + row_i + x] = fv;
                            continue;
                        }
                        const Real fl0 = std::floor(q0), fl1 = std::floor(q1);
                        const std::int64_t l0 = std::int64_t(fl0), l1 = std::int64_t(fl1);
                        if constexpr (Nearest) {
                            const std::int64_t i0 = nmode == 2 ? l0 : l0 + std::int64_t(vcr::nearest_rounds_up(q0 - fl0));
                            const std::int64_t i1 = nmode == 2 ? l1 : l1 + std::int64_t(vcr::nearest_rounds_up(q1 - fl1));
                            if (std::uint64_t(i0) < un0 && std::uint64_t(i1) < un1) [[likely]] {
                                const std::size_t at = std::size_t(i0) * s0 + std::size_t(i1);
                                for (std::size_t c = 0; c < channels; ++c) destination[c * out_size + row_i + x] = source[c * in_size + at];
                            } else {
                                const T fv = get_fill();
                                for (std::size_t c = 0; c < channels; ++c) destination[c * out_size + row_i + x] = fv;
                            }
                        } else {
                            if (std::uint64_t(l0) < u0 && std::uint64_t(l1) < u1) [[likely]] {
                                const Real f0 = q0 - fl0, f1 = q1 - fl1;
                                const Real g0 = Real(1) - f0, g1 = Real(1) - f1;
                                const Real w00 = g0 * g1, w10 = f0 * g1, w01 = g0 * f1, w11 = f0 * f1;
                                const std::size_t base = std::size_t(l0) * s0 + std::size_t(l1);
                                for (std::size_t c = 0; c < channels; ++c) {
                                    const T* p0 = source + c * in_size + base; const T* p1 = p0 + s0;
                                    Real res = 0;
                                    res += w00 * Real(p0[0]); res += w10 * Real(p1[0]);
                                    res += w01 * Real(p0[1]); res += w11 * Real(p1[1]);
                                    if constexpr (std::is_same_v<Real, float>) {
                                        if (!std::isfinite(res)) [[unlikely]] {
                                            auto get = [&](auto at) { return double(source[c * in_size + at]); };
                                            res = Real(linear_value<2>(input, Point{double(q0), double(q1), 0.0}, Border, fill, get));
                                        }
                                    }
                                    destination[c * out_size + row_i + x] = static_cast<T>(res);
                                }
                            } else {
                                const std::array<Real, 3> q{q0, q1, Real(0)};
                                for (std::size_t c = 0; c < channels; ++c) {
                                    auto get = [&](auto at) { return Real(source[c * in_size + at]); };
                                    destination[c * out_size + row_i + x] = static_cast<T>(linear_value<2>(input, q, Border, fill, get));
                                }
                            }
                        }
                    }
                    continue;
                }
            }
            if constexpr (DisplacedId && HasField && D == 3) {
                if (safe_coords && (Nearest || (finite_src && std::is_floating_point_v<T>))) {
                    const Real zb = rz + off[0], yb = ry + off[1], o2 = off[2];
                    const float* __restrict frow = field + row_i * 3;
                    const std::uint64_t u0 = u_lim[0], u1 = u_lim[1], u2 = u_lim[2];
                    const std::uint64_t un0 = std::uint64_t(in_n[0]), un1 = std::uint64_t(in_n[1]), un2 = std::uint64_t(in_n[2]);
                    for (std::size_t x = 0; x < nx; ++x) {
                        Real q0 = zb + frow[x * 3];
                        Real q1 = yb + frow[x * 3 + 1];
                        Real q2 = (Real(x) + o2) + frow[x * 3 + 2];
                        if constexpr (Border) {
                            q0 = q0 < Real(0) ? Real(0) : (q0 > in_max[0] ? in_max[0] : q0);
                            q1 = q1 < Real(0) ? Real(0) : (q1 > in_max[1] ? in_max[1] : q1);
                            q2 = q2 < Real(0) ? Real(0) : (q2 > in_max[2] ? in_max[2] : q2);
                        } else if (q0 < Real(-1) || q0 > in_hi[0] || q1 < Real(-1) || q1 > in_hi[1] || q2 < Real(-1) || q2 > in_hi[2]) {
                            const T fv = get_fill();
                            for (std::size_t c = 0; c < channels; ++c) destination[c * out_size + row_i + x] = fv;
                            continue;
                        }
                        const Real fl0 = std::floor(q0), fl1 = std::floor(q1), fl2 = std::floor(q2);
                        const std::int64_t l0 = std::int64_t(fl0), l1 = std::int64_t(fl1), l2 = std::int64_t(fl2);
                        if constexpr (Nearest) {
                            const std::int64_t i0 = nmode == 2 ? l0 : l0 + std::int64_t(vcr::nearest_rounds_up(q0 - fl0));
                            const std::int64_t i1 = nmode == 2 ? l1 : l1 + std::int64_t(vcr::nearest_rounds_up(q1 - fl1));
                            const std::int64_t i2 = nmode == 2 ? l2 : l2 + std::int64_t(vcr::nearest_rounds_up(q2 - fl2));
                            if (std::uint64_t(i0) < un0 && std::uint64_t(i1) < un1 && std::uint64_t(i2) < un2) [[likely]] {
                                const std::size_t at = std::size_t(i0) * s0 + std::size_t(i1) * s1 + std::size_t(i2);
                                for (std::size_t c = 0; c < channels; ++c) destination[c * out_size + row_i + x] = source[c * in_size + at];
                            } else {
                                const T fv = get_fill();
                                for (std::size_t c = 0; c < channels; ++c) destination[c * out_size + row_i + x] = fv;
                            }
                        } else {
                            if (std::uint64_t(l0) < u0 && std::uint64_t(l1) < u1 && std::uint64_t(l2) < u2) [[likely]] {
                                const Real f0 = q0 - fl0, f1 = q1 - fl1, f2 = q2 - fl2;
                                const Real g0 = Real(1) - f0, g1 = Real(1) - f1, g2 = Real(1) - f2;
                                const Real w00 = g0 * g1, w10 = f0 * g1, w01 = g0 * f1, w11 = f0 * f1;
                                const Real w000 = w00 * g2, w100 = w10 * g2, w010 = w01 * g2, w110 = w11 * g2;
                                const Real w001 = w00 * f2, w101 = w10 * f2, w011 = w01 * f2, w111 = w11 * f2;
                                const std::size_t base = std::size_t(l0) * s0 + std::size_t(l1) * s1 + std::size_t(l2);
                                for (std::size_t c = 0; c < channels; ++c) {
                                    const T* p00 = source + c * in_size + base;
                                    const T* p10 = p00 + s0;
                                    const T* p01 = p00 + s1;
                                    const T* p11 = p10 + s1;
                                    Real res = 0;
                                    res += w000 * Real(p00[0]); res += w100 * Real(p10[0]);
                                    res += w010 * Real(p01[0]); res += w110 * Real(p11[0]);
                                    res += w001 * Real(p00[1]); res += w101 * Real(p10[1]);
                                    res += w011 * Real(p01[1]); res += w111 * Real(p11[1]);
                                    if constexpr (std::is_same_v<Real, float>) {
                                        if (!std::isfinite(res)) [[unlikely]] {
                                            auto get = [&](auto at) { return double(source[c * in_size + at]); };
                                            res = Real(linear_value<3>(input, Point{double(q0), double(q1), double(q2)}, Border, fill, get));
                                        }
                                    }
                                    destination[c * out_size + row_i + x] = static_cast<T>(res);
                                }
                            } else {
                                const std::array<Real, 3> q{q0, q1, q2};
                                for (std::size_t c = 0; c < channels; ++c) {
                                    auto get = [&](auto at) { return Real(source[c * in_size + at]); };
                                    destination[c * out_size + row_i + x] = static_cast<T>(linear_value<3>(input, q, Border, fill, get));
                                }
                            }
                        }
                    }
                    continue;
                }
            }
            for (std::size_t x = 0; x < nx; ++x) eval_general(x);
        }
    }
}
} // namespace spatial_detail
template<std::size_t D, class Real> Array resample_impl(const Array& src, const Parameters& p, bool nearest, double fill, bool validity = false, std::size_t field_axis = D) {
    Grid input(src.spatial()), output(p.shape); constexpr auto d = D;
    Shape shape{src.shape[0]}; shape.insert(shape.end(), p.shape.begin(), p.shape.end()); auto out = Array::uninitialized(shape, src.kind, src.bytes);
    if (resample_exact(src, out, p, fill, validity)) return out;
    if (field_axis < d && !validity && input.shape == p.shape) {
        resample_axis_displacement<Real>(src, out, p, field_axis, nearest, fill);
        return out;
    }
    const bool has_field = !p.field.empty();
    const bool displaced_identity = has_field && p.matrix == identity(d);
    if (!validity) {
        src.typed([&](const auto* source) {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(source)>>;
            auto* destination = static_cast<T*>(out.data());
            auto dispatch = [&]<bool B, bool N, bool F, bool DI>() {
                spatial_detail::resample_specialized<D, Real, B, N, F, DI>(
                    source, destination, input, output, p, src.shape[0], fill, out);
            };
            if (p.border) {
                if (nearest) {
                    if (displaced_identity) dispatch.template operator()<true, true, true, true>();
                    else if (has_field) dispatch.template operator()<true, true, true, false>();
                    else dispatch.template operator()<true, true, false, false>();
                } else {
                    if (displaced_identity) dispatch.template operator()<true, false, true, true>();
                    else if (has_field) dispatch.template operator()<true, false, true, false>();
                    else dispatch.template operator()<true, false, false, false>();
                }
            } else {
                if (nearest) {
                    if (displaced_identity) dispatch.template operator()<false, true, true, true>();
                    else if (has_field) dispatch.template operator()<false, true, true, false>();
                    else dispatch.template operator()<false, true, false, false>();
                } else {
                    if (displaced_identity) dispatch.template operator()<false, false, true, true>();
                    else if (has_field) dispatch.template operator()<false, false, true, false>();
                    else dispatch.template operator()<false, false, false, false>();
                }
            }
        });
        return out;
    }
    src.typed([&](const auto* source) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(source)>>;
        auto* destination = static_cast<T*>(out.data());
        const auto nz = d == 3 ? p.shape[0] : 1, ny = p.shape[d - 2], nx = p.shape.back();
        Real mat[D][D]{}, off[D]{};
        for (std::size_t a = 0; a < d; ++a) {
            off[a] = Real(p.offset[a]);
            for (std::size_t b = 0; b < d; ++b) mat[a][b] = Real(p.matrix[a * d + b]);
        }
        for (std::size_t z = 0; z < nz; ++z) for (std::size_t y = 0; y < ny; ++y) {
            Real base_q[D]{};
            if (!displaced_identity) {
                for (std::size_t a = 0; a < d; ++a) {
                    if constexpr (d == 3) base_q[a] = (Real(0) + mat[a][0] * Real(z)) + mat[a][1] * Real(y);
                    else base_q[a] = Real(0) + mat[a][0] * Real(y);
                }
            }
            for (std::size_t x = 0; x < nx; ++x) {
                const auto i = (z * ny + y) * nx + x;
                std::array<Real, 3> q{};
                if (displaced_identity) {
                    if constexpr (d == 3) { q[0] = Real(z) + off[0]; q[1] = Real(y) + off[1]; q[2] = Real(x) + off[2]; }
                    else { q[0] = Real(y) + off[0]; q[1] = Real(x) + off[1]; }
                } else {
                    const Real rx = Real(x);
                    for (std::size_t a = 0; a < d; ++a) q[a] = (base_q[a] + mat[a][d - 1] * rx) + off[a];
                }
                if (has_field) for (std::size_t a = 0; a < d; ++a) q[a] += p.field[i * d + a];
                for (std::size_t c = 0; c < src.shape[0]; ++c) {
                    auto get = [&](auto at) { return Real(source[c * input.size + at]); };
                    Real value = linear_value<D, true>(input, q, false, fill, get);
                    if constexpr (std::is_floating_point_v<T>) destination[c * output.size + i] = static_cast<T>(value);
                    else out.set(c * output.size + i, value);
                }
            }
        }
    });
    return out;
}
inline Array resample(const Array& src, const Parameters& p, bool nearest, double fill, bool validity = false, std::size_t field_axis = 3) {
    if (!(src.kind == 'f' && src.bytes == 8) && geometry_float32(p, src.spatial()))
        return p.shape.size() == 2 ? resample_impl<2,float>(src, p, nearest, fill, validity, field_axis)
                                   : resample_impl<3,float>(src, p, nearest, fill, validity, field_axis);
    return p.shape.size() == 2 ? resample_impl<2,double>(src, p, nearest, fill, validity, field_axis)
                               : resample_impl<3,double>(src, p, nearest, fill, validity, field_axis);
}
template<class Resample>
inline void apply_geometry_with(Sample& sample, const Parameters& p, Resample&& resample) {
    auto d = p.shape.size(); auto canonical = axes(d); Grid output(p.shape);
    const auto field_axis = displacement_axis(p);
    for (auto& [name, f] : sample) {
        auto& a = f.array; const auto& t = f.target; auto role = t.role;
        if (sparse(role)) {
            require(role != Role::Vectors || p.field.empty(), "nonlinear transforms of sparse vectors require locations; use a vector field");
            auto out = a; std::size_t kept = 0;
            for (std::size_t i = 0; i < a.shape[0]; ++i) {
                Point point{}; for (std::size_t j = 0; j < d; ++j) point[axis(t.components[j], d)] = a.get(i * d + j);
                point = role == Role::Points ? forward(p, point) : matvec(inverse(p.matrix, d), point, d);
                bool inside = true; for (std::size_t j = 0; j < d; ++j) inside &= point[j] >= 0 && point[j] <= double(p.shape[j] - 1);
                if (role == Role::Points && !inside) { require(t.outside != "error", name + ": point outside output"); if (t.outside == "drop") continue; }
                if (role == Role::Vectors && t.normalize) { vcr::direction::unit(point.data(), int(d)); }
                for (std::size_t j = 0; j < d; ++j) out.set(kept * d + j, point[axis(t.components[j], d)]);
                ++kept;
            }
            out.shape[0] = kept; a = std::move(out); continue;
        }
        auto out = resample(a, p, role == Role::Label || (p.exact && role != Role::Valid), t.fill, role == Role::Valid, field_axis);
        if (directional(role) || (role == Role::CoordinateField && !t.external)) {
            for (std::size_t i = 0; i < output.size; ++i) {
                Point v{}, pos{}; for (std::size_t j = 0; j < d; ++j) { v[axis(t.components[j], d)] = out.get(j * output.size + i); pos[j] = double(output.coord(i, j)); }
                if (role == Role::CoordinateField) v = forward(p, v);
                else {
                    auto j = jacobian(p, pos);
                    if (role == Role::NormalField) { Matrix transpose(d * d); for (std::size_t x = 0; x < d; ++x) for (std::size_t y = 0; y < d; ++y) transpose[x * d + y] = j[y * d + x]; v = matvec(transpose, v, d); }
                    else v = matvec(inverse(j, d), v, d);
                    if (role == Role::NormalField || t.normalize) { vcr::direction::unit(v.data(), int(d)); }
                }
                for (std::size_t j = 0; j < d; ++j) out.set(j * output.size + i, v[axis(t.components[j], d)]);
            }
        }
        a = std::move(out);
    }
    restore_valid(sample);
}
inline void apply_geometry(Sample& sample, const Parameters& p) { apply_geometry_with(sample, p, resample); }
inline Parameters geometry(Shape shape) { Parameters p; p.matrix = identity(shape.size()); p.offset.assign(shape.size(), 0); p.shape = std::move(shape); return p; }

inline Parameters sample(const Flip& t, const Sample& s, Random& r) {
    auto p = geometry(sample_shape(s)); auto d = p.shape.size();
    for (char c : t.axes.empty() ? axes(d) : t.axes) { auto a = std::size_t(axis(c, d)); if (r.chance(t.p_axis)) { p.matrix[a * d + a] *= -1; p.offset[a] = double(p.shape[a] - 1) - p.offset[a]; } }
    p.exact = true; return p;
}
inline Parameters sample(const Rotate90& t, const Sample& s, Random& r) {
    auto shape = sample_shape(s); auto d = shape.size(); auto names = axes(d); auto planes = t.planes;
    if (planes.empty()) for (std::size_t a = 0; a < d; ++a) for (std::size_t b = a + 1; b < d; ++b)
        if (t.resize || shape[a] == shape[b]) planes.push_back(std::string{names[a], names[b]});
    if (planes.empty()) return geometry(shape);
    auto plane = planes[r.index(planes.size())]; require(plane.size() == 2 && plane[0] != plane[1], "rotation plane needs two distinct axes");
    auto a = std::size_t(axis(plane[0], d)), b = std::size_t(axis(plane[1], d));
    auto turns = draw(Scalar(t.turns), r); require(std::floor(turns) == turns && std::abs(turns) < 100000, "turns must be integers");
    int k = (int(turns) % 4 + 4) % 4; require(t.resize || k % 2 == 0 || shape[a] == shape[b], "90 degree rotation would change shape; use resize=True");
    Matrix forward_m = identity(d); Point translation{};
    for (int n = 0; n < k; ++n) {
        Matrix rotation = identity(d); rotation[a * d + a] = rotation[b * d + b] = 0; rotation[a * d + b] = -1; rotation[b * d + a] = 1;
        translation = matvec(rotation, translation, d); translation[a] += double(shape[b] - 1);
        forward_m = multiply(rotation, forward_m, d); std::swap(shape[a], shape[b]);
    }
    auto p = geometry(shape); p.matrix = inverse(forward_m, d); auto offset = matvec(p.matrix, translation, d);
    for (std::size_t a = 0; a < d; ++a) p.offset[a] = -offset[a]; p.exact = true; return p;
}
inline Parameters sample(const Transpose& t, const Sample& s, Random& r) {
    auto shape = sample_shape(s); auto d = shape.size(); auto order = t.order;
    if (order.empty()) {
        order = axes(d);
        std::map<std::size_t, std::vector<std::size_t>> groups;
        for (std::size_t i = 0; i < d; ++i) groups[shape[i]].push_back(i);
        for (const auto& [size, group] : groups) for (std::size_t i = group.size(); i > 1; --i) std::swap(order[group[i - 1]], order[group[r.index(i)]]);
    }
    auto sorted = order; std::sort(sorted.begin(), sorted.end()); auto expected = axes(d); std::sort(expected.begin(), expected.end()); require(sorted == expected, "transpose order must be a permutation of spatial axes");
    auto p = geometry(shape); p.matrix.assign(d * d, 0);
    for (std::size_t a = 0; a < d; ++a) { auto b = std::size_t(axis(order[a], d)); p.matrix[b * d + a] = 1; p.shape[a] = shape[b]; }
    p.exact = true; return p;
}
inline Parameters sample(const CropPad& t, const Sample& s, Random& r) {
    auto input = sample_shape(s); require(t.shape.size() == input.size() && product(t.shape), "invalid crop shape"); auto p = geometry(t.shape);
    for (std::size_t a = 0; a < input.size(); ++a) {
        auto delta = std::int64_t(input[a]) - std::int64_t(t.shape[a]);
        p.offset[a] = t.random && delta > 0 ? double(r.index(std::size_t(delta + 1))) : std::floor(double(delta) / 2);
    }
    p.exact = true; return p;
}
inline Parameters sample(const Affine& t, const Sample& s, Random& r) {
    auto input = sample_shape(s); auto d = input.size(); auto p = geometry(t.shape.empty() ? input : t.shape);
    require(p.shape.size() == d && product(p.shape), "invalid affine output shape");
    require(t.scale_factors.empty() || t.scale_factors.size() == d, "scale_factors must match spatial dimensions");
    Matrix forward_m = identity(d); double shared_scale = draw(t.scale, r);
    for (std::size_t a = 0; a < d; ++a) { double scale = t.shared_scale ? shared_scale : draw(t.scale, r); require(scale > 0, "scale must be positive"); forward_m[a * d + a] = scale * (t.scale_factors.empty() ? 1. : t.scale_factors[a]); }
    for (char c : t.rotation_axes) {
        if (d == 2 && c != 'z') continue;
        auto fixed = d == 3 ? axis(c, d) : -1; std::vector<std::size_t> plane;
        for (std::size_t a = 0; a < d; ++a) if (int(a) != fixed) plane.push_back(a);
        auto a = plane[0], b = plane[1]; double angle = draw(t.degrees, r) * 0.017453292519943295;
        auto rot = identity(d); rot[a * d + a] = rot[b * d + b] = std::cos(angle); rot[a * d + b] = -std::sin(angle); rot[b * d + a] = std::sin(angle);
        forward_m = multiply(rot, forward_m, d);
    }
    auto shear = identity(d); for (std::size_t a = 0; a < d; ++a) for (std::size_t b = a + 1; b < d; ++b) shear[a * d + b] = draw(t.shear, r);
    forward_m = multiply(shear, forward_m, d); p.matrix = inverse(forward_m, d);
    Point center{}; for (std::size_t a = 0; a < d; ++a) center[a] = double(p.shape[a] - 1) / 2 + draw(t.translate, r);
    center = matvec(p.matrix, center, d);
    for (std::size_t a = 0; a < d; ++a) p.offset[a] = double(input[a] - 1) / 2 - center[a];
    p.border = t.border; return p;
}
inline std::array<double,2> elastic_settings(const Elastic& t, Random& r) {
    const double sigma=draw(t.sigma,r), magnitude=draw(t.magnitude,r);
    require(sigma>=0 && sigma<=std::numeric_limits<double>::max()/2,"elastic sigma must be nonnegative and finite");
    require(magnitude>=0,"elastic magnitude must be nonnegative");
    return {sigma,magnitude};
}
inline Parameters sample(const Elastic& t, const Sample& s, Random& r) {
    auto p = geometry(sample_shape(s));
    const auto [sigma,magnitude] = elastic_settings(t,r);
    // Historical argument names retained: sigma is half the knot spacing;
    // magnitude is now RMS vector displacement, limited to prevent folds.
    if (magnitude==0) { p.exact=true; p.border=t.border; return p; }
    p.field=elastic_detail::bspline_field(p.shape,std::max(1.,2*sigma),r);
    elastic_detail::normalize(p.field,p.shape,magnitude,.8);
    p.border = t.border; return p;
}
struct SheetSettings { Parameters parameters; std::size_t chosen; double strength,sigma,smooth; };
inline SheetSettings sheet_parameters(const SheetCompression& t, const Sample& s, Random& r) {
    auto p = geometry(sample_shape(s)); Grid g(p.shape); auto d = p.shape.size();
    require(s.count(t.image) && s.at(t.image).target.role == Role::Image, "sheet compression needs its reference image");
    auto allowed = t.axes.empty() ? axes(d) : t.axes;
    auto chosen = std::size_t(axis(allowed[r.index(allowed.size())], d));
    double strength = draw(t.strength, r), sigma = draw(t.intensity_sigma, r), smooth = draw(t.smoothing, r);
    require(strength >= 0 && strength < 1, "compression strength must be in [0, 1)");
    return {std::move(p),chosen,strength,sigma,smooth};
}
inline Parameters sample(const SheetCompression& t, const Sample& s, Random& r) {
    auto [p,chosen,strength,sigma,smooth]=sheet_parameters(t,s,r); Grid g(p.shape); const auto d=p.shape.size();
    const auto& image = s.at(t.image).array;
    const auto build = [&]<class Value>() {
    auto values = image.channel<Value>(0); if (sigma > .5) gaussian_blur(values, g, std::vector<double>(d, sigma), 6, Boundary::Mirror, true);
    auto [lo, hi] = std::minmax_element(values.begin(), values.end()); double low = *lo, span = *hi - low;
    if (span <= 1e-8) return;
    const auto step = g.stride[chosen], extent = g.shape[chosen];
    for (std::size_t block = 0; block < g.size; block += extent * step)
        for (std::size_t x = 0; x < extent; ++x)
            for (std::size_t j = 0; j < step; ++j) {
                const auto i = block + x * step + j;
                double norm = (values[i] - low) / span;
                values[i] = (t.threshold >= 0 ? double(norm < t.threshold) : 1 - norm) * strength;
                if (x) values[i] += values[i - step];
            }
    if (smooth > .5) { std::vector<double> sigmas(d, smooth); sigmas[chosen] = 0; gaussian_blur(values, g, sigmas, 6, Boundary::Mirror, true); }
    p.field = std::vector<float>(g.size * d);
    for (std::size_t i = 0; i < g.size; ++i) p.field[i * d + chosen] = values[i];
    };
    if (image.bytes==4) build.template operator()<float>(); else build.template operator()<double>();
    return p;
}
template<class T> concept Geometric = std::is_same_v<T, Flip> || std::is_same_v<T, Rotate90> || std::is_same_v<T, Transpose> || std::is_same_v<T, CropPad> || std::is_same_v<T, Affine> || std::is_same_v<T, Elastic> || std::is_same_v<T, SheetCompression>;
template<Geometric T> void apply(const T&, Sample& s, const Parameters& p) { apply_geometry(s, p); }

template<std::size_t D,class Real> Array resize_array_impl(const Array& a, const Shape& shape, bool nearest, bool legacy_nearest, const Shape* reduced = nullptr) {
    Grid input(a.spatial()), output(shape);
    Shape out_shape{a.shape[0]}; out_shape.insert(out_shape.end(), shape.begin(), shape.end());
    auto out = Array::uninitialized(out_shape, a.kind, a.bytes);
    using Axis = ResizePosition<Real>;
    std::array<std::vector<Axis>, D> positions;
    for (std::size_t axis = 0; axis < D; ++axis)
        positions[axis] = resize_positions<Real>(input.shape[axis],shape[axis],input.stride[axis],
                                                nearest,legacy_nearest,reduced ? (*reduced)[axis] : 0);
    a.typed([&](const auto* src) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(src)>>;
        auto* dst = static_cast<T*>(out.data());
        const auto nz = D == 3 ? shape[0] : 1, ny = shape[D - 2], nx = shape.back();
        for (std::size_t c = 0; c < a.shape[0]; ++c)
            for (std::size_t z = 0; z < nz; ++z) for (std::size_t y = 0; y < ny; ++y)
                for (std::size_t x = 0; x < nx; ++x) {
                    std::array<Axis, D> q;
                    if constexpr (D == 3) q[0] = positions[0][z];
                    q[D - 2] = positions[D - 2][y]; q[D - 1] = positions[D - 1][x];
                    auto i = c * output.size + (z * ny + y) * nx + x;
                    if (nearest) {
                        std::size_t at = c * input.size;
                        for (const auto& axis : q) at += axis.lo;
                        dst[i] = src[at];
                    } else {
                        const Real value=resize_value<D>(src+c*input.size,q.data());
                        if constexpr (std::is_floating_point_v<T>) dst[i] = static_cast<T>(value);
                        else out.set(i, value);
                    }
                }
    });
    return out;
}
inline Array resize_array(const Array& a, const Shape& shape, bool nearest, bool legacy_nearest = false, const Shape* reduced = nullptr) {
    if (a.kind != 'f' || a.bytes == 4)
        return shape.size() == 2 ? resize_array_impl<2,float>(a, shape, nearest, legacy_nearest, reduced)
                                 : resize_array_impl<3,float>(a, shape, nearest, legacy_nearest, reduced);
    return shape.size() == 2 ? resize_array_impl<2,double>(a, shape, nearest, legacy_nearest, reduced)
                             : resize_array_impl<3,double>(a, shape, nearest, legacy_nearest, reduced);
}
inline Parameters sample(const LowResolution& t, const Sample& s, Random& r) {
    return sample_channels(s, t.options, r, [&](const Array& a, Random& rng) {
        ChannelPlan p; auto d = a.shape.size() - 1; auto names = axes(d); double shared = draw(t.scale, rng);
        for (std::size_t j = 0; j < d; ++j) {
            double scale = t.shared_axes ? shared : draw(t.scale, rng); require(scale > 0 && scale <= 1, "resolution scale must be in (0, 1]");
            p.values.push_back(t.axes.find(names[j]) == std::string::npos ? 1 : scale);
        }
        return p;
    });
}
inline void apply(const LowResolution&, Sample& s, const Parameters& p) {
    for (const auto& c : p.channels) {
        auto& a = s.at(c.key).array; Shape shape = a.spatial(); auto n = product(shape); Shape one_shape{1}; one_shape.insert(one_shape.end(), shape.begin(), shape.end());
        Array one(one_shape, a.kind, a.bytes, static_cast<const char*>(std::as_const(a).data()) + c.channel * n * a.bytes);
        for (std::size_t j = 0; j < shape.size(); ++j) shape[j] = std::max<std::size_t>(1, std::size_t(round_half_even(shape[j] * c.values[j])));
        if (shape == a.spatial()) continue;
        auto restored = resize_array(one, a.spatial(), false, false, &shape);
        if (a.shape[0]==1) a=std::move(restored);
        else std::memcpy(static_cast<char*>(a.data()) + c.channel * n * a.bytes, restored.data(), n * a.bytes);
    }
    restore_valid(s);
}
inline Parameters sample(const ThickSlice& t, const Sample& s, Random& r) {
    auto shape = sample_shape(s); auto allowed = t.axes.empty() ? axes(shape.size()) : t.axes;
    auto a = std::size_t(axis(allowed[r.index(allowed.size())], shape.size()));
    double scale = draw(t.scale, r); require(scale > 0 && scale <= 1, "thick-slice scale must be in (0, 1]");
    shape[a] = std::max<std::size_t>(1, std::size_t(round_half_even(shape[a] * scale))); Parameters p; p.shape = shape; return p;
}
template<class Resize>
inline void apply_resolution(const ThickSlice& t, Sample& s, const Parameters& p, Resize&& resize) {
    for (auto& [name, f] : s) if (f.target.role == Role::Image || (t.labels && (f.target.role == Role::Label || f.target.role == Role::Scalar))) {
        auto shape = f.array.spatial(); f.array = resize(resize(f.array, p.shape, true, true), shape, true, true);
    }
    restore_valid(s);
}
inline void apply(const ThickSlice& t, Sample& s, const Parameters& p) { apply_resolution(t, s, p, [](const Array& a, const Shape& shape, bool nearest, bool aligned) { return resize_array(a,shape,nearest,aligned); }); }
} // namespace vcr::transforms
