#pragma once
#include "../ops/defocus.hpp"
#include "../shared/voxel_transform.hpp"
namespace vcr::transforms {
inline ChannelPlan channel_parameters(const Defocus& t,const Array& a,Random& r) {
    volume_detail::require_image(a);ChannelPlan p;
    double radius=draw(t.radius,r);require(radius>=0 && radius<=32,"defocus radius must be [0,32]");p.values={radius};
    p.seed=r.next();return p;
}
struct DefocusKernel {
    double radius;
    template<class T,int D> VCR_HD T operator()(const T* v,std::size_t i,const volume_detail::ChannelContextT<T,D>& c) const {
        using namespace volume_detail;
        if(radius==0)return v[i];int r=int(ceil(radius));T sum=0;int count=0;for(int z=D==3?-r:0;z<=(D==3?r:0);++z)for(int y=-r;y<=r;++y)for(int x=-r;x<=r;++x)if(double(z*z+y*y+x*x)<=radius*radius){std::size_t index=0;const int offset[3]{z,y,x};for(int a=0;a<D;++a){auto q=(long long)c.grid.coord(i,a)+offset[a+3-D];q=q<0?0:q>=(long long)c.grid.n[a]?(long long)c.grid.n[a]-1:q;index+=std::size_t(q)*c.grid.stride[a];}sum+=v[index];++count;}return sum/count;
    }
};
inline DefocusKernel make_kernel(const Defocus& t,const ChannelPlan& p) { return {p.values[0]}; }

namespace defocus_detail {
inline std::size_t clamp_index(long long x,std::size_t n) {
    return std::size_t(std::clamp(x,0LL,(long long)n-1));
}
inline int max_chord_rx(double r2,int dz,int dy) {
    const double rem=r2-double(dz*dz+dy*dy);
    if(rem<0.0) return -1;
    int rx=int(std::floor(std::sqrt(rem)));
    while(rx>0 && double(dz*dz+dy*dy+rx*rx)>r2) --rx;
    while(double(dz*dz+dy*dy+(rx+1)*(rx+1))<=r2) ++rx;
    return rx;
}
template<int D,class T> inline void defocus_small_radius(std::vector<T>& v,const Grid& g,double radius,int r) {
    const double r2=radius*radius;
    std::vector<std::array<int,3>> taps;
    for(int z=D==3?-r:0; z<=(D==3?r:0); ++z)
        for(int y=-r; y<=r; ++y)
            for(int x=-r; x<=r; ++x)
                if(double(z*z+y*y+x*x)<=r2) taps.push_back({z,y,x});
    if(taps.size()<=1) return;
    std::vector<T> output(v.size());
    std::vector<std::size_t> rows(taps.size());
    const std::size_t nz=(D==3?g.shape[0]:1), ny=g.shape[D-2], nx=g.shape[D-1];
    const int ntaps=int(taps.size());
    for(std::size_t z=0; z<nz; ++z) for(std::size_t y=0; y<ny; ++y) {
        const std::size_t base=(z*ny+y)*nx;
        for(std::size_t k=0; k<taps.size(); ++k)
            rows[k]=(clamp_index((long long)z+taps[k][0],nz)*ny+clamp_index((long long)y+taps[k][1],ny))*nx;
        std::size_t x=0;
        while(x<nx) {
            constexpr std::size_t lanes=16;
            if(x>=std::size_t(r) && x+lanes+std::size_t(r)<=nx) {
                std::array<T,lanes> sums{};
                for(std::size_t k=0; k<taps.size(); ++k) {
                    const auto* source=v.data()+rows[k]+std::size_t((long long)x+taps[k][2]);
                    for(std::size_t lane=0; lane<lanes; ++lane) sums[lane]+=source[lane];
                }
                for(std::size_t lane=0; lane<lanes; ++lane) output[base+x+lane]=sums[lane]/ntaps;
                x+=lanes;
            } else {
                T sum=0;
                for(std::size_t k=0; k<taps.size(); ++k) sum+=v[rows[k]+clamp_index((long long)x+taps[k][2],nx)];
                output[base+x++]=sum/ntaps;
            }
        }
    }
    v.swap(output);
}
} // namespace defocus_detail

template<int D,class T> inline void defocus_channel(std::vector<T>& v,const Grid& g,const ChannelPlan& p) {
    const double radius=p.values[0];
    if(radius==0.0 || v.empty()) return;
    // Maximum integer coordinate with dz^2 + dy^2 + dx^2 <= radius^2 is floor(radius).
    const int r=int(std::floor(radius));
    if(r<=0) return;
    // Small disks/spheres (<=19 taps in 3D, <=29 taps in 2D) stay on the contiguous
    // 16-lane kernel to avoid prefix-sum memory bandwidth overhead.
    if(r<(D==3?2:4)) {
        defocus_detail::defocus_small_radius<D>(v,g,radius,r);
        return;
    }

    const double r2=radius*radius;
    const std::size_t nz=(D==3?g.shape[0]:1), ny=g.shape[D-2], nx=g.shape[D-1];
    using defocus_detail::clamp_index;
    using defocus_detail::max_chord_rx;

    // Precompute Z-symmetric (ad = |dz| in [0..r]) and Y-symmetric (dy >= 0) chord/band geometry.
    // Folding +/-dz cuts 3D work in half; pairing +/-dy and collapsing height>=3 constant-rx bands
    // via a per-slice L2-resident Y-prefix table (for float) reduces 3D complexity to O(R^1.5)
    // and 2D complexity to O(R) while keeping exact float64 chord precision.
    struct SymBand { int dy_lo, dy_hi, rx; };
    struct SlicePlan {
        int ad;
        int rx0; // chord half-width at dy == 0 (-1 if none)
        bool needs_sat;
        std::vector<SymBand> direct_bands; // dy_lo >= 1, height 1 or 2 (or double)
        std::vector<SymBand> sat_bands;    // dy_lo >= 1, height >= 3 (float only)
    };
    const int max_ad=(D==3?r:0);
    std::vector<SlicePlan> plans;
    plans.reserve(std::size_t(max_ad)+1);
    int total_taps=0;
    for(int ad=0; ad<=max_ad; ++ad) {
        const int rx0=max_chord_rx(r2,ad,0);
        if(rx0<0) continue;
        const int z_mult=(ad==0?1:2);
        total_taps+=z_mult*(2*rx0+1);
        SlicePlan sp{ad,rx0,false,{},{}};
        int prev_rx=-1, band_lo=1;
        for(int dy=1; dy<=r+1; ++dy) {
            const int rx=(dy<=r)?max_chord_rx(r2,ad,dy):-1;
            if(rx>=0) total_taps+=z_mult*2*(2*rx+1);
            if(rx!=prev_rx) {
                if(prev_rx>=0) {
                    const int band_hi=dy-1;
                    const int h=band_hi-band_lo+1;
                    if constexpr(std::is_same_v<T,float>) {
                        if(h>=3) {
                            sp.sat_bands.push_back({band_lo,band_hi,prev_rx});
                            sp.needs_sat=true;
                        } else {
                            sp.direct_bands.push_back({band_lo,band_hi,prev_rx});
                        }
                    } else {
                        sp.direct_bands.push_back({band_lo,band_hi,prev_rx});
                    }
                }
                prev_rx=rx;
                band_lo=dy;
            }
        }
        plans.push_back(std::move(sp));
    }
    if(total_taps<=1) return;

    const std::size_t p_stride=nx+2*std::size_t(r)+1;
    const std::size_t slab_z=std::min<std::size_t>(nz,std::size_t(2*r+1));
    std::vector<double> slab_p(slab_z*ny*p_stride);
    std::vector<std::uint8_t> slab_slice_safe(slab_z,0);
    std::vector<std::uint8_t> slab_row_safe(slab_z*ny,0);
    std::vector<long long> slot_z(slab_z,-1);

    auto ensure_slice=[&](std::size_t zs) {
        const std::size_t slot=zs%slab_z;
        if(slot_z[slot]==(long long)zs) return;
        slot_z[slot]=(long long)zs;
        bool slice_ok=true;
        for(std::size_t y=0; y<ny; ++y) {
            const T* __restrict src=v.data()+(zs*ny+y)*nx;
            double* __restrict dst=slab_p.data()+(slot*ny+y)*p_stride;
            double acc=0.0;
            const double first=double(src[0]), last=double(src[nx-1]);
            bool ok=std::isfinite(first) && std::isfinite(last);
            dst[0]=0.0;
            for(int i=0; i<r; ++i) { acc+=first; dst[std::size_t(i)+1]=acc; }
            double max_abs=std::max(std::fabs(first),std::fabs(last));
            for(std::size_t x=0; x<nx; ++x) {
                const double val=double(src[x]);
                ok&=std::isfinite(val);
                const double av=std::fabs(val);
                if(av>max_abs) max_abs=av;
                acc+=val;
                dst[std::size_t(r)+1+x]=acc;
            }
            for(int i=0; i<r; ++i) { acc+=last; dst[std::size_t(r)+1+nx+std::size_t(i)]=acc; }
            ok&=std::isfinite(acc);
            if constexpr(!std::is_same_v<T,float>) {
                if(max_abs>0.0 && !(std::fabs(acc)<=max_abs*double(nx+2*std::size_t(r)))) ok=false;
            }
            slab_row_safe[slot*ny+y]=ok?1:0;
            slice_ok&=ok;
        }
        slab_slice_safe[slot]=slice_ok?1:0;
    };

    // Lazy fallback for non-finite / extreme-cancellation rows (preserves exact spatial isolation).
    std::vector<std::array<int,3>> fallback_taps;
    auto run_fallback_row=[&](std::size_t z,std::size_t y,T* out_row) {
        if(fallback_taps.empty()) {
            fallback_taps.reserve(std::size_t(total_taps));
            for(int dz=(D==3?-r:0); dz<=(D==3?r:0); ++dz)
                for(int dy=-r; dy<=r; ++dy)
                    for(int dx=-r; dx<=r; ++dx)
                        if(double(dz*dz+dy*dy+dx*dx)<=r2) fallback_taps.push_back({dz,dy,dx});
        }
        std::vector<std::size_t> rows(fallback_taps.size());
        for(std::size_t k=0; k<fallback_taps.size(); ++k)
            rows[k]=(clamp_index((long long)z+fallback_taps[k][0],nz)*ny+clamp_index((long long)y+fallback_taps[k][1],ny))*nx;
        for(std::size_t x=0; x<nx; ++x) {
            T sum=0;
            for(std::size_t k=0; k<fallback_taps.size(); ++k)
                sum+=v[rows[k]+clamp_index((long long)x+fallback_taps[k][2],nx)];
            out_row[x]=sum/total_taps;
        }
    };

    // Reusable L2-hot per-Z buffers:
    //   sym_buf: ny * p_stride (folded P[z-ad] + P[z+ad])
    //   sat_buf: (ny + 2*r + 1) * p_stride (padded vertical prefix of sym_buf, built only when needed)
    //   z_acc:   ny * nx (output slice accumulator)
    const bool any_needs_sat=std::any_of(plans.begin(),plans.end(),[](const SlicePlan& s){return s.needs_sat;});
    std::vector<double> sym_buf(D==3 ? ny*p_stride : 0);
    std::vector<double> sat_buf(any_needs_sat ? (ny+2*std::size_t(r)+1)*p_stride : 0);
    std::vector<double> z_acc(ny*nx);
    std::vector<T> output(v.size());
    const double inv_taps=1.0/double(total_taps);

    for(std::size_t z=0; z<nz; ++z) {
        const std::size_t z_lo=clamp_index((long long)z-(D==3?r:0),nz);
        const std::size_t z_hi=clamp_index((long long)z+(D==3?r:0),nz);
        bool all_slices_safe=true;
        for(std::size_t zs=z_lo; zs<=z_hi; ++zs) {
            ensure_slice(zs);
            all_slices_safe&=(slab_slice_safe[zs%slab_z]!=0);
        }

        if(!all_slices_safe) {
            // Rare non-finite slice: preserve exact per-row NaN/Inf spatial isolation.
            std::vector<double> acc_row(nx);
            for(std::size_t y=0; y<ny; ++y) {
                T* __restrict out_row=output.data()+(z*ny+y)*nx;
                bool row_ok=true;
                for(const auto& sp : plans) {
                    const std::size_t zm=clamp_index((long long)z-sp.ad,nz)%slab_z;
                    const std::size_t zp=clamp_index((long long)z+sp.ad,nz)%slab_z;
                    if(!slab_row_safe[zm*ny+y] || !slab_row_safe[zp*ny+y]) { row_ok=false; break; }
                    auto check_bands=[&](const std::vector<SymBand>& bs) {
                        for(const auto& b : bs) {
                            for(int dy=b.dy_lo; dy<=b.dy_hi; ++dy) {
                                const std::size_t ym=clamp_index((long long)y-dy,ny);
                                const std::size_t yp=clamp_index((long long)y+dy,ny);
                                if(!slab_row_safe[zm*ny+ym] || !slab_row_safe[zm*ny+yp] ||
                                   !slab_row_safe[zp*ny+ym] || !slab_row_safe[zp*ny+yp]) return false;
                            }
                        }
                        return true;
                    };
                    if(!check_bands(sp.direct_bands) || !check_bands(sp.sat_bands)) { row_ok=false; break; }
                }
                if(!row_ok) {
                    run_fallback_row(z,y,out_row);
                    continue;
                }
                std::fill(acc_row.begin(),acc_row.end(),0.0);
                for(const auto& sp : plans) {
                    const std::size_t zm=clamp_index((long long)z-sp.ad,nz)%slab_z;
                    const std::size_t zp=clamp_index((long long)z+sp.ad,nz)%slab_z;
                    const int n_z=(sp.ad==0?1:2);
                    const std::size_t z_slots[2]={zm,zp};
                    for(int zi=0; zi<n_z; ++zi) {
                        const double* __restrict sb=slab_p.data()+z_slots[zi]*ny*p_stride;
                        const std::size_t hi0=std::size_t(r+sp.rx0+1), lo0=std::size_t(r-sp.rx0);
                        const double* __restrict r0=sb+y*p_stride;
                        for(std::size_t x=0; x<nx; ++x) acc_row[x]+=r0[x+hi0]-r0[x+lo0];
                        auto add_bands=[&](const std::vector<SymBand>& bs) {
                            for(const auto& b : bs) {
                                const std::size_t hi=std::size_t(r+b.rx+1), lo=std::size_t(r-b.rx);
                                for(int dy=b.dy_lo; dy<=b.dy_hi; ++dy) {
                                    const double* __restrict rm=sb+clamp_index((long long)y-dy,ny)*p_stride;
                                    const double* __restrict rp=sb+clamp_index((long long)y+dy,ny)*p_stride;
                                    for(std::size_t x=0; x<nx; ++x)
                                        acc_row[x]+=(rm[x+hi]+rp[x+hi])-(rm[x+lo]+rp[x+lo]);
                                }
                            }
                        };
                        add_bands(sp.direct_bands);
                        add_bands(sp.sat_bands);
                    }
                }
                for(std::size_t x=0; x<nx; ++x) out_row[x]=T(acc_row[x]*inv_taps);
            }
            continue;
        }

        // Fast path: all slices in [z-r, z+r] are finite.
        std::fill(z_acc.begin(),z_acc.end(),0.0);
        for(const auto& sp : plans) {
            const double* __restrict sym=nullptr;
            if(sp.ad==0) {
                sym=slab_p.data()+(z%slab_z)*ny*p_stride;
            } else {
                const double* __restrict pm=slab_p.data()+(clamp_index((long long)z-sp.ad,nz)%slab_z)*ny*p_stride;
                const double* __restrict pp=slab_p.data()+(clamp_index((long long)z+sp.ad,nz)%slab_z)*ny*p_stride;
                double* __restrict dst=sym_buf.data();
                const std::size_t n_elems=ny*p_stride;
                for(std::size_t i=0; i<n_elems; ++i) dst[i]=pm[i]+pp[i];
                sym=dst;
            }

            if(sp.needs_sat) {
                // Build padded Y-prefix of sym (stays L2-hot for this slice).
                double* __restrict sat=sat_buf.data();
                std::fill(sat,sat+p_stride,0.0);
                for(std::size_t yp=0; yp<ny+2*std::size_t(r); ++yp) {
                    const std::size_t ys=(yp<std::size_t(r)) ? 0 : (yp>=std::size_t(r)+ny ? ny-1 : yp-std::size_t(r));
                    const double* __restrict srow=sym+ys*p_stride;
                    const double* __restrict prev=sat+yp*p_stride;
                    double* __restrict cur=sat+(yp+1)*p_stride;
                    for(std::size_t k=0; k<p_stride; ++k) cur[k]=prev[k]+srow[k];
                }
            }

            const std::size_t hi0=std::size_t(r+sp.rx0+1), lo0=std::size_t(r-sp.rx0);
            const double* __restrict sat=sat_buf.data();
            for(std::size_t y=0; y<ny; ++y) {
                double* __restrict acc=z_acc.data()+y*nx;
                // dy == 0 chord
                {
                    const double* __restrict row0=sym+y*p_stride;
                    for(std::size_t x=0; x<nx; ++x) acc[x]+=row0[x+hi0]-row0[x+lo0];
                }
                // Direct small bands (h == 1 or h == 2; avoids SAT overhead)
                for(const auto& b : sp.direct_bands) {
                    const std::size_t hi=std::size_t(r+b.rx+1), lo=std::size_t(r-b.rx);
                    if(b.dy_lo==b.dy_hi) {
                        const double* __restrict rm=sym+clamp_index((long long)y-b.dy_lo,ny)*p_stride;
                        const double* __restrict rp=sym+clamp_index((long long)y+b.dy_lo,ny)*p_stride;
                        for(std::size_t x=0; x<nx; ++x)
                            acc[x]+=(rm[x+hi]+rp[x+hi])-(rm[x+lo]+rp[x+lo]);
                    } else if(b.dy_hi==b.dy_lo+1) {
                        const double* __restrict rm0=sym+clamp_index((long long)y-b.dy_lo,ny)*p_stride;
                        const double* __restrict rm1=sym+clamp_index((long long)y-b.dy_hi,ny)*p_stride;
                        const double* __restrict rp0=sym+clamp_index((long long)y+b.dy_lo,ny)*p_stride;
                        const double* __restrict rp1=sym+clamp_index((long long)y+b.dy_hi,ny)*p_stride;
                        for(std::size_t x=0; x<nx; ++x)
                            acc[x]+=((rm0[x+hi]+rm1[x+hi])+(rp0[x+hi]+rp1[x+hi]))-
                                    ((rm0[x+lo]+rm1[x+lo])+(rp0[x+lo]+rp1[x+lo]));
                    } else {
                        for(int dy=b.dy_lo; dy<=b.dy_hi; ++dy) {
                            const double* __restrict rm=sym+clamp_index((long long)y-dy,ny)*p_stride;
                            const double* __restrict rp=sym+clamp_index((long long)y+dy,ny)*p_stride;
                            for(std::size_t x=0; x<nx; ++x)
                                acc[x]+=(rm[x+hi]+rp[x+hi])-(rm[x+lo]+rp[x+lo]);
                        }
                    }
                }
                // SAT collapsed bands (h >= 3): 4 row reads regardless of band height!
                for(const auto& b : sp.sat_bands) {
                    const std::size_t hi=std::size_t(r+b.rx+1), lo=std::size_t(r-b.rx);
                    const double* __restrict tn=sat+std::size_t((long long)y+r-b.dy_hi)*p_stride;
                    const double* __restrict bn=sat+std::size_t((long long)y+r-b.dy_lo+1)*p_stride;
                    const double* __restrict tp=sat+std::size_t((long long)y+r+b.dy_lo)*p_stride;
                    const double* __restrict bp=sat+std::size_t((long long)y+r+b.dy_hi+1)*p_stride;
                    for(std::size_t x=0; x<nx; ++x)
                        acc[x]+=((bn[x+hi]-tn[x+hi])+(bp[x+hi]-tp[x+hi]))-
                                ((bn[x+lo]-tn[x+lo])+(bp[x+lo]-tp[x+lo]));
                }
            }
        }

        T* __restrict out_slice=output.data()+z*ny*nx;
        const std::size_t n_px=ny*nx;
        for(std::size_t i=0; i<n_px; ++i) out_slice[i]=T(z_acc[i]*inv_taps);
    }
    v.swap(output);
}
template<class T> inline void channel_apply(const Defocus&,std::vector<T>& v,const Grid& g,const ChannelPlan& p) {
    if(g.shape.size()==3) defocus_channel<3>(v,g,p); else defocus_channel<2>(v,g,p);
}
inline void apply(const Defocus& t,Sample& s,const Parameters& p) { volume_detail::apply_checked_channels(t,s,p); }
} // namespace vcr::transforms
