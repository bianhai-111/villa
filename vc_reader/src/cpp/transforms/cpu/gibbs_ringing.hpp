#pragma once
#include "../ops/gibbs_ringing.hpp"
#include "../shared/voxel_transform.hpp"
#include "../shared/fourier.hpp"
namespace vcr::transforms {
inline ChannelPlan channel_parameters(const GibbsRinging& t,const Array& a,Random& r){
    volume_detail::require_image(a);double cutoff=draw(t.cutoff,r);require(cutoff>0 && cutoff<=1,"cutoff must be (0,1]");ChannelPlan p;p.values={cutoff};return p;
}
template<class T> inline void channel_apply(const GibbsRinging&,std::vector<T>& v,const Grid& grid,const ChannelPlan& p){
    using namespace volume_detail;if(p.values[0]==1)return;
    with_grid(grid.shape,[&](const auto& g){
        constexpr int D = int(sizeof(g.n) / sizeof(g.n[0]));
        if constexpr (D == 2 || D == 3) {
            const double cutoff = p.values[0];
            const std::size_t nx = g.n[D - 1], ny = g.n[D - 2];
            fft_cpu_detail::StockhamPlan<T> px(nx, false), py(ny, false), ipx(nx, true), ipy(ny, true);
            std::unique_ptr<fft_cpu_detail::StockhamPlan<T>> pz, ipz;
            std::vector<std::size_t> ky = fft_cpu_detail::kept_freq_indices(ny, cutoff), kz;
            if constexpr (D == 3) {
                pz = std::make_unique<fft_cpu_detail::StockhamPlan<T>>(g.n[0], false);
                ipz = std::make_unique<fft_cpu_detail::StockhamPlan<T>>(g.n[0], true);
                kz = fft_cpu_detail::kept_freq_indices(g.n[0], cutoff);
            }
            auto box = fft_cpu_detail::rfft_low_box<T, D>(v.data(), g, cutoff, px, py, pz.get(), ky, kz);
            fft_cpu_detail::irfft_low_box<T, D, false>(box, v.data(), g, cutoff, ipx, ipy, ipz.get(), ky, kz);
        } else {
            std::vector<ComplexT<T>> spectrum(g.size);
            for(std::size_t i=0;i<g.size;++i)spectrum[i].re=v[i];fft_volume(spectrum,g,false);
            for(std::size_t i=0;i<g.size;++i)if(!low_frequency(g,i,p.values[0]))spectrum[i]={};
            fft_volume(spectrum,g,true);for(std::size_t i=0;i<g.size;++i)v[i]=spectrum[i].re;
        }
    });
}
inline void apply(const GibbsRinging& t,Sample& s,const Parameters& p) { volume_detail::apply_checked_channels(t,s,p); }
} // namespace vcr::transforms
