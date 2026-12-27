#pragma once
#include "../ops/fourier_domain_adaptation.hpp"
#include "../shared/reference_target.hpp"
#include "../shared/fourier.hpp"
namespace vcr::transforms {
inline ChannelPlan channel_parameters(const FDA& t,const Array& a,Random& r) {
    volume_detail::require_image(a);double blend=draw(t.blend,r),fraction=draw(t.fraction,r);probability(blend);probability(fraction);
    require(!t.reference_key.empty() || (t.reference.shape.size()==a.shape.size() && Shape(t.reference.shape.begin()+1,t.reference.shape.end())==a.spatial()),"FDA reference must match spatial shape");ChannelPlan p;p.values={blend,fraction};return p;
}
template<class T> VCR_HD inline volume_detail::ComplexT<T> adapt_amplitude(volume_detail::ComplexT<T> input,volume_detail::ComplexT<T> reference,T blend) {
    using namespace volume_detail;T amplitude=hypot(input.re,input.im),target=hypot(reference.re,reference.im);
    auto unit=amplitude?input.scale(T(1)/amplitude):ComplexT<T>{1,0};return unit.scale((T(1)-blend)*amplitude+blend*target);
}
template<class T> inline void channel_apply(const FDA& t,std::vector<T>& v,const Grid& grid,const ChannelPlan& p){
    using namespace volume_detail;if(p.values[0]==0)return;
    with_grid(grid.shape,[&](const auto& g){
        auto ref=reference_channel<T>(t.reference,p.channel);
        constexpr int D = int(sizeof(g.n) / sizeof(g.n[0]));
        if constexpr (D == 2 || D == 3) {
            const T blend = T(p.values[0]);
            const double fraction = p.values[1];
            const std::size_t nx = g.n[D - 1], ny = g.n[D - 2];
            fft_cpu_detail::StockhamPlan<T> px(nx, false), py(ny, false), ipx(nx, true), ipy(ny, true);
            std::unique_ptr<fft_cpu_detail::StockhamPlan<T>> pz, ipz;
            std::vector<std::size_t> ky = fft_cpu_detail::kept_freq_indices(ny, fraction), kz;
            if constexpr (D == 3) {
                pz = std::make_unique<fft_cpu_detail::StockhamPlan<T>>(g.n[0], false);
                ipz = std::make_unique<fft_cpu_detail::StockhamPlan<T>>(g.n[0], true);
                kz = fft_cpu_detail::kept_freq_indices(g.n[0], fraction);
            }
            auto src_box = fft_cpu_detail::rfft_low_box<T, D>(v.data(), g, fraction, px, py, pz.get(), ky, kz);
            auto ref_box = fft_cpu_detail::rfft_low_box<T, D>(ref.data(), g, fraction, px, py, pz.get(), ky, kz);
            if (fraction >= 1.0) {
                for (std::size_t i = 0; i < src_box.size(); ++i)
                    src_box[i] = adapt_amplitude(src_box[i], ref_box[i], blend);
                fft_cpu_detail::irfft_low_box<T, D, false>(src_box, v.data(), g, fraction, ipx, ipy, ipz.get(), ky, kz);
            } else {
                for (std::size_t i = 0; i < src_box.size(); ++i) {
                    const auto adapted = adapt_amplitude(src_box[i], ref_box[i], blend);
                    src_box[i] = {adapted.re - src_box[i].re, adapted.im - src_box[i].im};
                }
                fft_cpu_detail::irfft_low_box<T, D, true>(src_box, v.data(), g, fraction, ipx, ipy, ipz.get(), ky, kz);
            }
        } else {
            std::vector<ComplexT<T>> source(g.size),reference(g.size);
            for(std::size_t i=0;i<g.size;++i){source[i].re=v[i];reference[i].re=ref[i];}fft_volume(source,g,false);fft_volume(reference,g,false);
            for(std::size_t i=0;i<g.size;++i)if(low_frequency(g,i,p.values[1]))source[i]=adapt_amplitude(source[i],reference[i],T(p.values[0]));
            fft_volume(source,g,true);for(std::size_t i=0;i<g.size;++i)v[i]=source[i].re;
        }
    });
}
inline Parameters sample(const FDA& t,const Sample& s,Random& r) {
    auto p=sample_channels(s,t.options,r,[&](const Array& a,Random& rng){return channel_parameters(t,a,rng);});
    if(!t.reference_key.empty())volume_detail::reference_target(t.reference_key,s,p);
    return p;
}
inline void apply(const FDA& t,Sample& s,const Parameters& p) { volume_detail::apply_reference_channels(t,s,p); }
} // namespace vcr::transforms
