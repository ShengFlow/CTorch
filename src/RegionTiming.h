#pragma once
#include <algorithm>
#include <array>
namespace ct::c3::automatic {
// Thread-local state per structural signature. Both alternatives have
// already paid capture costs. Do not charge cold binding to steady dispatch.
struct RegionTiming {
    static constexpr unsigned samples=8;
    struct Window {
        std::array<double,samples> ns{};
        unsigned count=0,next=0;
        void push(double time) {
            ns[next]=time;
            next=(next+1)%samples;
            if(count<samples)++count;
        }
        double median() const {
            auto sorted=ns;
            std::sort(sorted.begin(),sorted.end());
            return .5*(sorted[samples/2-1]+sorted[samples/2]);
        }
    } eager,compiled;
    bool preferEager=false;
    bool learning() const {return eager.count<samples || compiled.count<samples;}
    bool measure(unsigned hits) const {return learning() || hits%64u==0;}
    bool runEager(unsigned hits) const {
        if(learning())return eager.count<=compiled.count;
        if(hits%64u==0)return ((hits/64u)&1u)!=0;
        return preferEager;
    }
    void observe(bool jit,double ns) {
        (jit?compiled:eager).push(ns);
        if(learning())return;
        const double e=eager.median(),c=compiled.median();
        if(c*1.15<e)preferEager=false;
        else if(e*1.15<c)preferEager=true;
    }
};
}
