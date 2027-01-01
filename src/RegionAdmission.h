#pragma once
#include "RegionTiming.h"
#include <cstddef>

namespace ct::c3::automatic {
// Thread-local, bounded by the caller. A root describes only a possible
// prefix. Never use its feedback to reuse an output, graph, or raw binding.
struct RootCost {
    static constexpr unsigned probePeriod=64;
    static constexpr unsigned bypassPeriod=128;
    static constexpr unsigned missLimit=4;
    RegionTiming::Window ratios;
    std::size_t visits=0,bypasses=0;
    // A pending compilation cannot speed up another capture yet. Probe
    // sparsely, with an expiry even when this prefix changes consumers.
    unsigned retry=0;
    void waiting(){retry=7;}
    void ready(){retry=0;}
    unsigned misses=0;
    bool bypass=false;
    enum class Route { Capture, Probe, Eager };
    Route next() {
        ++visits;
        if(retry && !bypass) {
            --retry;
            ++bypasses;
            return Route::Eager;
        }
        if(bypass) {
            if(visits%bypassPeriod==0)return Route::Probe;
            ++bypasses;
            return Route::Eager;
        }
        // Avoid a timer at every operation during a long async compile.
        const bool learning=ratios.count<RegionTiming::samples;
        return ((learning && (visits<=16 || visits%4==0)) || visits%probePeriod==0)
               ?Route::Probe:Route::Capture;
    }
    void unpaired() {
        // A single op was materialized before a region could form, or the
        // compiled form failed its safety check. Do not invent a timing.
        if(misses<missLimit && ++misses==missLimit) {
            bypass=true;
            ratios={};
        }
    }
    void observe(double eagerNs,double regionNs) {
        if(!(eagerNs>0 && regionNs>0))return;
        misses=0;
        ratios.push(regionNs/eagerNs);
        if(ratios.count<RegionTiming::samples)return;
        // Compare complete marginal costs. Async compilation delay includes
        // application idle time and is already sunk once a kernel is bound.
        const double ratio=ratios.median();
        if(!bypass && ratio>1.12)bypass=true;
        else if(bypass && ratio<0.88)bypass=false;
    }
};

// A static work floor for dense FP32 CPU inference only. An expensive
// contraction producing few elements is not necessarily small.
inline bool belowCaptureFloor(std::size_t elements,std::size_t contraction=1) {
    constexpr std::size_t outputBytes=8*1024, multiplyAdds=16*1024;
    return elements && elements<=outputBytes/sizeof(float) && contraction<=multiplyAdds/elements;
}
}
