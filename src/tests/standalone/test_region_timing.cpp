#include "../../RegionTiming.h"
#include <cstdio>
#include <stdexcept>
static void require(bool ok){if(!ok)throw std::runtime_error("region selection");}
int main() {
    ct::c3::automatic::RegionTiming t;
    for(unsigned i=0;i<16;++i) {
        require(t.measure(i));
        require(t.runEager(i)==(i%2==0));
        t.observe(i%2,i%2?(i==3?12583.:1125.):2625.);
        if(i<15)require(t.learning());
    }
    require(!t.learning()&&!t.runEager(17));
    require(t.measure(64)&&t.runEager(64));
    require(t.measure(128)&&!t.runEager(128));
    require(!t.measure(129));
    auto switchTo=[&](double compiled){
        for(int i=0;i<8;++i){t.observe(false,100.);t.observe(true,compiled);}
    };
    switchTo(190.);
    require(t.runEager(130));
    switchTo(99.);
    require(t.runEager(131));
    switchTo(60.);
    require(!t.runEager(132));
    t={};
    require(t.learning());
    std::puts("PASS region timing, cold outlier, alternating probes, hysteresis and recovery");
}
