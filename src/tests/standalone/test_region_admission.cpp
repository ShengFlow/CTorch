#include "../../RegionAdmission.h"
#include <cstdio>
#include <stdexcept>
using namespace ct::c3::automatic;
static void check(bool b){if(!b)throw std::runtime_error("region admission regression");}
int main(){
    using R=RootCost::Route;
    RootCost c;
    check(c.next()==R::Probe);
    c.waiting();
    for(int i=0;i<7;++i)check(c.next()==R::Eager);
    check(c.next()==R::Probe);
    c.waiting();c.ready();check(c.next()!=R::Eager);
    c.observe(0,100);check(!c.ratios.count);
    for(int i=0;i<7;++i)c.observe(100,175);
    check(!c.bypass);
    c.observe(100,1);
    check(c.bypass);
    unsigned probes=0;
    for(unsigned i=0;i<RootCost::bypassPeriod;++i)probes+=c.next()==R::Probe;
    check(probes==1);
    for(int i=0;i<8;++i)c.observe(100,94);
    check(c.bypass);
    for(int i=0;i<8;++i)c.observe(100,68);
    check(!c.bypass);
    for(int i=0;i<8;++i)c.observe(100,106);
    check(!c.bypass);
    for(unsigned i=1;i<RootCost::missLimit;++i)c.unpaired();
    check(!c.bypass);
    c.unpaired();check(c.bypass && !c.ratios.count);
    for(int i=0;i<8;++i)c.observe(100,60);
    check(!c.bypass);
    check(belowCaptureFloor(512,8) && !belowCaptureFloor(512,4096));
    check(!belowCaptureFloor(0) && !belowCaptureFloor(~std::size_t{}));
    std::puts("PASS cold probes, retry expiry, hysteresis, replay feedback, recovery");
}
