// Included once in Tensor.cpp. No operator-number or Tensor/Storage layout changes.
#if defined(CT_ENABLE_MLIR) && !defined(CT_DISABLE_C3)
#include "C3/PGOManager.h"
#include <atomic>
#include <array>
#include <bit>
#include <chrono>
#include <string_view>
#include <unordered_map>
namespace ct::c3::automatic {
using Shape = std::vector<size_t>;
static const bool trace = std::getenv("C3_REGION_LOG") != nullptr;
static const bool captureOnly = std::getenv("C3_CAPTURE_ONLY") != nullptr;
static const bool pgo = std::getenv("C3_REGION_PGO") != nullptr;
struct Scope {
    bool old = g_in_recomputation;
    Scope(){g_in_recomputation=true;}
    ~Scope(){g_in_recomputation=old;}
};
struct Step {
    op kind;
    Shape out;
};
// A bounded, thread-local, value-only entry key. It contains no tensor pointers.
struct RootKey {
    std::array<size_t, 8> words{};
    bool operator==(const RootKey&) const = default;
};
struct RootHash {
    size_t operator()(const RootKey& key) const noexcept {
        size_t h=1469598103934665603ull;
        for(auto word:key.words) h=(h^word)*1099511628211ull;
        return h;
    }
};
struct RootCost {
    size_t visits=0, samples=0, bypasses=0;
    double eager_ns=0, region_ns=0, compile_ns=0;
    bool bypass=false;
};
static constexpr size_t kRootProbePeriod=64;
static constexpr size_t kBypassProbePeriod=512;
static thread_local std::unordered_map<RootKey,RootCost,RootHash> root_costs;
thread_local size_t preCaptureBypassCount=0;
static thread_local size_t preCaptureEligibleCount=0, preCaptureChainBypassCount=0;
struct PreCaptureReport {
    ~PreCaptureReport() {
        std::fprintf(stderr,"PRECAPTURE_STAT eligible=%zu entry_bypass=%zu chain_bypass=%zu\n",
                     preCaptureEligibleCount,preCaptureBypassCount,preCaptureChainBypassCount);
    }
};
static bool preCaptureReportEnabled() {
    static const bool on=std::getenv("C3_PRECAPTURE_REPORT")!=nullptr;
    return on;
}
// Hints hold value IDs only. They are consumed once and never own data.
struct BypassHint { size_t tensor_id=0; unsigned remaining=0; };
static thread_local std::array<BypassHint,64> bypass_hints{};
static thread_local size_t next_hint=0;
static void addBypassHint(const Tensor& output,unsigned remaining) {
    if(remaining) { bypass_hints[next_hint]={output.id(),remaining}; next_hint=(next_hint+1)%bypass_hints.size(); }
}
static unsigned consumeBypassHint(const Tensor& input) {
    for(auto& hint:bypass_hints)if(hint.remaining && hint.tensor_id==input.id()) {
        auto remaining=hint.remaining;hint.remaining=0;return remaining;
    }
    return 0;
}
static bool preCaptureEnabled() {
    static const bool enabled=[] { const char* p=std::getenv("C3_PRECAPTURE"); const char* policy=std::getenv("C3_AUTO_POLICY"); return p && *p=='1' && (!policy || std::string_view(policy)=="auto"); }();
    return enabled && !captureOnly && !pgo;
}
static RootKey rootKey(op kind,const Tensor& a,const Tensor& b) {
    RootKey key;size_t i=0;key.words[i++]=size_t(kind);
    key.words[i++]=a.shape().size();for(auto n:a.shape())key.words[i++]=n;
    key.words[i++]=b.shape().size();for(auto n:b.shape())key.words[i++]=n;
    return key;
}
struct Plan {
    std::vector<Step> ops;
    std::vector<std::shared_ptr<const Tensor>> inputs;
    RootKey root{};
    bool cost_sample=false;
    double capture_ns=0;
    Tensor eager() const {
        Scope scope;
        Tensor x=inputs.front()->shallow();
        size_t i=1;
        for(auto& s:ops) {
            switch(s.kind) {
            case op::MatMul:x=x.matmul(*inputs[i++]);break;
            case op::Mul:x=x*(*inputs[i++]);break;
            case op::Add:x=x+(*inputs[i++]);break;
            case op::ReLU:x=x.relu();break;
            case op::Tanh:x=x.tanh();break;
            case op::Sum:x=x.sum(1,true);break;
            default:throw std::logic_error("unsupported region");
            }
        }
        return x;
    }
    Graph graph() const {
        Graph g;
        std::vector<size_t> ids;
        for(auto& input:inputs) ids.push_back(g.addInput(TensorDesc::fromShape(input->shape())));
        size_t x=ids.front(),i=1;
        auto a=TensorDesc::fromShape(inputs.front()->shape());
        for(auto& s:ops) {
            auto out=TensorDesc::fromShape(s.out);
            if(s.kind==op::Tanh) x=g.addNode(TanhNode{a},{x},out);
            else if(s.kind==op::Sum) x=g.addNode(SumReduceNode{a,1,true},{x},out);
            else if(s.kind==op::ReLU) x=g.addNode(ReLUNode{a},{x},out);
            else {
                auto b=TensorDesc::fromShape(inputs.at(i)->shape());
                auto y=ids.at(i++);
                if(s.kind==op::MatMul)x=g.addNode(MatMulNode{a,b},{x,y},out);
                else if(s.kind==op::Add)x=g.addNode(AddNode{a,b},{x,y},out);
                else x=g.addNode(MulNode{a,b},{x,y},out);
            }
            a=out;
        }
        g.markOutput(x);
        return g;
    }
    Tensor run() const;
};
struct Slot {
    unsigned hits=0;
    CompileFuture pending;
    std::weak_ptr<CompiledKernel> installed;
    bool checked=false, rejected=false;
    std::chrono::steady_clock::time_point compile_started{};
    double compile_ns=0;
    double eager_ns=0, compiled_ns=0;
    unsigned eager_samples=0, compiled_samples=0;
    bool prefer_eager=false;
    void record(bool compiled, double ns) {
        auto& mean=compiled?compiled_ns:eager_ns;
        auto& count=compiled?compiled_samples:eager_samples;
        mean = count ? (mean*0.875 + ns*0.125) : ns;
        if(count<8) ++count;
        if(eager_samples>=8 && compiled_samples>=8) {
            if(prefer_eager && compiled_ns*1.15 < eager_ns) prefer_eager=false;
            else if(!prefer_eager && eager_ns*1.15 < compiled_ns) prefer_eager=true;
        }
    }
};
static bool finite(float f) {return (std::bit_cast<uint32_t>(f)&0x7f800000u)!=0x7f800000u;}
Tensor Plan::run() const {
    using CostClock=std::chrono::steady_clock;
    const auto run_start=cost_sample?CostClock::now():CostClock::time_point{};
    if(ops.size()<2)return eager();
    // Region keys contain values only. No Tensor, storage or data pointer survives a call.
    struct Key {
        std::array<size_t, 20> words{};
        bool operator==(const Key&) const = default;
    };
    struct Hash {
        size_t operator()(const Key& k) const noexcept {
            size_t h=1469598103934665603ull;
            for(auto value:k.words) h=(h^value)*1099511628211ull;
            return h;
        }
    };
    Key key;
    size_t cursor=0;
    key.words[cursor++]=ops.size();
    for(auto& step:ops)key.words[cursor++]=size_t(step.kind);
    key.words[cursor++]=inputs.size();
    for(auto& t:inputs) {
        key.words[cursor++]=t->shape().size();
        for(auto n:t->shape()) key.words[cursor++]=n;
    }
    std::string display;
    if(trace) {
        for(auto& step:ops)display+=std::to_string(int(step.kind))+",";
        for(auto& t:inputs) { display+=':'; for(auto n:t->shape())display+=std::to_string(n)+"x"; }
    }
    thread_local std::unordered_map<Key,Slot,Hash> sites;
    if(sites.size()>=128 && !sites.contains(key))return eager();
    auto& slot=sites[key];
    if(slot.rejected)return eager();
    if(trace)fprintf(stderr,"REGION capture %s nodes=%zu\n",display.c_str(),ops.size());
    if(++slot.hits<3)return eager();
    static const std::string_view policy=[] { const char* e=std::getenv("C3_AUTO_POLICY"); return e?std::string_view(e):std::string_view("auto"); }();
    if(policy=="eager")return eager();
    if(captureOnly) {
        if(slot.hits==3) {
            auto g=graph();
            runtime::count(runtime::region_captures);
            if(trace)fprintf(stderr,"REGION graph %s\n%s\n",display.c_str(),g.toString().c_str());
        }
        return eager();
    }
    try {
        auto kernel=slot.installed.lock();
        if(!kernel) {
            if(!slot.pending.valid()) {
                CompileOptions opts;
                opts.enable_fusion=false; // Preserve the chain for MLIR's epilogue/EW passes.
                auto g=graph();
                runtime::count(runtime::region_captures);
                if(trace)fprintf(stderr,"REGION submit %s\n%s\n",display.c_str(),g.toString().c_str());
                if(pgo) {
                    opts.pgo_mode=true;
                    kernel=C3Engine::getInstance().compile(g,opts);
                    slot.installed=kernel;
                } else {
                    slot.compile_started=CostClock::now();
                    slot.pending=C3Engine::getInstance().compileAsync(g,opts);
                    return eager();
                }
            } else {
                if(slot.pending.wait_for(std::chrono::seconds(0))!=std::future_status::ready)return eager();
                kernel=slot.pending.get();
                slot.compile_ns=std::chrono::duration<double,std::nano>(CostClock::now()-slot.compile_started).count();
                slot.pending={};
                slot.installed=kernel;
            }
            slot.checked=false;
        }
        if(!kernel)throw std::runtime_error("compile failed");
        // Compare observed execution costs on a sparse alternating schedule.
        // This choice is local to this value-only region signature. It never
        // caches inputs, and retains the same eager/compiled safety guards.
        const bool adaptive = policy=="auto" && !pgo && ops.back().kind!=op::Sum;
        const bool learning = adaptive && (slot.eager_samples<8 || slot.compiled_samples<8);
        const bool sample = adaptive && (learning || (slot.hits % 64u)==0);
        const bool run_eager = adaptive && slot.checked &&
            (learning ? slot.eager_samples<=slot.compiled_samples :
                        (sample ? ((slot.hits/64u)&1u)!=0 : slot.prefer_eager));
        using Clock=std::chrono::steady_clock;
        if(run_eager) {
            const auto begin=sample?Clock::now():Clock::time_point{};
            auto value=eager();
            if(sample)slot.record(false,std::chrono::duration<double,std::nano>(Clock::now()-begin).count());
            if(trace)fprintf(stderr,"REGION adaptive_eager %s\n",display.c_str());
            return value;
        }
        const auto begin=sample?Clock::now():Clock::time_point{};
        Scope guard;
        std::vector<Tensor> bound;
        bound.reserve(inputs.size());
        for(const auto& input:inputs) bound.push_back(input->shallow());
        auto out=kernel->execute(bound);
        if(sample)slot.record(true,std::chrono::duration<double,std::nano>(Clock::now()-begin).count());
        if(out.size()!=1 || out[0].shape()!=ops.back().out || out[0].dtype()!=DType::kFloat ||
           out[0].device()!=DeviceType::kCPU || !out[0].is_contiguous() || !out[0].data_read<float>())
            throw std::runtime_error("bad output");
        if(!slot.checked || pgo || ops.back().kind==op::Sum) {
            auto ref=eager();
            auto a=out[0].data_read<float>(),b=ref.data_read<float>();
            for(size_t j=0;j<ref.numel();++j) {
                if(!finite(a[j]) || !finite(b[j]) || std::abs(a[j]-b[j])>1e-5f*(1+std::abs(b[j])))
                    throw std::runtime_error("first-use parity");
            }
            slot.checked=true;
        }
        if(cost_sample && preCaptureEnabled()) {
            const auto region_end=CostClock::now();
            const auto eager_start=CostClock::now();
            auto reference=eager();
            const double eager_time=std::chrono::duration<double,std::nano>(CostClock::now()-eager_start).count();
            if(reference.shape()!=out[0].shape())throw std::runtime_error("sample parity shape");
            const float* expected=reference.data_read<float>();
            const float* actual=out[0].data_read<float>();
            for(size_t j=0;j<reference.numel();++j) {
                if(!finite(expected[j]) || !finite(actual[j]) || std::abs(expected[j]-actual[j])>1e-5f*(1+std::abs(expected[j])))
                    throw std::runtime_error("sample parity");
            }
            auto it=root_costs.find(root);
            if(it!=root_costs.end()) {
                auto& cost=it->second;
                // Include amortized verification cost instead of treating probes as free.
                const double verification_ns=std::chrono::duration<double,std::nano>(CostClock::now()-region_end).count();
                const double period=double(cost.bypass?kBypassProbePeriod:kRootProbePeriod);
                const double region_time=capture_ns+std::chrono::duration<double,std::nano>(region_end-run_start).count()+verification_ns/period;
                const double alpha=cost.samples?0.125:1.0;
                cost.eager_ns+=(eager_time-cost.eager_ns)*alpha;
                cost.region_ns+=(region_time-cost.region_ns)*alpha;
                cost.compile_ns=std::max(cost.compile_ns,slot.compile_ns);
                ++cost.samples;
                if(cost.samples>=8) {
                    // Past visits are a conservative estimate of future reuse.
                    const double n=double(cost.visits);
                    const double gain=n*(cost.eager_ns-cost.region_ns)-cost.compile_ns;
                    if(!cost.bypass && gain < -0.15*n*cost.eager_ns)cost.bypass=true;
                    else if(cost.bypass && gain > 0.15*n*cost.eager_ns)cost.bypass=false;
                }
                if(trace)fprintf(stderr,"PRECAPTURE sample visits=%zu samples=%zu eager_ns=%.0f region_ns=%.0f compile_ns=%.0f bypass=%d\n",cost.visits,cost.samples,cost.eager_ns,cost.region_ns,cost.compile_ns,int(cost.bypass));
            }
        }
        runtime::count(runtime::region_dispatches);
        if(!pgo) runtime::count(runtime::compiled_dispatches); // PGO may internally delegate to eager.
        if(trace)fprintf(stderr,"REGION execute %s nodes=%zu\n",display.c_str(),ops.size());
        return std::move(out[0]);
    } catch(const std::exception& e) {
        slot.rejected=true;
        if(trace)fprintf(stderr,"REGION fallback %s %s\n",display.c_str(),e.what());
        return eager();
    }
}

struct Value final : PendingStorage {
    std::mutex mutex;
    std::shared_ptr<const Plan> plan;
    Tensor value;
    explicit Value(std::shared_ptr<const Plan> p):plan(std::move(p)){}
    char* resolve() override {
        std::lock_guard lock(mutex);
        if(plan) {
            value=plan->run();
            plan.reset();
        }
        return reinterpret_cast<char*>(value.data_write<float>());
    }
    std::shared_ptr<const Plan> prefix(const Shape& shape) {
        std::lock_guard lock(mutex);
        if(!plan || plan->ops.back().out!=shape || plan->ops.size()>=3)return {};
        return plan;
    }
};
static bool eligible(const Tensor& t) {
    return !t.requires_grad() && t.device()==DeviceType::kCPU && t.dtype()==DType::kFloat &&
        !t.isLazyBox() && !t.storage_offset() && t.is_contiguous() &&
        t.numel() && t.numel()==t.storage().size() && t.shape().size()<=2;
}
static std::optional<Tensor> capture(op kind,const Tensor& a,const Tensor* b=nullptr) {
    static const bool disabled=std::getenv("C3_AUTO_REGION_OFF")!=nullptr;
    if(disabled || g_in_recomputation || ct::detail::g_in_backward() || !regionFusionEnabled() ||
       !hotPathTrackingEnabled() || !eligible(a) || (b && !eligible(*b))) return {};
    Shape shape=a.shape();
    if(b && b->shape().size()>shape.size())return {}; // Broadcast may add output axes.
    if(kind==op::MatMul) {
        if(shape.size()!=2 || b->shape().size()!=2 || shape[1]!=b->shape()[0])return {};
        shape[1]=b->shape()[1];
    } else if(b && b->shape()!=shape && b->numel()!=1 &&
              !(kind==op::Add && shape.size()==2 && b->shape()==Shape{shape[1]}))return {};
    if(preCaptureEnabled()) {
        if(preCaptureReportEnabled()) {
            static thread_local PreCaptureReport report;
            (void)report;
            ++preCaptureEligibleCount;
        }
        const auto remaining=consumeBypassHint(a);
        if(remaining) {
            Scope guard;
            std::optional<Tensor> value;
            switch(kind) {
                case op::MatMul:value.emplace(a.matmul(*b));break;
                case op::Add:value.emplace(a+*b);break;
                case op::Mul:value.emplace(a*(*b));break;
                case op::ReLU:value.emplace(a.relu());break;
                case op::Tanh:value.emplace(a.tanh());break;
                case op::Sum:value.emplace(a.sum(1,true));break;
                default:break;
            }
            if(value) {if(preCaptureReportEnabled())++preCaptureChainBypassCount;addBypassHint(*value,remaining-1);return value;}
        }
    }
    // Short vectors cost more to snapshot than to evaluate directly.
    if(shape.size()==1 && a.numel()<=1024 && (!b || b->numel()==1 || b->shape()==shape)) {
        Scope guard;
        switch(kind) {
            case op::Add:return a+*b;
            case op::Mul:return a*(*b);
            case op::ReLU:return a.relu();
            case op::Tanh:return a.tanh();
            default:break;
        }
    }
    auto old=std::dynamic_pointer_cast<Value>(a.storage().pendingValue());
    auto prefix=old && kind!=op::MatMul ? old->prefix(shape) : nullptr;
    if(!prefix && (!b || a.numel()<8))return {};
    RootKey root{};bool cost_sample=false;
    if(prefix) {root=prefix->root;cost_sample=prefix->cost_sample;}
    else if(preCaptureEnabled() && b) {
        root=rootKey(kind,a,*b);
        auto it=root_costs.find(root);
        if(it==root_costs.end() && root_costs.size()<128)it=root_costs.emplace(root,RootCost{}).first;
        if(it!=root_costs.end()) {
            auto& cost=it->second;
            ++cost.visits;
            const bool probe=cost.bypass ? cost.visits%kBypassProbePeriod==0 : cost.visits%kRootProbePeriod==0;
            if(cost.bypass && !probe) {
                ++cost.bypasses;
                ++preCaptureBypassCount;
                if(trace && cost.bypasses%1024==1)fprintf(stderr,"PRECAPTURE bypass visits=%zu bypasses=%zu\n",cost.visits,cost.bypasses);
                Scope guard;
                std::optional<Tensor> value;
                switch(kind) {
                    case op::MatMul:value.emplace(a.matmul(*b));break;
                    case op::Add:value.emplace(a+*b);break;
                    case op::Mul:value.emplace(a*(*b));break;
                    default:break;
                }
                if(value) {addBypassHint(*value,2);return value;}
            }
            cost_sample=probe;
        }
    }
    const auto capture_start=cost_sample?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
    if(kind==op::Sum) {
        if(!prefix || shape.size()!=2 || prefix->ops.front().kind==op::MatMul)return {};
        shape[1]=1;
    }
    auto p=std::make_shared<Plan>();
    if(prefix)*p=*prefix;
    else p->inputs.push_back(std::make_shared<Tensor>(a.detach()));
    if(b) {
        Tensor rhs=b->detach();
        if(kind==op::Add && shape.size()==2 && rhs.shape()==shape && shape[0]>1) {
            // Only compress exactly identical rows, including signed zeros.
            auto* data=rhs.data_read<float>();
            const auto n=shape[1];
            if(!std::memcmp(data,data+n,(rhs.numel()-n)*sizeof(float))) {
                Tensor bias(ShapeTag{},{n},DType::kFloat,DeviceType::kCPU,false);
                std::memcpy(bias.data_write<float>(),data,n*sizeof(float));
                rhs=std::move(bias);
            }
        }
        p->inputs.push_back(std::make_shared<Tensor>(std::move(rhs)));
    }
    p->root=root;p->cost_sample=cost_sample;
    p->ops.push_back({kind,shape});
    if(cost_sample)p->capture_ns+=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-capture_start).count();
    if(!b || p->ops.size()==3)return p->run();
    Tensor result(PlaceholderTag{},shape,DType::kFloat,DeviceType::kCPU);
    result.storage()=Storage(std::shared_ptr<char>(&pendingMarker,PendingOwner{std::make_shared<Value>(p)}),
                             result.numel(),DType::kFloat,DeviceType::kCPU);
    return result;
}
} // namespace
#define CT_AUTO_REGION(...) if(auto value=ct::c3::automatic::capture(__VA_ARGS__))return std::move(*value)
#else
#define CT_AUTO_REGION(...) ((void)0)
#endif
