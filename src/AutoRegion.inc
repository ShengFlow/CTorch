// Included once in Tensor.cpp. No operator-number or Tensor/Storage layout changes.
#if defined(CT_ENABLE_MLIR) && !defined(CT_DISABLE_C3)
#include "C3/PGOManager.h"
#include "C3/HostReduction.h"
#include "C3/RegionExecution.h"
#include "RegionTiming.h"
#include "RegionAdmission.h"
#include <atomic>
#include <array>
#include <bit>
#include <chrono>
#include <variant>
#include <string_view>
#include <unordered_map>
namespace ct::c3::automatic {
using Shape = ctorch::TensorAxis;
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
static thread_local std::unordered_map<RootKey,RootCost,RootHash> root_costs;
thread_local size_t preCaptureBypassCount=0;
static thread_local size_t preCaptureEligibleCount=0, preCaptureChainBypassCount=0;
static thread_local size_t waitingCount=0,privateCount=0,sharedCount=0;
static thread_local size_t floorCount=0,probeCount=0,unpairedCount=0,learnedCount=0,recoveredCount=0;
struct PreCaptureReport {
    ~PreCaptureReport() {
        std::fprintf(stderr,"PRECAPTURE_STAT eligible=%zu entry_bypass=%zu chain_bypass=%zu floor=%zu probes=%zu unpaired=%zu learned=%zu recovered=%zu waiting=%zu private=%zu shared=%zu\n",
                     preCaptureEligibleCount,preCaptureBypassCount,preCaptureChainBypassCount,
                     floorCount,probeCount,unpairedCount,learnedCount,recoveredCount,waitingCount,privateCount,sharedCount);
    }
};
static bool preCaptureReportEnabled() {
    static const bool on=std::getenv("C3_PRECAPTURE_REPORT")!=nullptr;
    return on;
}
// Hints hold value IDs only. They are consumed once and never own data.
struct BypassHint { size_t tensor_id=0; unsigned remaining=0; };
static thread_local std::array<BypassHint,64> bypass_hints{};
static void addBypassHint(const Tensor& output,unsigned remaining) {
    if(remaining)bypass_hints[output.id()%bypass_hints.size()]={output.id(),remaining};
}
static unsigned consumeBypassHint(const Tensor& input) {
    auto& h=bypass_hints[input.id()%bypass_hints.size()];
    if(!h.remaining || h.tensor_id!=input.id())return 0;
    const auto remaining=h.remaining;
    h.remaining=0;
    return remaining;
}
static bool automaticPolicy() {
    static const bool automatic=[] {
        const char* p=std::getenv("C3_AUTO_POLICY");
        return !p || std::string_view(p)=="auto";
    }();
    return automatic && !captureOnly && !pgo;
}
static bool preCaptureEnabled() {
    static const bool enabled=[] {
        const char* p=std::getenv("C3_PRECAPTURE");
        return p && std::string_view(p)=="1";
    }();
    return enabled && automaticPolicy();
}
static RootKey rootKey(op kind,const Tensor& a,const Tensor& b,bool ownedScalar) {
    RootKey key;size_t i=0;key.words[i++]=size_t(kind);
    key.words[i++]=a.shape().size();for(auto n:a.shape())key.words[i++]=n;
    key.words[i++]=b.shape().size();for(auto n:b.shape())key.words[i++]=n;
    key.words[i]=ownedScalar?1:(&a==&b?2:0);
    return key;
}
// The capture grammar admits at most three operators on rank <= 2.
// Store *owned* shapes, never views into an operand or a temporary.
struct Steps {
    std::array<Step,3> items{};
    size_t count=0;
    size_t size() const noexcept { return count; }
    const Step* begin() const noexcept { return items.data(); }
    const Step* end() const noexcept { return begin()+count; }
    const Step& front() const noexcept { return items.front(); }
    const Step& back() const noexcept { return items[count-1]; }
    void push_back(Step step) { items.at(count)=std::move(step); ++count; }
};
struct Plan {
    Steps saved;
    // Directly consumable by CompiledKernel::execute. Each retained input
    // owns a snapshot. Extending a prefix only shares those private buffers.
    std::vector<Tensor> inputs;
    RootKey root{};
    bool cost_sample=false;
    double capture_ns=0;
    Tensor eager(const Steps& ops) const {
        Scope scope;
        if (ops.size()==1) {
            switch (ops.front().kind) {
            case op::MatMul:return inputs.front().matmul(inputs[1]);
            case op::Mul:return inputs.front()*inputs[1];
            case op::Add:return inputs.front()+inputs[1];
            default:break;
            }
        }
        Tensor x=inputs.front().shallow();
        size_t i=1;
        for(auto& s:ops) {
            switch(s.kind) {
            case op::MatMul:x=x.matmul(inputs[i++]);break;
            case op::Mul:x=x*(inputs[i++]);break;
            case op::Add:x=x+(inputs[i++]);break;
            case op::ReLU:x=x.relu();break;
            case op::Tanh:x=x.tanh();break;
            case op::Sum:x=x.sum(1,true);break;
            default:throw std::logic_error("unsupported region");
            }
        }
        return x;
    }
    Graph graph(const Steps& ops) const {
        Graph g;
        std::vector<size_t> ids;
        for(auto& input:inputs) ids.push_back(g.addInput(TensorDesc::fromShape(input.shape())));
        size_t x=ids.front(),i=1;
        auto a=TensorDesc::fromShape(inputs.front().shape());
        for(auto& s:ops) {
            auto out=TensorDesc::fromShape(s.out);
            if(s.kind==op::Tanh) x=g.addNode(TanhNode{a},{x},out);
            else if(s.kind==op::Sum) x=g.addNode(SumReduceNode{a,1,true},{x},out);
            else if(s.kind==op::ReLU) x=g.addNode(ReLUNode{a},{x},out);
            else {
                auto b=TensorDesc::fromShape(inputs.at(i).shape());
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
    Tensor run(const Steps& ops,double extra_ns=0) const;
    Tensor run() const { return run(saved); }
};
struct Slot {
    unsigned hits=0;
    CompileFuture pending;
    std::weak_ptr<CompiledKernel> installed;
    bool checked=false, rejected=false, strict_sum=false;
    std::chrono::steady_clock::time_point compile_started{};
    double compile_ns=0;
    RegionTiming timing;
};
static bool finite(float f) {return (std::bit_cast<uint32_t>(f)&0x7f800000u)!=0x7f800000u;}
static Tensor published(Tensor&& result);
Tensor Plan::run(const Steps& ops,double extra_ns) const {
    using CostClock=std::chrono::steady_clock;
    const auto run_start=cost_sample?CostClock::now():CostClock::time_point{};
    const auto markWaiting=[&](bool waiting) {
        if(preCaptureEnabled()) {
            auto it=root_costs.find(root);
            if(it!=root_costs.end()) {
                if(waiting)it->second.waiting();
                else it->second.ready();
            }
        }
    };
    const auto replayOnly=[&] {
        if(cost_sample && preCaptureEnabled()) {
            auto it=root_costs.find(root);
            if(it!=root_costs.end()) {
                auto& c=it->second;
                const bool before=c.bypass;
                c.unpaired();
                if(preCaptureReportEnabled()) {++unpairedCount;learnedCount+=!before && c.bypass;}
            }
        }
        return eager(ops);
    };
    if(ops.size()<2)return replayOnly();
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
        key.words[cursor++]=t.shape().size();
        for(auto n:t.shape()) key.words[cursor++]=n;
    }
    std::string display;
    if(trace) {
        for(auto& step:ops)display+=std::to_string(int(step.kind))+",";
        for(auto& t:inputs) { display+=':'; for(auto n:t.shape())display+=std::to_string(n)+"x"; }
    }
    thread_local std::unordered_map<Key,Slot,Hash> sites;
    if(sites.size()>=128 && !sites.contains(key))return replayOnly();
    auto& slot=sites[key];
    if(slot.rejected)return replayOnly();
    if(trace)fprintf(stderr,"REGION capture %s nodes=%zu\n",display.c_str(),ops.size());
    if(++slot.hits<3)return eager(ops);
    static const std::string_view policy=[] { const char* e=std::getenv("C3_AUTO_POLICY"); return e?std::string_view(e):std::string_view("auto"); }();
    if(policy=="eager")return eager(ops);
    if(captureOnly) {
        if(slot.hits==3) {
            auto g=graph(ops);
            runtime::count(runtime::region_captures);
            if(trace)fprintf(stderr,"REGION graph %s\n%s\n",display.c_str(),g.toString().c_str());
        }
        return eager(ops);
    }
    try {
        auto kernel=slot.installed.lock();
        if(!kernel) {
            if(!slot.pending.valid()) {
                CompileOptions opts;
                opts.enable_fusion=false; // Preserve the chain for MLIR's epilogue/EW passes.
                auto g=graph(ops);
                runtime::count(runtime::region_captures);
                if(trace)fprintf(stderr,"REGION submit %s\n%s\n",display.c_str(),g.toString().c_str());
                if(pgo) {
                    opts.pgo_mode=true;
                    kernel=C3Engine::getInstance().compile(g,opts);
                    slot.installed=kernel;
                } else {
                    slot.compile_started=CostClock::now();
                    slot.pending=C3Engine::getInstance().compileAsync(g,opts);
                    markWaiting(true);
                    return eager(ops);
                }
            } else {
                if(slot.pending.wait_for(std::chrono::seconds(0))!=std::future_status::ready) {
                    markWaiting(true);
                    return eager(ops);
                }
                markWaiting(false);
                kernel=slot.pending.get();
                slot.compile_ns=std::chrono::duration<double,std::nano>(CostClock::now()-slot.compile_started).count();
                slot.pending={};
                slot.installed=kernel;
            }
            slot.checked=false;
            slot.timing={};
            slot.strict_sum=kernel && ops.back().kind==op::Sum &&
                hasStrictHostReduction(*kernel);
        }
        if(!kernel)throw std::runtime_error("compile failed");
        // Compare observed execution costs on a sparse alternating schedule.
        // This choice is local to this value-only region signature. It never
        // caches inputs, and retains the same eager/compiled safety guards.
        const bool adaptive = policy=="auto" && !pgo && (ops.back().kind!=op::Sum || slot.strict_sum);
        // The first call may fault in code and initialize output pools.
        // Validate it unconditionally and start sampling afterwards.
        const bool sample=adaptive && slot.checked && slot.timing.measure(slot.hits);
        // A root probe must sample both paths even if the post-capture
        // policy would replay Eager. Otherwise capture cannot learn to stop.
        const bool probe=cost_sample && slot.checked && adaptive && preCaptureEnabled();
        const bool run_eager=adaptive && !probe && slot.checked && slot.timing.runEager(slot.hits);
        using Clock=std::chrono::steady_clock;
        if(run_eager) {
            const auto begin=sample?Clock::now():Clock::time_point{};
            auto value=eager(ops);
            if(sample)slot.timing.observe(false,std::chrono::duration<double,std::nano>(Clock::now()-begin).count());
            if(trace)fprintf(stderr,"REGION adaptive_eager %s\n",display.c_str());
            return value;
        }
        const auto begin=sample?Clock::now():Clock::time_point{};
        Scope guard;
        bool owned=false;
        auto out=executeRegion(*kernel,inputs,&owned);
        if(out.shape()!=ops.back().out || out.dtype()!=DType::kFloat ||
           out.device()!=DeviceType::kCPU || !out.is_contiguous() || !out.data_read<float>())
            throw std::runtime_error("bad output");
        if(sample)slot.timing.observe(true,std::chrono::duration<double,std::nano>(Clock::now()-begin).count());
        // All kernels keep first-use validation. The verified fused CPU ABI
        // certifies each value internally. Other reductions keep full replay.
        if(!slot.checked || pgo || (ops.back().kind==op::Sum && !slot.strict_sum)) {
            auto ref=eager(ops);
            auto a=out.data_read<float>(),b=ref.data_read<float>();
            // A verified reduction must preserve the rounded CPU value, even
            // when an older compiled kernel falls inside a relative tolerance.
            if (ops.back().kind==op::Sum && std::memcmp(a,b,ref.numel()*sizeof(float))) {
                if(slot.strict_sum)slot.rejected=true;
                return ref;
            }
            for(size_t j=0;j<ref.numel();++j) {
                if(!finite(a[j]) || !finite(b[j]) || std::abs(a[j]-b[j])>1e-5f*(1+std::abs(b[j])))
                    throw std::runtime_error("first-use parity");
            }
            slot.checked=true;
        }
        if(probe) {
            const auto region_end=CostClock::now();
            const auto eager_start=CostClock::now();
            auto reference=eager(ops);
            const double eager_time=std::chrono::duration<double,std::nano>(CostClock::now()-eager_start).count();
            if(reference.shape()!=out.shape())throw std::runtime_error("sample parity shape");
            const float* expected=reference.data_read<float>();
            const float* actual=out.data_read<float>();
            for(size_t j=0;j<reference.numel();++j) {
                if(!finite(expected[j]) || !finite(actual[j]) || std::abs(expected[j]-actual[j])>1e-5f*(1+std::abs(expected[j])))
                    throw std::runtime_error("sample parity");
            }
            auto it=root_costs.find(root);
            if(it!=root_costs.end()) {
                auto& cost=it->second;
                // Include amortized verification cost instead of treating probes as free.
                const double verification_ns=std::chrono::duration<double,std::nano>(CostClock::now()-region_end).count();
                const double period=double(cost.bypass?RootCost::bypassPeriod:RootCost::probePeriod);
                const double region_time=extra_ns+capture_ns+std::chrono::duration<double,std::nano>(region_end-run_start).count()+verification_ns/period;
                const bool before=cost.bypass;
                cost.observe(eager_time,region_time);
                if(sample)slot.timing.observe(false,eager_time);
                if(preCaptureReportEnabled()) {
                    ++probeCount;
                    learnedCount+=!before && cost.bypass;
                    recoveredCount+=before && !cost.bypass;
                }
                if(trace)fprintf(stderr,"PRECAPTURE sample visits=%zu samples=%u eager_ns=%.0f region_ns=%.0f compile_ns=%.0f bypass=%d\n",cost.visits,cost.ratios.count,eager_time,region_time,slot.compile_ns,int(cost.bypass));
            }
        }
        runtime::count(runtime::region_dispatches);
        if(!pgo) runtime::count(runtime::compiled_dispatches); // PGO may internally delegate to eager.
        if(trace)fprintf(stderr,"REGION execute %s nodes=%zu\n",display.c_str(),ops.size());
        if(owned && preCaptureEnabled() &&
           (ops.back().kind==op::Tanh || ops.back().kind==op::ReLU) &&
           out.numel()>=4096 && out.storage_offset()==0 && out.storage().size()==out.numel())
            return published(std::move(out));
        return out;
    } catch(const std::exception& e) {
        slot.rejected=true;
        if(trace)fprintf(stderr,"REGION fallback %s %s\n",display.c_str(),e.what());
        return replayOnly();
    }
}

struct Value final : PendingStorage {
    std::mutex mutex;
    // The storage owner and plan have the same lifetime until publication.
    // Keep them in one allocation. Raw access consumes the plan permanently.
    std::variant<Plan,Tensor> state;
    enum class Access : unsigned char { Private, SharedReadOnly, Exposed };
    Access access=Access::Private;
    Tensor& materializeLocked() {
        if (auto* plan=std::get_if<Plan>(&state)) {
            // Evaluate before replacing the active alternative. A throwing run
            // leaves the plan intact and Tensor's move constructor is noexcept.
            Tensor result=plan->run();
            state.emplace<Tensor>(std::move(result));
        }
        return std::get<Tensor>(state);
    }
    char* resolve() override {
        std::lock_guard lock(mutex);
        auto& result=materializeLocked();
        // The first public pointer may be kept indefinitely. Isolate the
        // external aliases together before publishing it, even on data_read.
        if (access==Access::SharedReadOnly) {
            auto copy=result.storage().clone();
            result.storage()=std::move(copy);
        }
        access=Access::Exposed;
        return reinterpret_cast<char*>(result.data_write<float>());
    }
    // Called only with a whole dense, offset-zero binding. The caller must
    // hold no other prefix lock. A resolved RHS with a previously published
    // pointer is never eligible, even when the caller promises only reads.
    std::optional<Tensor> retainPrivate(const Tensor& binding) {
        std::lock_guard lock(mutex);
        if(access==Access::Exposed)return {};
        auto& value=materializeLocked();
        if(value.sizes()!=binding.sizes() || value.storage_offset()!=0 ||
           !value.is_contiguous() || value.storage().pendingValue() ||
           value.numel()!=value.storage().size() || value.requires_grad())return {};
        auto snapshot=value.shallow();
        if(preCaptureReportEnabled())++sharedCount;
        access=Access::SharedReadOnly;
        return snapshot;
    }
    // Valid only while caller holds the lock and the PendingOwner. Never
    // acquire another pending value or read an external tensor under this lock.
    const Plan* prefix(const Shape& shape,std::unique_lock<std::mutex>& lock) {
        std::unique_lock guard(mutex);
        const auto* plan=std::get_if<Plan>(&state);
        if(!plan || plan->saved.back().out!=shape || plan->saved.size()>=3)return nullptr;
        lock=std::move(guard);
        return plan;
    }
};
// Only a fresh single-output allocation can be shared. The caller and its
// views always go through Value::resolve. A subsequent consumer may retain
// the private bytes, and exposing a pointer first severs future sharing.
static Tensor published(Tensor&& result) {
    if(preCaptureReportEnabled())++privateCount;
    Tensor visible(PlaceholderTag{},result.sizes(),DType::kFloat,DeviceType::kCPU);
    auto owner=std::make_shared<Value>();
    owner->state.emplace<Tensor>(std::move(result));
    visible.storage()=Storage(std::shared_ptr<char>(&pendingMarker,PendingOwner{std::move(owner)}),
                              visible.numel(),DType::kFloat,DeviceType::kCPU);
    return visible;
}

// Only a dense repeated row qualifies. All views and shallow copies share
// the PendingOwner. The first raw access publishes a private dense copy,
// permanently invalidating the compact binding, including on a mutable alias.
class RepeatedRows final : public PendingStorage {
    std::mutex mutex;
    size_t rows,cols;
    Storage snapshot,materialized;
public:
    RepeatedRows(const float* data,size_t m,size_t n):
        rows(m),cols(n),snapshot(data,n,DType::kFloat,DeviceType::kCPU) {}
    char* resolve() override {
        std::lock_guard lock(mutex);
        if(snapshot.size()) {
            Storage dense(rows*cols,DType::kFloat,DeviceType::kCPU);
            float* out=dense.data<float>();
            for(size_t r=0;r<rows;++r)
                std::memcpy(out+r*cols,snapshot.data<float>(),cols*sizeof(float));
            materialized=std::move(dense);
            snapshot=Storage{};
        }
        return reinterpret_cast<char*>(materialized.data<float>());
    }
    std::optional<Storage> bind(const Tensor& t) {
        std::lock_guard lock(mutex);
        if(!snapshot.size() || t.sizes().size()!=2 || t.sizes()[0]!=rows ||
           t.sizes()[1]!=cols || !t.is_contiguous() || t.storage_offset() ||
           t.numel()!=t.storage().size())return {};
        return snapshot;
    }
};
static bool enabled() {
    static const bool disabled=std::getenv("C3_AUTO_REGION_OFF")!=nullptr;
    return !disabled && !g_in_recomputation && !ct::detail::g_in_backward() &&
           regionFusionEnabled() && hotPathTrackingEnabled();
}
static Tensor repeatRow(const Tensor& src,const std::vector<size_t>& shape) {
    Tensor result(PlaceholderTag{},shape,DType::kFloat,DeviceType::kCPU);
    auto owner=std::make_shared<RepeatedRows>(src.data_read<float>(),shape[0],shape[1]);
    result.storage()=Storage(std::shared_ptr<char>(&pendingMarker,PendingOwner{std::move(owner)}),
                             result.numel(),DType::kFloat,DeviceType::kCPU);
    return result;
}

std::optional<Tensor> tryDeferredAdd(const Tensor& a,const Tensor& b,
                                     const std::shared_ptr<PendingStorage>& pending) {
    if(a.dtype()!=DType::kFloat || b.dtype()!=DType::kFloat ||
       a.device()!=DeviceType::kCPU || b.device()!=DeviceType::kCPU ||
       a.isLazyBox() || b.isLazyBox() || a.sizes()!=b.sizes() || !a.is_contiguous() ||
       !b.is_contiguous() || a.storage_offset() || b.storage_offset() ||
       a.numel()!=a.storage().size() || b.numel()!=b.storage().size())return {};
    if(auto* rows=dynamic_cast<RepeatedRows*>(pending.get())) {
        if(auto row=rows->bind(b)) {
            Tensor out(ShapeTag{},a.sizes(),a.dtype(),a.device(),false);
            addRows(a.data_read<float>(),row->data<float>(),out.data_write<float>(),a.sizes()[0],a.sizes()[1]);
            return out;
        }
    } else if(auto* v=dynamic_cast<Value*>(pending.get())) {
        // A grad boundary may consume the root without ever extending it.
        // Do not destroy the prefix: a second branch can still use or mutate b.
        std::unique_lock<std::mutex> lock;
        auto* plan=v->prefix(b.sizes(),lock);
        if(plan && plan->saved.size()==1 && plan->saved.front().kind==op::Mul &&
           plan->inputs[0].sizes()==a.sizes() && plan->inputs[1].numel()==1) {
            Storage input=plan->inputs[0].storage();
            const float scale=plan->inputs[1].data_read<float>()[0];
            lock.unlock();
            Tensor out(ShapeTag{},a.sizes(),a.dtype(),a.device(),false);
            addScaled(a.data_read<float>(),input.data<float>(),scale,out.data_write<float>(),a.numel());
            return out;
        }
    }
    return {};
}

static Tensor retainOrCopy(const Tensor& t) {
    auto pending=t.storage().pendingValue();
    if(auto* owner=dynamic_cast<Value*>(pending.get()))
        if(auto saved=owner->retainPrivate(t))return std::move(*saved);
    return t.detach();
}
static bool eligible(const Tensor& t) {
    if(t.device()!=DeviceType::kCPU || t.dtype()!=DType::kFloat || t.isLazyBox() ||
       t.storage_offset() || t.sizes().size()>2 || !t.is_contiguous())return false;
    const auto n=t.numel();
    return n && n==t.storage().size() && !t.storage().empty();
}
// Bypass a fixed-cost optional<Tensor> return on the smallest operations.
// This is a strict subset of the existing auto policy, including its
// rank, storage, device and gradient constraints. Retain native dispatch.
static inline void reportEligible() {
    static thread_local PreCaptureReport report;
    (void)report;
    ++preCaptureEligibleCount;
}
static inline bool cheapBinary(const Tensor& a,const Tensor& b) {
    if(a.requires_grad() || b.requires_grad() || !preCaptureEnabled() ||
       !belowCaptureFloor(a.numel()) || !enabled() || !eligible(a) ||
       (&a!=&b && !eligible(b)) || a.storage().pendingValue())return false;
    if(a.sizes()!=b.sizes() && (b.numel()!=1 || a.sizes().size()<b.sizes().size()))return false;
    if(preCaptureReportEnabled()) {reportEligible();++floorCount;}
    ++preCaptureBypassCount;
    return true;
}
// Only called on eligible dense CPU inputs without gradient edges. Reuse
// the scheduler's native kernels, without recursively re-entering capture.
static Tensor direct(op kind,const Tensor& a,const Tensor* b) {
    Scope guard;
    switch(kind) {
        case op::MatMul:return AutoGrad::dispatch<op::MatMul>(a,*b);
        case op::Add:return AutoGrad::dispatch<op::Add>(a,*b);
        case op::Mul:return AutoGrad::dispatch<op::Mul>(a,*b);
        case op::ReLU:return AutoGrad::dispatch<op::ReLU>(a);
        case op::Tanh:return AutoGrad::dispatch<op::Tanh>(a);
        case op::Sum:return a.sum(1,true);
        default:throw std::logic_error("unsupported automatic region operation");
    }
}
static std::optional<Tensor> capture(op kind,const Tensor& a,const Tensor* b=nullptr,bool ownedScalar=false) {
    if(a.requires_grad() || (b && b->requires_grad()) ||
       !enabled() || !eligible(a) || (b && b!=&a && !eligible(*b)))return {};
    const auto& shape=a.sizes();
    if(b && b->shape().size()>shape.size())return {}; // Broadcast may add output axes.
    if(kind==op::MatMul) {
        if(shape.size()!=2 || b->shape().size()!=2 || shape[1]!=b->shape()[0])return {};
        if(shape[0]>SIZE_MAX/b->shape()[1])return {};
    } else if(b && b->shape()!=shape && b->numel()!=1 &&
              !(kind==op::Add && shape.size()==2 && b->shape()==Shape{shape[1]}))return {};
    if(preCaptureEnabled()) {
        if(preCaptureReportEnabled())reportEligible();
        const size_t extent=kind==op::MatMul ? shape[0]*b->sizes()[1] : a.numel();
        if(belowCaptureFloor(extent,kind==op::MatMul?shape[1]:1) && !a.storage().pendingValue()) {
            if(preCaptureReportEnabled())++floorCount;
            ++preCaptureBypassCount;
            return direct(kind,a,b);
        }
        if(const auto remaining=consumeBypassHint(a)) {
            auto value=direct(kind,a,b);
            if(preCaptureReportEnabled())++preCaptureChainBypassCount;
            addBypassHint(value,remaining-1);
            return value;
        }
    }
    if(automaticPolicy() && shape.size()==1 && a.numel()<=1024 && (!b || b->numel()==1 || b->shape()==shape) &&
       (kind==op::Add || kind==op::Mul || kind==op::ReLU || kind==op::Tanh))
        return direct(kind,a,b);
    auto old=std::dynamic_pointer_cast<Value>(a.storage().pendingValue());
    std::unique_lock<std::mutex> prefixLock;
    const auto* prefix=old && kind!=op::MatMul ? old->prefix(shape,prefixLock) : nullptr;
    if(!prefix && (!b || a.numel()<8))return {};
    RootKey root{};bool cost_sample=false;
    if(prefix) {root=prefix->root;cost_sample=prefix->cost_sample;}
    else if(preCaptureEnabled() && b) {
        root=rootKey(kind,a,*b,ownedScalar);
        auto it=root_costs.find(root);
        if(it==root_costs.end() && root_costs.size()<128)it=root_costs.emplace(root,RootCost{}).first;
        if(it!=root_costs.end()) {
            auto& cost=it->second;
            const auto route=cost.next();
            if(route==RootCost::Route::Eager) {
                ++preCaptureBypassCount;
                if(preCaptureReportEnabled() && !cost.bypass)++waitingCount;
                if(trace && cost.bypasses%1024==1)fprintf(stderr,"PRECAPTURE bypass visits=%zu bypasses=%zu\n",cost.visits,cost.bypasses);
                auto value=direct(kind,a,b);
                addBypassHint(value,2);
                return value;
            }
            cost_sample=route==RootCost::Route::Probe;
        }
    }
    const auto capture_start=cost_sample?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
    Shape outputShape=shape;
    if(kind==op::MatMul)outputShape[1]=b->sizes()[1];
    if(kind==op::Sum) {
        if(!prefix || shape.size()!=2 || prefix->saved.front().kind==op::MatMul)return {};
        outputShape[1]=1;
    }
    // A terminal unary step changes no inputs. The prefix owner stays
    // alive through the call, including async submission and any fallback.
    if(!b) {
        auto steps=prefix->saved;
        steps.push_back({kind,outputShape});
        const double extra=cost_sample ? std::chrono::duration<double,std::nano>(
            std::chrono::steady_clock::now()-capture_start).count() : 0.;
        return prefix->run(steps,extra);
    }
    const bool terminal=prefix && prefix->saved.size()==2;
    // A terminal step runs synchronously. Compilation retains geometry only.
    // The earlier immutable snapshots and the terminal binding outlive execute().
    const auto build = [&](Plan& p) {
        if(prefix) {
            p.saved=prefix->saved;
            p.capture_ns=prefix->capture_ns;
            p.inputs.reserve(prefix->inputs.size()+size_t(b!=nullptr));
            for(const auto& input:prefix->inputs)p.inputs.emplace_back(input);
            // b may alias a, or another thread may be capturing b+a.
            // From this point use only p and its retained snapshot owners.
            prefixLock.unlock();
        } else {
            p.inputs.reserve(2);
            p.inputs.emplace_back(retainOrCopy(a));
        }
        if(b) {
            auto bind=[&]() -> Tensor {
                if(!prefix && b==&a)return p.inputs.front().shallow();
                auto pending=b->storage().pendingValue();
                if(!terminal) {
                    if(auto* value=dynamic_cast<Value*>(pending.get()))
                        if(auto saved=value->retainPrivate(*b))return std::move(*saved);
                }
                if(kind==op::Add && shape.size()==2 && b->shape()==shape && shape[0]>1) {
                    if(auto* rows=dynamic_cast<RepeatedRows*>(pending.get())) {
                        if(auto row=rows->bind(*b)) {
                            Tensor bias(PlaceholderTag{},{shape[1]},DType::kFloat,DeviceType::kCPU);
                            bias.storage()=std::move(*row);
                            return bias;
                        }
                    }
                    // Compare before cloning: equal rows only require a one-row snapshot.
                    const auto* data=b->data_read<float>();
                    const auto n=shape[1];
                    if(!std::memcmp(data,data+n,(b->numel()-n)*sizeof(float))) {
                        Tensor bias(ShapeTag{},{n},DType::kFloat,DeviceType::kCPU,false);
                        std::memcpy(bias.data_write<float>(),data,n*sizeof(float));
                        return bias;
                    }
                }
                // ownedScalar originates only in the float overload, which
                // constructs a private scalar whose address never escapes.
                return (terminal || ownedScalar) ? b->shallow() : b->detach();
            };
            p.inputs.emplace_back(bind());
        }
        p.root=root;p.cost_sample=cost_sample;
        p.saved.push_back({kind,outputShape});
        if(cost_sample)p.capture_ns+=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-capture_start).count();
    };
    if(terminal) {
        Plan local;
        build(local);
        return local.run();
    }
    auto owner=std::make_shared<Value>();
    build(std::get<Plan>(owner->state));
    Tensor result(PlaceholderTag{},outputShape,DType::kFloat,DeviceType::kCPU);
    result.storage()=Storage(std::shared_ptr<char>(&pendingMarker,PendingOwner{std::move(owner)}),
                             result.numel(),DType::kFloat,DeviceType::kCPU);
    return result;
}
} // namespace
#define CT_AUTO_REGION(...) if(auto value=ct::c3::automatic::capture(__VA_ARGS__))return std::move(*value)
#else
#define CT_AUTO_REGION(...) ((void)0)
#endif
