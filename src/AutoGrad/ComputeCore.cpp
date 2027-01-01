#include "GradientDemand.h"
/**
 *@file ComputeCore.cpp
 *@author Beapoe
 *@brief 计算核心
 *@date 2026/2/22
 **/

#include <utility>
#include <queue>
#include <algorithm>
#include <functional>
#include <unordered_map>
#include <unordered_set>

#include "../../include/AutoGrad/ComputeCore.h"
#include "../../include/AutoGrad/Node.h"
#include "../../include/CtorchError.h"
#include "../../include/CtorchScheduler.h"  // ct::detail::set_in_backward（DEBT-NEW-7 H2 fix）
#include "../../include/ThreadPool.h"
#include "../../include/Arena.h"
#include "../../include/AutoGrad.h"
#ifndef CT_DISABLE_C3
#include "C3/C3BackwardCapture.h"  // DEBT-NEW-7 v0.5.1+ 接通 C3 backward fusion
#endif
#ifdef __OBJC__
#include "../../src/kernels/kernels.h"
#endif

namespace {
// Only graph metadata belongs in this index. Entries own gradients until consumed.
struct BackwardContext {
    struct Slot {
        Node* key;
        std::vector<Tensor> grads;
    };
    ct::autograd::detail::GradientScratch scratch;
    std::vector<Slot> slots;
    std::vector<size_t> index;  // 0 means empty, otherwise slot number + 1
    std::vector<size_t> ready;
    size_t head = 0;
    bool busy = false;

    size_t position(Node* key) const {
        size_t i = (reinterpret_cast<uintptr_t>(key) >> 4) * size_t(2654435761u);
        i ^= i >> 13;
        i &= index.size()-1;
        while (index[i] && slots[index[i]-1].key != key)
            i = (i+1) & (index.size()-1);
        return i;
    }
    size_t intern(Node* key) {
        if (index.empty() || slots.size()*2 >= index.size()) {
            index.assign(index.empty()?64:index.size()*2,0);
            for (size_t j=0;j<slots.size();++j) index[position(slots[j].key)] = j+1;
        }
        auto pos = position(key);
        if (!index[pos]) {
            slots.push_back({key,{}});
            index[pos] = slots.size();
        }
        return index[pos]-1;
    }
    void prepare(Node* root, bool reset) {
        intern(root);
        // Root keeps the entire DAG alive through execution. Count each edge
        // (including repeated operands), visiting each distinct node once.
        for (size_t i=0;i<slots.size();++i) {
            Node* n=slots[i].key;
            if (reset) n->setCount(0);
            for (const auto& up:n->getUpStreamNodes()) if(up) intern(up.get());
        }
        if (reset) for (auto& slot:slots)
            for (const auto& up:slot.key->getUpStreamNodes())
                if(up) up->setCount(up->getCount()+1);
        ready.push_back(0);
    }
    void add(GradPack& pack) {
        if (!pack._targetNode) return;
        auto id=index[position(pack._targetNode.get())];
        if (!id) throw std::logic_error("gradient target outside active graph");
        auto& dst=slots[id-1].grads;
        if (dst.empty()) dst=std::move(pack._grad);
        else for (size_t i=0;i<pack._grad.size();++i) {
            if (i==dst.size()) dst.push_back(std::move(pack._grad[i]));
            else if (dst[i].numel()) dst[i]=dst[i]+pack._grad[i];
            else dst[i]=std::move(pack._grad[i]);
        }
        if (pack._targetNode->decrease()) ready.push_back(id-1);
    }
    void release() {
        // Drop every Tensor and graph reference, also on exceptions.
        scratch.pending.clear();
        slots.clear();
        ready.clear();
        head=0;
        if (index.size()>8192) {
            decltype(index){}.swap(index);
            decltype(slots){}.swap(slots);
            decltype(ready){}.swap(ready);
        } else std::fill(index.begin(),index.end(),0);
        busy=false;
    }
};

struct ContextLease {
    BackwardContext nested;
    BackwardContext& ctx;
    explicit ContextLease(BackwardContext& cache):ctx(cache.busy?nested:cache) {ctx.busy=true;}
    ~ContextLease(){ctx.release();}
};
#ifndef CT_DISABLE_C3
// MIMO capture has process-global per-call state. Only one invocation may
// access that state. Other independent graphs execute their eager VJPs.
struct CaptureLease {
    inline static std::atomic_flag occupied=ATOMIC_FLAG_INIT;
    bool owner=!occupied.test_and_set(std::memory_order_acquire);
    ~CaptureLease(){
        if(owner){
            ct::c3::C3BackwardCapture::getInstance().clearCallScopedState();
            occupied.clear(std::memory_order_release);
        }
    }
};
#endif
}

GradBucket &GradBucket::getInstance() {
    static GradBucket instance;
    return instance;
}

ssize_t GradBucket::find(const std::shared_ptr<Node> &target) {
    auto it = std::find_if(_packs.begin(), _packs.end(), [target](const GradPack &pack) {
        return pack._targetNode == target;
    });
    if (it != _packs.end())
        return std::distance(_packs.begin(), it);
    return -1;
}

ssize_t GradBucket::find(const std::shared_ptr<Node> &target, int idx) {
    auto it = std::find_if(_packs.begin(), _packs.end(), [target, idx](const GradPack &pack) {
        return pack._targetNode == target && pack._idx == idx;
    });
    if (it != _packs.end())
        return std::distance(_packs.begin(), it);
    return -1;
}

void GradBucket::add(std::vector<GradPack>&& newPacks) {
    std::scoped_lock lock(_mtx);
    for (auto&& pack : newPacks) {
        // [Fix 2026-09-16] 丢弃目标节点为空的梯度包。
        //
        // DataCore::registerNode 对「不需要梯度」的输入会在 upStreamNodes 中填 nullptr，
        // 而 AddNode / MulNode 等节点仍会为**每一个**输入返回 GradPack，于是产生
        // _targetNode == nullptr 的包。旧实现在这里直接用 find(pack._targetNode) 归并
        // 同目标梯度，导致所有 nullptr 包被视作同一个节点：形状互不相同的梯度被
        // 相加（第 61 行），触发 Add_Kernel 的 shape 断言 —— 表现为 SIGABRT，
        // 现场报 "CPU-SIMD Add_Kernel: Tensor形状不兼容"。
        //
        // 这类包本就没有接收者（对应输入不参与求导），直接丢弃即可。
        // 主循环中收集 ready_nodes 的那处（同文件 backward() 内）已有 nullptr 判空，
        // 此处是唯一遗漏点。
        if (!pack._targetNode) {
            continue;
        }
        const ssize_t idx = find(pack._targetNode);
        if (idx != -1) {
            for (size_t i = 0; i < pack._grad.size(); ++i) {
                if (i < _packs[idx]._grad.size()) {
                    if (_packs[idx]._grad[i].numel() > 0) {
                        // 避免 MPS 异步写入完成前触发深拷贝导致梯度归零
                        Tensor add_result = _packs[idx]._grad[i] + pack._grad[i];
                        _packs[idx]._grad[i] = std::move(add_result);
                    } else {
                        _packs[idx]._grad[i] = std::move(pack._grad[i]);
                    }
                } else {
                    _packs[idx]._grad.push_back(std::move(pack._grad[i]));
                }
            }
        } else {
            pack._idx = -1;
            _packs.push_back(std::move(pack));
        }
    }
}

void GradBucket::remove(const std::shared_ptr<Node> &target) {
    std::scoped_lock lock(_mtx);
    const ssize_t idx = find(target);
    if (idx != -1)
        _packs.erase(_packs.begin() + idx);
}

bool GradBucket::tryGetGrad(const std::shared_ptr<Node> &target, std::vector<Tensor> &out_grads) {
    std::scoped_lock lock(_mtx);
    const ssize_t idx = find(target);
    if (idx != -1) {
        out_grads = std::move(_packs[idx]._grad);
        _packs.erase(_packs.begin() + idx);
        return true;
    }
    return false;
}

bool GradBucket::empty() {
    std::scoped_lock lock(_mtx);
    return _packs.empty();
}

void GradBucket::clear() {
    std::scoped_lock lock(_mtx);
    _packs.clear();
}

std::vector<Tensor> GradBucket::operator[](const std::shared_ptr<Node> &target) {
    std::scoped_lock lock(_mtx);
    ssize_t idx = find(target);
    if (idx != -1) {
        auto result = std::move(_packs[idx]._grad);
        _packs.erase(_packs.begin() + idx);
        return result;
    }
    CtorchError::error(ErrorPlatform::kAutoDiff, ErrorType::UNKNOWN,
                        "Trying to visit an nonexistential grad pack");
    return {};
}

std::shared_ptr<Node> ComputeCore::tryPopReadyNode() {
    std::scoped_lock lock(_mtx);
    if (_readyNodes.empty())
        return nullptr;
    auto node = std::move(_readyNodes.front());
    _readyNodes.pop();
    return node;
}

ComputeCore &ComputeCore::getInstance() {
    static ComputeCore instance;
    return instance;
}

void ComputeCore::addReadyNode(std::shared_ptr<Node> node) {
    std::scoped_lock lock(_mtx);
    _readyNodes.push(std::move(node));
    _cv.notify_one();
}

void ComputeCore::backward(std::shared_ptr<Node> root, bool retainGraph) {
    // [Fix 2026-09-17] 反向起点判空守卫。
    // 传 nullptr 是调用方错误，典型场景是对不需要梯度的张量调用
    // backward(t.getRelatedNode()) —— 此时 t 没有 autograd 节点（例如
    // concatNoGrad / sliceNoGrad / detach 之后未重新建图）。
    // 旧实现直接进入编排循环，在 bucket/weak_ptr::lock 处 SIGSEGV；
    // 改为抛出带语义的错误，避免以段错误形式暴露调用方缺陷。
    if (!root) {
        CtorchError::throwException(
            ErrorPlatform::kAutoDiff, ErrorType::TENSOR_STATE,
            "backward: 反向起点节点为空（该张量不需要梯度，或前向期间未参与建图）");
    }

    if (root->isCleared()) {
        CtorchError::throwException(
            ErrorPlatform::kAutoDiff, ErrorType::TENSOR_STATE,
            "Trying to backward through the graph a second time, but the saved intermediate values "
            "have already been freed. Specify retain_graph=True when calling backward for the first time.");
    }

    // DEBT-NEW-7 H2 修复:在 backward 期间标记 in_backward=true，
    // 调度器的 inAutogradScope guard 借此识别反向传播路径（其 matmul 输入
    // 通常 requires_grad=false,如 x.T @ grad），跳过 c3 单 kernel 注入。
    // RAII 模式：函数出口自动清除 flag，即使中途抛异常。
    // 注：ct::detail 命名空间仅在 C3 启用时可用(由 CtorchScheduler.h 提供)
#ifndef CT_DISABLE_C3
    bool prev_in_backward = ct::detail::g_in_backward();
    ct::detail::set_in_backward(true);
    struct FlagGuard {
        bool prev;
        ~FlagGuard() { ct::detail::set_in_backward(prev); }
    } guard{prev_in_backward};
#endif

    // [Fix §4.95 P2] EnableGrad 恢复改 RAII: 原异常路径下 thread_local 永久 false
    // (不再记录计算图); in_backward 已有 FlagGuard 同款模式
    struct EnableGradGuard {
        bool prev;
        ~EnableGradGuard() { AutoGrad::EnableGrad = prev; }
    } eg_guard{AutoGrad::EnableGrad};
    AutoGrad::EnableGrad = false;

    // [BW-SEG 2026-08-27] env C3_BW_SEG=1：量化 backward 编排各段，定位非 MIMO 的 ~36ms/epoch
    struct BwSeg {
        enum { POP=0, GET=1, NBWD=2, MIMO=3, DEC=4, ADD=5, PUSH=6, CLEAR=7, NUM=8 };
        static std::atomic<uint64_t>& N(int i){ static std::atomic<uint64_t> v[NUM]; return v[i]; }
        static std::atomic<uint64_t>& C(int i){ static std::atomic<uint64_t> v[NUM]; return v[i]; }
        static bool on(){ static bool e=[](){ auto* p = std::getenv("C3_BW_SEG"); return p && *p=='1'; }(); return e; }
    };
    struct BwSegGuard {
        int s; std::chrono::steady_clock::time_point t0; bool on_;
        BwSegGuard(int i): s(i), on_(BwSeg::on()) { if (on_) t0 = std::chrono::steady_clock::now(); }
        ~BwSegGuard(){
            if (!on_) return;
            uint64_t d = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count();
            BwSeg::N(s).fetch_add(d, std::memory_order_relaxed);
            BwSeg::C(s).fetch_add(1, std::memory_order_relaxed);
            static thread_local size_t acc = 0;
            if ((++acc) % 20 == 0) {
                const char* nm[8] = {"pop","get","nbwd","mimo","dec","add","push","clear"};
                fprintf(stderr, "[BW-SEG]");
                for (int i = 0; i < 8; ++i) {
                    uint64_t n = BwSeg::N(i).load(), c = BwSeg::C(i).load();
                    fprintf(stderr, " %s=%.2fms/%llu", nm[i], n*1e-3, (unsigned long long)c);
                }
                fprintf(stderr, "\n");
            }
        }
    };

    static thread_local BackwardContext cache;
    ContextLease lease(cache);
    auto& ctx=lease.ctx;
#ifndef CT_DISABLE_C3
    CaptureLease capture;
#endif
    static const bool reset=[]{
        auto* e=std::getenv("CT_DISABLE_ACTIVE_RESET");
        return !(e && std::string(e)=="1");
    }();
    ctx.prepare(root.get(),reset);
    ctx.slots[0].grads=ctx.scratch.take();

    const std::vector<size_t>& root_shape = root->getResultShape();
    auto root_result = root->getResult();
    DeviceType root_device = root_result ? root_result->device() : DeviceType::kCPU;
    
    if (root_shape.empty() || (root_shape.size() == 1 && root_shape[0] == 1)) {
        Tensor grad_tensor(1.0f, root_device);
        ctx.slots[0].grads.emplace_back(std::move(grad_tensor));
    } else {
        Tensor cpu_tensor(ShapeTag{}, root_shape, DType::kFloat, DeviceType::kCPU, false);
        float* p = cpu_tensor.data_write<float>();
        std::fill(p, p + cpu_tensor.numel(), 1.0f);
        Tensor grad_tensor = cpu_tensor.to(root_device);
        ctx.slots[0].grads.emplace_back(std::move(grad_tensor));
    }

    while (ctx.head<ctx.ready.size()) {
        auto& slot=ctx.slots[ctx.ready[ctx.head++]];
        Node* node=slot.key;
        auto grads=std::move(slot.grads);

        // ===== C3 backward fusion 接线 (5d follow-up 完成, 2026-08-11) =====
        // 尝试用 C3 JIT 编译的反向 kernel 计算梯度;未命中/形状不匹配/禁用时回退 eager。
        // 安全护栏: 仅当 ① grad 恰好 1 个(聚合梯度) ② 有输入 ③ 上游节点数==输入数
        // ④ C3 返回梯度数==输入数 且 每个梯度 shape 与对应输入 shape 一致, 才接受。
        // 任一不满足 → result 保持空 → 走 eager node->backward(grads)。
        std::vector<GradPack> result;
#ifndef CT_DISABLE_C3
        // Keep tiny CPU gradients on the existing node path. Explicit policy overrides win.
        static const bool smallFallback = !std::getenv("C3_BACKWARD_MIN_NUMEL") &&
            !std::getenv("C3_AUTO_REGION_OFF");
        if (capture.owner && grads.size() == 1 && !node->getInputs().empty() &&
            !(smallFallback && grads[0].device()==DeviceType::kCPU && grads[0].numel()<=1024)) {
            const auto& fwd_inputs = node->getInputs();
            const auto& upstream = node->getUpStreamNodes();
            if (upstream.size() == fwd_inputs.size()) {
                // 记录反向节点序列（累积频次触发反向融合异步编译）。
                // 内部仅登记 supportsNodeType 的 element-wise 节点；多输入节点安全跳过。
                // 必须在 tryExecuteBackward 之前调用，使序列频次在 execute 前已累计。
                if (fwd_inputs.size()==1 && ct::c3::C3BackwardCapture::supportsNodeType(typeid(*node).name()))
                    ct::c3::C3BackwardCapture::getInstance().recordBackwardNode(
                    typeid(*node).name(),
                    grads[0].sizes(),
                    fwd_inputs[0].sizes(),
                    fwd_inputs);
                std::optional<std::vector<Tensor>> c3_result_box;
            { BwSegGuard _g(BwSeg::MIMO);
              c3_result_box = ct::c3::C3BackwardCapture::getInstance().tryEngineBackward(
                    node, grads[0], fwd_inputs);
            }
            if (c3_result_box.has_value() && c3_result_box->size() == fwd_inputs.size()) {
                    bool shape_ok = true;
                    for (size_t i = 0; i < c3_result_box->size(); ++i) {
                        if (upstream[i] && (*c3_result_box)[i].sizes() != fwd_inputs[i].sizes()) {
                            shape_ok = false;
                            break;
                        }
                    }
                    if (shape_ok) {
                        ctx.scratch.pending.reserve(c3_result_box->size());
                        for (size_t i = 0; i < c3_result_box->size(); ++i) {
                            if (!upstream[i]) continue;
                            ctx.scratch.push(upstream[i],std::move((*c3_result_box)[i]),static_cast<int>(i));
                        }
#ifdef CT_DEBUG
                        std::cerr << "[DBG-C3BW-WIRE] node=" << typeid(*node).name()
                                  << " C3-HIT n_grads=" << c3_result_box->size() << std::endl;
                        std::cerr.flush();
#endif
                    }
#ifdef CT_DEBUG
                    else {
                        std::cerr << "[DBG-C3BW-WIRE] node=" << typeid(*node).name()
                                  << " C3-SHAPE-MISMATCH fallback eager" << std::endl;
                        std::cerr.flush();
                    }
#endif
                }
            }
        }
#endif
        if (ctx.scratch.pending.empty()) {
            { BwSegGuard _g(BwSeg::NBWD);
              // [BW-NBWD 2026-08-27] env C3_BW_SEG=1：按 node 类型分桶 eager backward 耗时
              if (BwSeg::on()) {
                  auto tm0 = std::chrono::steady_clock::now();
                  result = ct::autograd::detail::engineBackward(*node, grads, &ctx.scratch);
                  uint64_t d = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - tm0).count();
                  static thread_local std::unordered_map<std::string,uint64_t> nm, nc;
                  std::string key = typeid(*node).name();
                  nm[key] += d; nc[key]++;
                  static thread_local size_t acc = 0;
                  if ((++acc) % 20 == 0) {
                      fprintf(stderr, "[BW-NBWD]");
                      for (auto& kv : nm)
                          fprintf(stderr, " %s=%.2fms/%llu", kv.first.c_str(),
                                  kv.second*1e-3, (unsigned long long)nc[kv.first]);
                      fprintf(stderr, "\n");
                  }
              } else {
                  result = ct::autograd::detail::engineBackward(*node, grads, &ctx.scratch);
              }
            }
        }

        BwSegGuard timer(BwSeg::ADD);
        ctx.scratch.recycle(grads);
        for(auto& pack:ctx.scratch.pending) {
            ctx.add(pack);
            ctx.scratch.recycle(pack._grad);
        }
        ctx.scratch.pending.clear();
        for(auto& pack:result) ctx.add(pack);
    }

    {
        BwSegGuard timer(BwSeg::CLEAR);
        if (retainGraph) {
            for (auto& slot : ctx.slots) slot.key->restore();
        } else if (reset && ctx.ready.size() == ctx.slots.size()) {
            // Every reachable node ran. Each dependency entered the FIFO only
            // after all consumers emitted a gradient. Reverse order keeps every
            // unprocessed node reachable from root, even for shared branches.
            for (auto it = ctx.ready.rbegin(); it != ctx.ready.rend(); ++it) {
                Node* n = ctx.slots[*it].key;
                n->clearResultOwner();
                n->setCleared(true);
                auto result = n->_result.lock();
                n->_upStreamNodes.clear();
                n->_inputs.clear();
                if (result) result->detach_autograd();
            }
        } else {
            // Custom nodes may not propagate every edge. Keep the owning walk.
            std::unordered_set<Node*> cleared;
            root->clearGraph(root, cleared);
        }
    }
    if (!retainGraph) root.reset();

    // EnableGrad 由 eg_guard 析构恢复(RAII, §4.95 P2)

    // [Fix 2026-09-10 §4.95 P1-13] 非保留图模式下, 本轮计算图已被 clearRecursive 释放,
    // 此时 reset Arena 安全(运行节点析构器 + block offset 归零复用, 内存有界)。
    // 保留图模式下不 reset(图仍被引用, reset 会复用其节点内存 → UAF)。
    // 逃生开关 CT_ARENA_NO_RESET=1 可关闭(特殊场景: 外部持有 Arena 分配对象跨轮使用)。
    if (!retainGraph && std::getenv("CT_ARENA_NO_RESET") == nullptr) {
        Arena::getInstance().reset();
    }
}