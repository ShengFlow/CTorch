#pragma once
#include <stdexcept>
#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <utility>
#include <vector>

namespace ctorch {
using ShapeView = std::span<const std::size_t>;

// Owning dimensions. Inline and remote modes are distinguished solely by rank.
template<std::size_t N>
class LayoutAxis {
    using Word = std::size_t;
    static_assert(N > 0);
    Word count_ = 0;
    union { Word local_[N]; Word* heap_; };
    void init(Word n, const Word* p) {
        if (n > N) heap_ = new Word[n];
        else local_[0] = 0;
        count_ = n;
        if (n) std::copy_n(p,n,data());
    }
    void take(LayoutAxis& x) noexcept {
        if (x.count_ > N) { heap_=x.heap_; count_=x.count_; }
        else init(x.count_,x.local_);
        x.count_=0;
        x.local_[0]=0;
    }
public:
    using value_type=Word;
    LayoutAxis() noexcept : local_{} {}
    explicit LayoutAxis(ShapeView s) { init(s.size(),s.data()); }
    LayoutAxis(std::initializer_list<Word> s) { init(s.size(),s.begin()); }
    LayoutAxis(const LayoutAxis& x) { init(x.size(),x.data()); }
    LayoutAxis(LayoutAxis&& x) noexcept { take(x); }
    ~LayoutAxis() { clear(); }
    LayoutAxis& operator=(LayoutAxis x) noexcept { clear(); take(x); return *this; }
    LayoutAxis& operator=(const std::vector<Word>& x) { return *this=LayoutAxis(ShapeView(x)); }
    LayoutAxis& operator=(std::initializer_list<Word> x) { return *this=LayoutAxis(x); }
    void clear() noexcept {
        if (count_ > N) delete[] heap_;
        count_=0;
        local_[0]=0;
    }
    void resize(Word n) {
        if (n==count_) return;
        LayoutAxis tmp;
        if (n>N) tmp.heap_=new Word[n]();
        tmp.count_=n;
        std::copy_n(data(),std::min(count_,n),tmp.data());
        *this=std::move(tmp);
    }
    Word size() const noexcept { return count_; }
    bool empty() const noexcept { return count_==0; }
    Word* data() noexcept { return count_>N?heap_:local_; }
    const Word* data() const noexcept { return count_>N?heap_:local_; }
    auto begin() noexcept { return data(); }
    auto end() noexcept { return data()+count_; }
    auto begin() const noexcept { return data(); }
    auto end() const noexcept { return data()+count_; }
    Word& operator[](Word i) noexcept { return data()[i]; }
    const Word& operator[](Word i) const noexcept { return data()[i]; }
    Word& back() noexcept { return data()[count_-1]; }
    const Word& back() const noexcept { return data()[count_-1]; }
    const Word& front() const noexcept { return data()[0]; }
    Word at(Word i) const { if(i>=count_) throw std::out_of_range("layout axis"); return data()[i]; }
    operator std::vector<Word>() const { return {begin(),end()}; }
    friend bool operator==(const LayoutAxis& a,const LayoutAxis& b) noexcept {
        return a.size()==b.size() && std::equal(a.begin(),a.end(),b.begin());
    }
    friend bool operator==(const LayoutAxis& a,const std::vector<Word>& b) noexcept {
        return a.size()==b.size() && std::equal(a.begin(),a.end(),b.begin());
    }
};
}
namespace ctorch { using TensorAxis = LayoutAxis<4>; }
