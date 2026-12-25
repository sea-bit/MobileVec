from pathlib import Path
import tempfile
import subprocess

base = Path(__file__).resolve().parent
kernels = (base / "fast.hpp").read_text()
selector = kernels[kernels.index("template <typename Less>") :]
prefix = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <random>
#include <numeric>
#include <iostream>
using namespace std;
void require(bool ok,const char* msg) {if(!ok) throw runtime_error(msg);}
struct Item { uint32_t row,cluster; float score; };
"""
test = r"""
int main() {
    mt19937 random(7417300);
    vector<Item> pool, scratch;
    size_t tests=0;
    for (int mode=0;mode<4;mode++) for (auto n: {0u,1u,9u,10u,11u,49u,50u,51u,100u,8191u,8192u,8193u,9999u,65535u,455119u}) {
        vector<uint32_t> ids(n);
        iota(ids.begin(),ids.end(),0u);
        shuffle(ids.begin(),ids.end(),random);
        pool.clear();
        for (uint32_t j=0;j<n;j++) {
            float score=mode==0 ? 0.f : (mode==1 ? float(random()%16) :
              (mode==2 ? ldexp(float(random()%256),int(random()%240)-125) : 100.f+float(random()%100000)*1.e-6f));
            pool.push_back({j,0,score});
        }
        size_t k=min<size_t>(n,max<size_t>(10,(n+4)/5));
        auto less=[&](const Item& a,const Item& b) {
            return a.score!=b.score ? a.score<b.score : ids[a.row]<ids[b.row];
        };
        select_in_scan_order(pool,scratch,k,less);
        auto ref=pool;
        partial_sort(ref.begin(),ref.begin()+k,ref.end(),less);
        ref.resize(k);
        sort(ref.begin(),ref.end(),[](auto& x, auto& y){return x.row<y.row;});
        for (size_t i=0;i<k;++i) require(scratch[i].row==ref[i].row,"Selection or order mismatch");
        ++tests;
    }
    cout<<tests<<" selection cases passed"<<endl;
}
"""
with tempfile.TemporaryDirectory(dir=base) as tmp:
    exe = Path(tmp) / "verify_select"
    subprocess.run(
        ["g++", "-std=c++17", "-O3", "-x", "c++", "-", "-o", str(exe)],
        input=prefix + selector + test,
        text=True,
        check=True,
    )
    subprocess.run([str(exe)], check=True)
