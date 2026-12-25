#define main original_benchmark
#include "../../calculator/src/section73_payload.cpp"
#undef main
#include <iostream>
int main() {
    std::array<float, D> x{}, y{}, lo{}, step{};
    std::array<uint8_t, D> a{}, b{};
    for (uint32_t begin : {0u, D - 1u, D - 4u, D - 12u}) {
        x.fill(0);
        y.fill(0);
        step.fill(1);
        a.fill(0);
        b.fill(0);
        for (uint32_t j = begin; j < D; ++j) {
            x[j] = 5.f;
            y[j] = 7.f;
            a[j] = 5;
            b[j] = 7;
        }
        if (float_dist<true>(x.data(), y.data()) != 2 * (D - begin) ||
            float_dist<false>(x.data(), y.data()) != 4 * (D - begin) ||
            weighted(a.data(), b.data(), step.data()) != 2 * (D - begin) ||
            reconstruct_l2(x.data(), b.data(), lo.data(), step.data()) != 4 * (D - begin))
            return 1;
    }
    std::cout << "OK " << D << "d 4 kernels x 4 cases\n";
}
