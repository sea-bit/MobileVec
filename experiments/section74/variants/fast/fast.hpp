inline float quantize_query(const float *q, const float *mins, const float *scales, const float *inv,
                            uint8_t *z, uint32_t dim, bool clip) {
    uint32_t j = 0;
    float penalty = 0;
    const auto zero = vdupq_n_f32(0.f);
    const auto hi = vdupq_n_f32(255.f);
    const auto half = vdupq_n_f32(.5f);
    for (; j + 8 <= dim; j += 8) {
        auto quant4 = [&](uint32_t t) {
            auto x = vld1q_f32(q + t);
            auto lo = vld1q_f32(mins + t);
            auto delta = vsubq_f32(x, lo);
            auto a = vmulq_f32(delta, vld1q_f32(inv + t));
            if (clip) {
                auto top = vaddq_f32(lo, vmulq_f32(hi, vld1q_f32(scales + t)));
                auto p = vmaxq_f32(zero, vmaxq_f32(vnegq_f32(delta), vsubq_f32(x, top)));
                penalty += vgetq_lane_f32(p, 0);
                penalty += vgetq_lane_f32(p, 1);
                penalty += vgetq_lane_f32(p, 2);
                penalty += vgetq_lane_f32(p, 3);
            }
            auto clamped = vmaxq_f32(zero, vminq_f32(hi, a));
            return vmovn_u32(vcvtq_u32_f32(vaddq_f32(clamped, half)));
        };
        auto first = quant4(j);
        auto second = quant4(j + 4);
        vst1_u8(z + j, vmovn_u16(vcombine_u16(first, second)));
    }
    for (; j < dim; ++j) {
        float a = (q[j] - mins[j]) * inv[j];
        z[j] = uint8_t(std::max(0.f, std::min(255.f, a)) + .5f);
        if (clip)
            penalty += std::max(0.f, std::max(mins[j] - q[j], q[j] - (mins[j] + 255.f * scales[j])));
    }
    return penalty;
}

struct RowAcc {
    float32x4_t a{}, b{}, c{}, e{};
    __attribute__((always_inline)) void accumulate(uint8x16_t query, uint8x16_t row, float32x4_t s0,
                                                   float32x4_t s1, float32x4_t s2, float32x4_t s3) {

        auto lo = vabdl_u8(vget_low_u8(query), vget_low_u8(row));
        auto hi = vabdl_high_u8(query, row);
        a = vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), s0);
        b = vfmaq_f32(b, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))), s1);
        c = vfmaq_f32(c, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), s2);
        e = vfmaq_f32(e, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))), s3);
    }
    float sum() const { return vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, e))); }
};

template <unsigned D>
__attribute__((noinline)) void score_rows(const uint8_t *q, const uint8_t *code, const float *step,
                                          uint32_t row, uint32_t c, uint32_t n, float penalty,
                                          std::vector<Item> &scores) {
    uint32_t j = 0;
    for (; j + 4 <= n; j += 4, code += 4 * D) {
        RowAcc r0{}, r1{}, r2{}, r3{};
#pragma clang loop unroll(disable)
        for (unsigned t = 0; t + 16 <= D; t += 16) {
            auto query = vld1q_u8(q + t);
            auto a = vld1q_f32(step + t);
            auto b = vld1q_f32(step + t + 4);
            auto e = vld1q_f32(step + t + 8);
            auto f = vld1q_f32(step + t + 12);
            r0.accumulate(query, vld1q_u8(code + t), a, b, e, f);
            r1.accumulate(query, vld1q_u8(code + D + t), a, b, e, f);
            r2.accumulate(query, vld1q_u8(code + 2 * D + t), a, b, e, f);
            r3.accumulate(query, vld1q_u8(code + 3 * D + t), a, b, e, f);
        }
        float a0 = r0.sum(), a1 = r1.sum(), a2 = r2.sum(), a3 = r3.sum();
#pragma clang loop unroll(disable)
        for (unsigned t = D / 16 * 16; t < D; ++t) {
            a0 += std::abs(int(q[t]) - int(code[t])) * step[t];
            a1 += std::abs(int(q[t]) - int(code[t + D])) * step[t];
            a2 += std::abs(int(q[t]) - int(code[t + 2 * D])) * step[t];
            a3 += std::abs(int(q[t]) - int(code[t + 3 * D])) * step[t];
        }
        scores.push_back({row + j, c, a0 + penalty});
        scores.push_back({row + j + 1, c, a1 + penalty});
        scores.push_back({row + j + 2, c, a2 + penalty});
        scores.push_back({row + j + 3, c, a3 + penalty});
    }
    for (; j < n; ++j, code += D)
        scores.push_back({row + j, c, weighted_neon(q, code, step, D) + penalty});
}

template <typename Less>
void select_in_scan_order(const std::vector<Item> &pool, std::vector<Item> &scratch, size_t k, Less less) {
    const size_t n = pool.size();
    if (scratch.size() < n)
        scratch.resize(n);
    if (k == n) {
        std::copy(pool.begin(), pool.end(), scratch.begin());
        return;
    }
    size_t m = 0, rank = k;
    if (n >= 8192) {
        auto bin = [](float x) {
            uint32_t u;
            std::memcpy(&u, &x, sizeof(u));
            return (u >> 19) & 4095u;
        };
        uint32_t histogram[4096] = {};
        for (const auto &x : pool)
            ++histogram[bin(x.score)];
        uint32_t b = 0;
        while (rank >= histogram[b])
            rank -= histogram[b++];
        for (const auto &x : pool) {
            scratch[m] = x;
            m += bin(x.score) == b;
        }
    } else {
        std::copy(pool.begin(), pool.end(), scratch.begin());
        m = n;
    }
    std::nth_element(scratch.begin(), scratch.begin() + rank, scratch.begin() + m, less);
    const Item pivot = scratch[rank];
    size_t count = 0;
    for (const auto &x : pool) {
        scratch[count] = x;
        count += less(x, pivot);
    }
    require(count == k, "Exact threshold does not select the required number of rows");
}
