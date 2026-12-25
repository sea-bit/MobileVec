#pragma once
#include <cstdint>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace mobilevec {
inline float weighted(const uint8_t *diff, const float *scale, uint32_t d) {
    uint32_t j = 0;
    float result = 0;
#if defined(__aarch64__)
    float32x4_t a{}, b{}, c{}, e{};
    for (; j + 16 <= d; j += 16) {
        auto v = vld1q_u8(diff + j);
        auto l = vmovl_u8(vget_low_u8(v)), h = vmovl_u8(vget_high_u8(v));
        a = vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_low_u16(l))), vld1q_f32(scale + j));
        b = vfmaq_f32(b, vcvtq_f32_u32(vmovl_u16(vget_high_u16(l))), vld1q_f32(scale + j + 4));
        c = vfmaq_f32(c, vcvtq_f32_u32(vmovl_u16(vget_low_u16(h))), vld1q_f32(scale + j + 8));
        e = vfmaq_f32(e, vcvtq_f32_u32(vmovl_u16(vget_high_u16(h))), vld1q_f32(scale + j + 12));
    }
    result = vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, e)));
#else
#pragma omp simd reduction(+ : result)
#endif
    for (uint32_t t = j; t < d; ++t)
        result += diff[t] * scale[t];
    return result;
}

inline float fine_l2(const float *q, const uint8_t *code, const float *mins, const float *scale,
                     uint32_t d) {
    uint32_t j = 0;
    float result = 0;
#if defined(__aarch64__)
    float32x4_t accum[4]{};
    for (; j + 16 <= d; j += 16) {
        auto v = vld1q_u8(code + j);
        auto l = vmovl_u8(vget_low_u8(v)), h = vmovl_u8(vget_high_u8(v));
        auto eval = [&](uint32_t idx, uint16x4_t x) {
            auto off = j + 4 * idx;
            auto val =
                vfmaq_f32(vld1q_f32(mins + off), vld1q_f32(scale + off), vcvtq_f32_u32(vmovl_u16(x)));
            auto diff = vsubq_f32(vld1q_f32(q + off), val);
            accum[idx] = vfmaq_f32(accum[idx], diff, diff);
        };
        eval(0, vget_low_u16(l));
        eval(1, vget_high_u16(l));
        eval(2, vget_low_u16(h));
        eval(3, vget_high_u16(h));
    }
    result = vaddvq_f32(vaddq_f32(vaddq_f32(accum[0], accum[1]), vaddq_f32(accum[2], accum[3])));
#else
#pragma omp simd reduction(+ : result)
#endif
    for (uint32_t t = j; t < d; ++t) {
        float delta = q[t] - (mins[t] + scale[t] * code[t]);
        result += delta * delta;
    }
    return result;
}

}
