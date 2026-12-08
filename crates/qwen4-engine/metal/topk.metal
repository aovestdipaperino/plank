// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

/* GPU top-K extraction over logits[0..n] (k <= 64).
 *
 * Pass 1 (finish == 0): ceil(n / 4096) threadgroups of 256 threads each load
 * up to 16 elements into registers, then extract the top `k` (logit, index)
 * pairs in registers with zero extra DRAM traffic and write them to
 * `partials[group * k .. (group + 1) * k]`.
 *
 * Pass 2 (finish == 1): 1 threadgroup of 256 threads reduces `partials[0..n]`
 * (where n = n_groups * k <= 4096) into `out[0..k]` in descending logit order
 * (ties broken by lowest index, matching `kernel_qwen4_argmax`). */

struct qwen4_topk_args {
    uint32_t n;
    uint32_t k;
    uint32_t finish;
    uint32_t pad;
};

[[host_name("kernel_qwen4_topk")]]
kernel void kernel_qwen4_topk(
        constant qwen4_topk_args &args,
        device const float *logits,
        device uint2 *partials,
        device uint2 *out_pairs,
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint begin = args.finish ? 0u : group * 4096u;
    const uint end = args.finish ? args.n : min(begin + 4096u, args.n);

    float vals[16];
    uint idxs[16];
    uint count = 0u;
    for (uint i = begin + tid; i < end && count < 16u; i += 256u) {
        const uint2 p = args.finish ? partials[i] : uint2(as_type<uint>(logits[i]), i);
        const bool is_nan = (p.x & 0x7fffffffu) > 0x7f800000u;
        vals[count] = is_nan ? -INFINITY : as_type<float>(p.x);
        idxs[count] = p.y;
        count++;
    }

    threadgroup float scores[8];
    threadgroup uint indices[8];
    threadgroup uint win_idx;

    for (uint r = 0u; r < args.k; r++) {
        float best = -INFINITY;
        uint index = 0xffffffffu;
        uint best_slot = 16u;
        for (uint s = 0u; s < count; s++) {
            const float v = vals[s];
            const uint ix = idxs[s];
            if (v > best || (v == best && ix < index)) {
                best = v;
                index = ix;
                best_slot = s;
            }
        }
        float top = simd_max(best);
        uint winner = simd_min(best == top ? index : 0xffffffffu);
        if (!lane) {
            scores[sg] = top;
            indices[sg] = winner;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!sg) {
            float gbest = lane < 8u ? scores[lane] : -INFINITY;
            uint gidx = lane < 8u ? indices[lane] : 0xffffffffu;
            float gtop = simd_max(gbest);
            uint gwin = simd_min(gbest == gtop ? gidx : 0xffffffffu);
            if (!lane) {
                win_idx = gwin;
                const uint2 pair = uint2(as_type<uint>(gtop), gwin);
                if (args.finish) {
                    out_pairs[r] = pair;
                } else {
                    partials[group * args.k + r] = pair;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (best_slot < 16u && index == win_idx) {
            vals[best_slot] = -INFINITY;
        }
    }
}
