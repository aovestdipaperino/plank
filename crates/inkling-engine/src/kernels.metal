// inkling-engine's own Metal kernels, compiled into one library after
// flint-engine's NVFP4 source (kernels.rs). Every name starts with ik_ so
// nothing collides with flint's. Correct first, not tuned: one simdgroup per
// output row for the matvecs, one threadgroup per row for the row ops.

#include <metal_stdlib>
using namespace metal;

// A matvec over `tokens` input rows: y[t][r] = sum_c W[r][c] * x[t][c].
struct IkMv {
    uint k;          // columns (input width)
    uint n;          // rows (output width)
    uint row_bytes;  // bytes of one weight row
    uint x_stride;   // floats between input rows
    uint y_stride;   // floats between output rows
};

inline float ik_bf16(ushort h) {
    return as_type<float>(uint(h) << 16);
}

// Q8_0: blocks of 34 bytes, an f16 scale then 32 int8 quants.
kernel void ik_mv_q8_0(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant IkMv &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tg.x;
    if (row >= p.n) {
        return;
    }
    device const uchar *wr = w + (ulong)row * p.row_bytes;
    device const float *xr = x + (ulong)tg.y * p.x_stride;
    float acc = 0.0f;
    for (uint b = lane; b < p.k / 32; b += 32) {
        device const uchar *blk = wr + b * 34;
        const float d = float(*(device const half *)blk);
        device const char *q = (device const char *)(blk + 2);
        device const float *xb = xr + b * 32;
        float s = 0.0f;
        for (uint i = 0; i < 32; ++i) {
            s += float(q[i]) * xb[i];
        }
        acc += s * d;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[(ulong)tg.y * p.y_stride + row] = acc;
    }
}

kernel void ik_mv_bf16(
    device const ushort *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant IkMv &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tg.x;
    if (row >= p.n) {
        return;
    }
    device const ushort *wr = w + (ulong)row * p.k;
    device const float *xr = x + (ulong)tg.y * p.x_stride;
    float acc = 0.0f;
    for (uint i = lane; i < p.k; i += 32) {
        acc += ik_bf16(wr[i]) * xr[i];
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[(ulong)tg.y * p.y_stride + row] = acc;
    }
}

kernel void ik_mv_f32(
    device const float *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant IkMv &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tg.x;
    if (row >= p.n) {
        return;
    }
    device const float *wr = w + (ulong)row * p.k;
    device const float *xr = x + (ulong)tg.y * p.x_stride;
    float acc = 0.0f;
    for (uint i = lane; i < p.k; i += 32) {
        acc += wr[i] * xr[i];
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[(ulong)tg.y * p.y_stride + row] = acc;
    }
}
