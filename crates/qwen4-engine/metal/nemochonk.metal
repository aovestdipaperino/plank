// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

/* NemoChonk kernels (`metal::nemochonk`), appended after the Qwen4 sources in
 * the same library (see `build.rs`). Every kernel, function, struct and
 * constant here carries a `nemo_` / `kernel_nemo_` prefix so nothing collides
 * with the vendored kernels. */

struct nemo_copy_args {
    uint32_t n;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

/* The smoke kernel: dst[i] = src[i] for i < n, one thread per element. */
[[host_name("kernel_nemo_copy")]]
kernel void kernel_nemo_copy(
        constant nemo_copy_args &args,
        device const float *src,
        device float *dst,
        uint i [[thread_position_in_grid]]) {
    if (i < args.n) {
        dst[i] = src[i];
    }
}
