#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>

typedef struct {
    void* device;
    void* queue;
    void* library;
    int   has_nax;
} MetalCtx;

static int probe_metal4_nax(id<MTLDevice> dev) {
    const char* no_nax = getenv("PLANK_INKLING_NO_NAX");
    if (no_nax && no_nax[0] && strcmp(no_nax, "0") != 0) return 0;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (![dev supportsFamily:MTLGPUFamilyMetal4]) return 0;
        const char* name = dev.name ? [dev.name UTF8String] : "";
        /* Enable Metal 4 TensorOps (NAX) only on hardware generations with
         * dedicated Neural Accelerators (Apple M5+, A19+); pre-M5 chips keep
         * their tuned simdgroup_multiply_accumulate kernels. */
        int has_hw_nax =
            strstr(name, "M5") != NULL ||
            strstr(name, "M6") != NULL ||
            strstr(name, "A19") != NULL ||
            strstr(name, "A20") != NULL;
        if (!has_hw_nax) return 0;
        const char* probe_src =
            "#include <metal_stdlib>\n"
            "#include <metal_tensor>\n"
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "using namespace metal;\n"
            "using namespace mpp::tensor_ops;\n"
            "kernel void inkling_nax_probe(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device float* C [[buffer(2)]]) {\n"
            "    threadgroup half sa[64*32]; threadgroup half sb[64*32]; threadgroup float sc[64*64];\n"
            "    auto tA = tensor(sa, dextents<int32_t, 2>(32, 64));\n"
            "    auto tB = tensor(sb, dextents<int32_t, 2>(32, 64));\n"
            "    matmul2d<matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;\n"
            "    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();\n"
            "    auto sA = tA.slice(0, 0); auto sB = tB.slice(0, 0);\n"
            "    mm.run(sA, sB, cT);\n"
            "    auto tC = tensor(sc, dextents<int32_t, 2>(64, 64));\n"
            "    auto sC = tC.slice(0, 0);\n"
            "    cT.store(sC);\n"
            "    if (A && B && C) C[0] = sc[0];\n"
            "}\n";
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:probe_src]
                                               options:[MTLCompileOptions new]
                                                 error:&err];
        if (!lib) return 0;
        id<MTLFunction> fn = [lib newFunctionWithName:@"inkling_nax_probe"];
        if (!fn) return 0;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        return pso ? 1 : 0;
    }
#endif
    return 0;
}

void* metal_ctx_create(const char* shader_src, size_t src_len, char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "No Metal device found");
            return NULL;
        }
        int has_nax = probe_metal4_nax(dev);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSString* src = [[NSString alloc] initWithBytes:shader_src length:src_len encoding:NSUTF8StringEncoding];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeFast;
        if (has_nax) {
            opts.preprocessorMacros = @{ @"INKLING_HAS_NAX": @1 };
        }
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            if (err_buf && err_cap) {
                snprintf(err_buf, err_cap, "Metal compile error: %s", err ? [[err localizedDescription] UTF8String] : "unknown");
            }
            return NULL;
        }
        MetalCtx* ctx = (MetalCtx*)calloc(1, sizeof(MetalCtx));
        ctx->device = (__bridge_retained void*)dev;
        ctx->queue = (__bridge_retained void*)q;
        ctx->library = (__bridge_retained void*)lib;
        ctx->has_nax = has_nax;
        return ctx;
    }
}

int metal_ctx_has_nax(void* p) {
    if (!p) return 0;
    MetalCtx* ctx = (MetalCtx*)p;
    return ctx->has_nax;
}

void metal_ctx_destroy(void* p) {
    if (!p) return;
    @autoreleasepool {
        MetalCtx* ctx = (MetalCtx*)p;
        if (ctx->library) CFRelease(ctx->library);
        if (ctx->queue) CFRelease(ctx->queue);
        if (ctx->device) CFRelease(ctx->device);
        free(ctx);
    }
}

uint64_t metal_recommended_max_working_set(void* p) {
    MetalCtx* ctx = (MetalCtx*)p;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
    return [dev recommendedMaxWorkingSetSize];
}

uint64_t metal_current_allocated_size(void* p) {
    MetalCtx* ctx = (MetalCtx*)p;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
    return [dev currentAllocatedSize];
}

void* metal_pipeline_create(void* p, const char* fn_name, char* err_buf, size_t err_cap) {
    @autoreleasepool {
        MetalCtx* ctx = (MetalCtx*)p;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLLibrary> lib = (__bridge id<MTLLibrary>)ctx->library;
        NSString* name = [NSString stringWithUTF8String:fn_name];
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "Metal function not found: %s", fn_name);
            return NULL;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "PSO error (%s): %s", fn_name, err ? [[err localizedDescription] UTF8String] : "unknown");
            return NULL;
        }
        return (__bridge_retained void*)pso;
    }
}

void metal_release(void* obj) {
    if (obj) CFRelease(obj);
}

void* metal_buffer_new_shared(void* p, size_t len) {
    @autoreleasepool {
        MetalCtx* ctx = (MetalCtx*)p;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLBuffer> buf = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
        return (__bridge_retained void*)buf;
    }
}

void* metal_buffer_new_private(void* p, size_t len) {
    @autoreleasepool {
        MetalCtx* ctx = (MetalCtx*)p;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLBuffer> buf = [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
        return (__bridge_retained void*)buf;
    }
}

void* metal_buffer_new_nocopy(void* p, void* ptr, size_t len) {
    @autoreleasepool {
        MetalCtx* ctx = (MetalCtx*)p;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:ptr length:len options:MTLResourceStorageModeShared deallocator:nil];
        return (__bridge_retained void*)buf;
    }
}

void* metal_buffer_contents(void* buf_ptr) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_ptr;
    return [buf contents];
}

void* metal_cmdbuf_create(void* p) {
    @autoreleasepool {
        MetalCtx* ctx = (MetalCtx*)p;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx->queue;
        id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
        return (__bridge_retained void*)cb;
    }
}

void* metal_encoder_create(void* cb_ptr) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        return (__bridge_retained void*)enc;
    }
}

void metal_encoder_set_pso(void* enc_ptr, void* pso_ptr) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_ptr;
    [enc setComputePipelineState:pso];
}

void metal_encoder_set_buffer(void* enc_ptr, void* buf_ptr, size_t offset, uint32_t index) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_ptr;
    [enc setBuffer:buf offset:offset atIndex:index];
}

void metal_encoder_set_bytes(void* enc_ptr, const void* data, size_t len, uint32_t index) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
    [enc setBytes:data length:len atIndex:index];
}

void metal_encoder_set_threadgroup_mem(void* enc_ptr, size_t len, uint32_t index) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
    [enc setThreadgroupMemoryLength:len atIndex:index];
}

void metal_encoder_dispatch_threadgroups(
    void* enc_ptr,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

void metal_encoder_dispatch_threads(
    void* enc_ptr,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
    [enc dispatchThreads:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

void metal_encoder_end(void* enc_ptr) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
        [enc endEncoding];
        CFRelease(enc_ptr);
    }
}

void metal_cmdbuf_commit_and_wait(void* cb_ptr, double* gpu_ms_out) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        [cb commit];
        [cb waitUntilCompleted];
        if (gpu_ms_out) {
            *gpu_ms_out = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        CFRelease(cb_ptr);
    }
}

void metal_cmdbuf_commit(void* cb_ptr) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        [cb commit];
    }
}

void metal_cmdbuf_wait(void* cb_ptr, double* gpu_ms_out) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        [cb waitUntilCompleted];
        if (gpu_ms_out) {
            *gpu_ms_out = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        CFRelease(cb_ptr);
    }
}
