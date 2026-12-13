// a2d4_dev.cu — A2-D4 CORRECTED device half of the liveness reproducer.
// Fixes the three P0 findings from the ChatGPT A2-D4 review
// (docs/reviews/chatgpt-a2d4-review-2026-12-13.md):
//   1. g_smlog bounds: sized 1024 + guarded writes (v1 wrote blockIdx.x into [64])
//   2. independent controls: g_release_persistent vs g_stop_graph (v1 shared g_stop)
//   3. single writers + disjoint buffers: 1-block bodies, only body3's leader
//      touches g_iters/g_remaining/the conditional handle; bodies use own slices
// Plus (review §4): deterministic iteration requirement + prologue/epilogue
// sentinels so "successful completion with zero body iterations" is directly
// observable, and persistent entry/exit counters (review §10).
//
// Build (device-only cubin, built on hub nvcc 13.2):
//   nvcc -cubin -arch=sm_86 a2d4_dev.cu -o a2d4_sm_86.cubin   (also sm_89, sm_120)
#include <cuda_runtime.h>
#include <cstdint>

#define MAX_PERSISTENT_BLOCKS 1024

__device__ int g_iters = 0;                    // completed WHILE iterations (single writer)
__device__ int g_remaining = 0;                // iterations still required (host-set)
__device__ int g_stop_graph = 0;               // host -> request WHILE exit
__device__ volatile uint32_t g_release_persistent = 0; // host -> persistent blocks exit
__device__ int g_prologue = 0;                 // graph prologue sentinel
__device__ int g_epilogue = 0;                 // graph epilogue sentinel
__device__ int g_persist_enter = 0;            // persistent blocks that started
__device__ int g_persist_exit  = 0;            // persistent blocks that exited
__device__ int g_smlog[MAX_PERSISTENT_BLOCKS]; // %smid per persistent block (guarded)

// Disjoint work slices (review §2 P0-3: no overlapping writers/readers)
__device__ int g_work_a[4096];
__device__ int g_work_b[4096];
__device__ int g_work_c[4096];

// ---- persistent register-heavy block (mirrors agd_kernel pressure) ----
extern "C" __global__ void persistent256() {
  float a[128];
  #pragma unroll
  for (int i = 0; i < 128; i++) a[i] = threadIdx.x * 1.41421356f + i * 0.5f;
  if (threadIdx.x == 0) {
    unsigned smid; asm("mov.u32 %0, %%smid;" : "=r"(smid));
    if (blockIdx.x < MAX_PERSISTENT_BLOCKS) g_smlog[blockIdx.x] = (int)smid;
    atomicAdd(&g_persist_enter, 1);
  }
  volatile int spin = 0;
  while (g_release_persistent == 0 && spin < 0x7fffffff) {
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 128; i++) s += a[i];
    // keep the 128 floats genuinely live in registers: asm barrier + atomic
    // sink so DCE/folding cannot drop them (we want register-heavy ~ agd_kernel)
    #pragma unroll
    for (int i = 0; i < 128; i++) { asm volatile("" : "+f"(a[i]) : : ); a[i] = a[i] * 1.0000001f + s * 1e-7f; }
    if (threadIdx.x == 0 && (spin & 4095) == 0) atomicAdd(&g_work_a[0], (int)s);
    spin++;
    __nanosleep(200);
  }
  if (threadIdx.x == 0) atomicAdd(&g_persist_exit, 1);
}

extern "C" __global__ void persistent128() {
  float a[128];
  #pragma unroll
  for (int i = 0; i < 128; i++) a[i] = threadIdx.x * 1.41421356f + i * 0.5f;
  if (threadIdx.x == 0) {
    unsigned smid; asm("mov.u32 %0, %%smid;" : "=r"(smid));
    if (blockIdx.x < MAX_PERSISTENT_BLOCKS) g_smlog[blockIdx.x] = (int)smid;
    atomicAdd(&g_persist_enter, 1);
  }
  volatile int spin = 0;
  while (g_release_persistent == 0 && spin < 0x7fffffff) {
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 128; i++) s += a[i];
    #pragma unroll
    for (int i = 0; i < 128; i++) { asm volatile("" : "+f"(a[i]) : : ); a[i] = a[i] * 1.0000001f + s * 1e-7f; }
    if (threadIdx.x == 0 && (spin & 4095) == 0) atomicAdd(&g_work_a[0], (int)s);
    spin++;
    __nanosleep(200);
  }
  if (threadIdx.x == 0) atomicAdd(&g_persist_exit, 1);
}

// ---- graph/stream body kernels: 1 block, disjoint buffers, deterministic ----
// (review §2: single iteration-counter writer, single conditional writer)
extern "C" __global__ void body1() {
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) g_work_a[i] += 3;
}
extern "C" __global__ void body2() {
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) g_work_b[i] ^= (g_work_b[i] << 1);
}
extern "C" __global__ void body3(cudaGraphConditionalHandle h) {
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) g_work_c[i] += (g_work_c[i] >> 1) + 1;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    atomicAdd(&g_iters, 1);
    int old = atomicSub(&g_remaining, 1);          // iterations left AFTER this one = old-1
    int cont = (g_stop_graph == 0 && old > 1) ? 1 : 0;
    cudaGraphSetConditional(h, cont);
  }
}

// same iteration accounting WITHOUT touching the conditional handle
// (used by the static-graph and plain-stream topology arms, review D3.4)
extern "C" __global__ void body3_plain() {
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) g_work_c[i] += (g_work_c[i] >> 1) + 1;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    atomicAdd(&g_iters, 1);
    atomicSub(&g_remaining, 1);
  }
}

// stack-heavy control for the LMEM arms (review §5): ~12 KB/thread local
extern "C" __global__ void body_heavy(cudaGraphConditionalHandle h) {
  volatile int buf[3000];                          // forces large stack frame
  for (int i = threadIdx.x; i < 3000; i += blockDim.x) buf[i] = i * 7;
  int acc = 0;
  for (int i = 0; i < 3000; i++) acc += buf[i];
  g_work_c[threadIdx.x & 4095] = acc;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    atomicAdd(&g_iters, 1);
    int old = atomicSub(&g_remaining, 1);
    int cont = (g_stop_graph == 0 && old > 1) ? 1 : 0;
    cudaGraphSetConditional(h, cont);
  }
}

// sentinels (review §4)
extern "C" __global__ void prologue() { if (threadIdx.x == 0) g_prologue = 1; }
extern "C" __global__ void epilogue() { if (threadIdx.x == 0) g_epilogue = 1; }
