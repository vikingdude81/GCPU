// a2d3_dev.cu — device-only half of a2d3_repro, compiled to .cubin by X99's nvcc
// for cross-arch driver-API loading (Windows hosts via cuda-python, no MSVC).
// Build: nvcc -cubin -arch=sm_86 a2d3_dev.cu -o a2d3_sm86.cubin  (also sm_89, sm_120)
#include <cuda_runtime.h>

__device__ int g_iters = 0;
__device__ int g_stop  = 0;
__device__ int g_smlog[64];
__device__ int g_work[4096];

extern "C" __global__ void persistent256() {
  float a[128];
  #pragma unroll
  for (int i = 0; i < 128; i++) a[i] = threadIdx.x * 1.41421356f + i * 0.5f;
  if (threadIdx.x == 0) {
    unsigned smid; asm("mov.u32 %0, %%smid;" : "=r"(smid));
    g_smlog[blockIdx.x] = (int)smid;
  }
  volatile int spin = 0;
  while (g_stop == 0 && spin < 0x7fffffff) {
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 128; i++) s += a[i];
    // keep the 128 floats genuinely live in registers: asm barrier + atomic
    // sink so DCE/folding cannot drop them (REG:10 seen without this; we want
    // register-heavy ~ agd_kernel's 254 regs)
    #pragma unroll
    for (int i = 0; i < 128; i++) { asm volatile("" : "+f"(a[i]) : : ); a[i] = a[i] * 1.0000001f + s * 1e-7f; }
    if (threadIdx.x == 0 && (spin & 4095) == 0) atomicAdd(&g_work[0], (int)s);
    spin++;
    __nanosleep(200);
  }
}

extern "C" __global__ void persistent128() {
  float a[128];
  #pragma unroll
  for (int i = 0; i < 128; i++) a[i] = threadIdx.x * 1.41421356f + i * 0.5f;
  if (threadIdx.x == 0) {
    unsigned smid; asm("mov.u32 %0, %%smid;" : "=r"(smid));
    g_smlog[blockIdx.x] = (int)smid;
  }
  volatile int spin = 0;
  while (g_stop == 0 && spin < 0x7fffffff) {
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 128; i++) s += a[i];
    // keep the 128 floats genuinely live in registers: asm barrier + atomic
    // sink so DCE/folding cannot drop them (REG:10 seen without this; we want
    // register-heavy ~ agd_kernel's 254 regs)
    #pragma unroll
    for (int i = 0; i < 128; i++) { asm volatile("" : "+f"(a[i]) : : ); a[i] = a[i] * 1.0000001f + s * 1e-7f; }
    if (threadIdx.x == 0 && (spin & 4095) == 0) atomicAdd(&g_work[0], (int)s);
    spin++;
    __nanosleep(200);
  }
}

extern "C" __global__ void body1() { for (int i = threadIdx.x; i < 4096; i += blockDim.x) g_work[i] += 3; }
extern "C" __global__ void body2() { for (int i = threadIdx.x; i < 4096; i += blockDim.x) g_work[i] ^= (g_work[i] << 1); }
extern "C" __global__ void body3(cudaGraphConditionalHandle h) {
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) g_work[i] += g_work[i - 1 & 4095];
  if (threadIdx.x == 0) {
    atomicAdd(&g_iters, 1);
    cudaGraphSetConditional(h, g_stop == 0 ? 1 : 0);
  }
}
