// a2d3_repro.cu — synthetic GPU liveness reproducer, model-free.
// Purpose: reproduce the GCPU A2 (GA107) "3 persistent register-heavy blocks
// stall the resident inference graph" effect without Qwen/tokenizer/agentd,
// and test REVERSIBILITY (ChatGPT A2-D3 control): after a stall, signal the
// persistent blocks to exit and see whether the graph resumes.
//
// Build:  nvcc -arch=sm_86 -O2 a2d3_repro.cu -o a2d3_repro
// Run:    ./a2d3_repro <nblocks> <nthreads 128|256> [stack_bytes]
//         e.g. ./a2d3_repro 2 256   (expect: progress)
//               ./a2d3_repro 3 256   (expect: stall on GA107 if effect reproduces)
//
// Observation channel: the loop body increments g_iters; host polls it via
// cudaMemcpyFromSymbolAsync on a separate non-blocking stream (SDMA path, no
// SM needed). Persistent blocks log %smid into g_smlog. After the stall
// window the host sets g_stop=1; if iterations resume, the dependency is a
// reversible scheduling/resource one; if not, suspect executor state.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t _e=(x); if(_e!=cudaSuccess){ \
  fprintf(stderr,"CUDA error %s at %s:%d\n",cudaGetErrorString(_e),__FILE__,__LINE__); \
  exit(1);} } while(0)

__device__ int g_iters = 0;        // graph loop progress
__device__ int g_stop  = 0;        // host-set release flag
__device__ int g_smlog[64];        // %smid of each persistent block
__device__ int g_work[4096];       // scratch for body kernels

// ---- persistent register-heavy block (mirrors agd_kernel pressure) ----
template <int THREADS>
__global__ void persistent_kernel() {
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
    #pragma unroll
    for (int i = 0; i < 128; i++) a[i] = a[i] * 1.0000001f + s * 1e-7f;
    spin++;
    __nanosleep(200);   // reduce poll pressure; does NOT release regs
  }
}

// ---- graph body: three finite kernels (model-ish prefill/decode steps) ----
__global__ void body1() { for (int i = threadIdx.x; i < 4096; i += blockDim.x) g_work[i] += 3; }
__global__ void body2() { for (int i = threadIdx.x; i < 4096; i += blockDim.x) g_work[i] ^= (g_work[i] << 1); }
extern "C" __global__ void body3(cudaGraphConditionalHandle h) {
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) g_work[i] += g_work[i - 1 & 4095];
  if (threadIdx.x == 0) {
    atomicAdd(&g_iters, 1);
    cudaGraphSetConditional(h, g_stop == 0 ? 1 : 0);  // WHILE condition lives here
  }
}

static void dump_regs() {
  cudaFuncAttributes fa;
  CK(cudaFuncGetAttributes(&fa, persistent_kernel<256>));
  printf("persistent<256> regs=%d shared=%zu\n", fa.numRegs, fa.sharedSizeBytes);
  CK(cudaFuncGetAttributes(&fa, persistent_kernel<128>));
  printf("persistent<128> regs=%d shared=%zu\n", fa.numRegs, fa.sharedSizeBytes);
  CK(cudaFuncGetAttributes(&fa, body3));
  printf("body3 regs=%d\n", fa.numRegs);
}

int main(int argc, char **argv) {
  int nblocks  = argc > 1 ? atoi(argv[1]) : 3;
  int nthreads = argc > 2 ? atoi(argv[2]) : 256;
  int watchdog_s = argc > 3 ? atoi(argv[3]) : 15;   // stall window
  if (nblocks < 0 || nblocks > 64) { fprintf(stderr, "nblocks 0..64\n"); return 2; }

  CK(cudaSetDevice(0));
  int smcount = 0, clk = 0;
  CK(cudaDeviceGetAttribute(&smcount, cudaDevAttrMultiProcessorCount, 0));
  CK(cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0));
  printf("device SMs=%d clock=%dkHz nblocks=%d nthreads=%d window=%ds\n",
         smcount, clk / 1000, nblocks, nthreads, watchdog_s);
  dump_regs();

  // ---- build conditional-FOREVER graph: WHILE(g_stop==0){body1;body2;body3(h)} ----
  cudaGraph_t g; CK(cudaGraphCreate(&g, 0));
  cudaGraphConditionalHandle h;
  CK(cudaGraphConditionalHandleCreate(&h, g, 1, cudaGraphCondAssignDefault));
  cudaGraphNode_t cond;
  cudaGraphNodeParams np{};
  np.type = cudaGraphNodeTypeConditional;
  np.conditional.handle = h;
  np.conditional.type = cudaGraphCondTypeWhile;
  np.conditional.size = 1;
  cudaGraph_t bodyOut[1] = {nullptr};
  np.conditional.phGraph_out = bodyOut;
  CK(cudaGraphAddNode(&cond, g, nullptr, 0, &np));

  cudaGraph_t child = bodyOut[0];   // CUDA-created body graph of the WHILE node
  if (!child) { fprintf(stderr, "no body graph returned\n"); return 3; }
  cudaKernelNodeParams p1{}, p2{}, p3{};
  void *k1 = (void*)body1, *k2 = (void*)body2, *k3 = (void*)body3;
  void *args3[1] = { &h };
  p1.func = k1; p1.gridDim = dim3(16); p1.blockDim = dim3(256);
  p2.func = k2; p2.gridDim = dim3(16); p2.blockDim = dim3(256);
  p3.func = k3; p3.gridDim = dim3(16); p3.blockDim = dim3(256); p3.kernelParams = args3;
  cudaGraphNode_t n1, n2, n3;
  CK(cudaGraphAddKernelNode(&n1, child, nullptr, 0, &p1));
  CK(cudaGraphAddKernelNode(&n2, child, &n1, 1, &p2));
  CK(cudaGraphAddKernelNode(&n3, child, &n2, 1, &p3));

  cudaGraphExec_t ge; CK(cudaGraphInstantiate(&ge, g, 0));

  // ---- launch persistent blocks (same context, separate stream) ----
  cudaStream_t pstream; CK(cudaStreamCreate(&pstream));
  if (nblocks > 0) {
    if (nthreads == 256) persistent_kernel<256><<<nblocks, 256, 0, pstream>>>();
    else                 persistent_kernel<128><<<nblocks, 128, 0, pstream>>>();
    CK(cudaGetLastError());
  }

  cudaStream_t gstream; CK(cudaStreamCreate(&gstream));
  CK(cudaGraphLaunch(ge, gstream));

  // ---- poll progress on an SDMA-only channel ----
  cudaStream_t poll; CK(cudaStreamCreateWithFlags(&poll, cudaStreamNonBlocking));
  int last = -1, stalls = 0;
  for (int t = 0; t < watchdog_s; t++) {
    sleep(1);
    int it = 0;
    CK(cudaMemcpyFromSymbolAsync(&it, g_iters, sizeof(int), 0, cudaMemcpyDeviceToHost, poll));
    CK(cudaStreamSynchronize(poll));
    printf("t=%2ds iters=%d %s\n", t, it, it == last ? "(FLAT)" : "");
    if (it == last) stalls++; else stalls = 0;
    last = it;
    if (stalls >= 3) break;
  }
  int before_release = last;

  // ---- reversible-release control ----
  int one = 1;
  CK(cudaMemcpyToSymbol(g_stop, &one, sizeof(int)));
  printf("release: g_stop=1 set; watching for recovery...\n");
  int recovered = 0;
  for (int t = 0; t < 10; t++) {
    sleep(1);
    int it = 0;
    CK(cudaMemcpyFromSymbolAsync(&it, g_iters, sizeof(int), 0, cudaMemcpyDeviceToHost, poll));
    CK(cudaStreamSynchronize(poll));
    printf("post t=%2ds iters=%d\n", t, it);
    if (it > before_release) { recovered = 1; break; }
  }

  CK(cudaStreamSynchronize(pstream));   // let persistent blocks exit
  int smlog[64] = {0};
  CK(cudaMemcpyFromSymbol(smlog, g_smlog, sizeof(smlog)));
  printf("persistent block smids:");
  for (int i = 0; i < nblocks; i++) printf(" %d", smlog[i]);
  printf("\nVERDICT: %s\n",
         stalls == 0 ? "PROGRESS (no stall)"
         : recovered ? "STALL_THEN_RECOVERED (reversible scheduling dependency)"
                     : "STALL_PERMANENT (suspect executor state / async failure)");
  return 0;
}
