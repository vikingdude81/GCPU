# ChatGPT external review — A2-D1 results (2026-12-13)

Thread: https://chatgpt.com/c/6b1e6af9-0f58-83e8-be1a-5077b7274e1c
Input to reviewer: A2-D1 stats — FOLD: engine iters=0/heartbeat=0 while agentd heartbeat 32.9M; SEPARATE: 753k idle iters, admits agent encode (prefill 1024 tok, mixed_steps=1), then freezes at first decode (decode_steps=0, iters pinned, agentd encode_cycles=0); control A2000 folded 4/4 tasks in 6.0s; plain ABI smoke on A2 (no agentd) 4/4; doorbell microbench PASS both A2s; agd_kernel <<<1+4,256>>> __launch_bounds__(256) 254 regs/thread; zero cooperative launches.

---

## A2-D1 review: GCPU has a resident-kernel forward-progress problem

These are excellent discriminating results. You have isolated the failure to the interaction between the inference engine and the resident agent runtime, rather than model compatibility, GPU enumeration, or basic PCIe doorbell communication.

| Configuration | Result | Implication |
|---|---|---|
| A2, folded | Engine iterations = 0 | Engine graph makes no observable progress |
| A2, separate | Prefill succeeds, first decode stalls | Failure occurs during active inference |
| A2, engine only | 4/4 requests complete | Native inference works on GA107 |
| A2, doorbell microbenchmark | Pass | Basic mapped-memory communication works |
| A2000, folded | Four agents complete in 6 seconds | Architecture works with greater GPU resources |

The leading mechanism is now resident-kernel scheduling and resource contention. The register footprint provides strong supporting evidence, although it does not yet establish the exact CUDA scheduling mechanism responsible for each failure.

I would no longer spend substantial time investigating PCIe enumeration, L2 cache capacity, or rebuilding the core for sm_86 as primary fixes.

### 1. The register allocation is the major discovery

NVIDIA Ampere provides 65,536 32-bit registers per SM. With agentd consuming 254 registers per thread and launching 256 threads per block: 254 x 256 = 65,024 — 99.22% of an entire SM register file, before hardware allocation rounding. Actual allocated registers can consume the full file. Even though the dispatcher executes useful work on only one thread, its block is launched as part of the same register-heavy kernel.

Current resident agentd footprint: five register-saturating blocks (one dispatcher + four workers).
- A2 (10 SMs): 50% occupied — 5 SMs by agentd, 5 remaining.
- A2000 (26 SMs): 19.2% occupied — 5 SMs, 21 remaining.

One caution: five remaining SMs should theoretically permit ordinary finite CUDA kernels to run in waves. The 50% occupation alone does not completely explain a permanent deadlock. The separate-stream failure at the first decode step makes it worth checking whether the captured decode graph contains a kernel with stronger residency assumptions, an internal synchronization dependency, or a graph scheduling constraint. Zero cooperative launches in your own source does not exclude these possibilities inside the captured vLLM, attention, GEMM, or other library kernels.

### 2. SM-aware placement: the immediate fix

Introduce a resident execution budget, separate from agent concurrency. You do not need four persistent worker blocks to maintain four active agents — an agent waiting for inference does not need to monopolize a worker block throughout the wait. Initial policy: reserve ~80% of SMs for inference.

| GPU | SMs | Workers | Dispatcher | Worst-case agentd SM footprint |
|---|---|---|---|---|
| A2 | 10 | 1 | 1 | 20% |
| A2000 | 26 | 4 | 1 | 19.2% |
| RTX 3060 | 28 | 4 | 1 | 17.9% |
| RTX 4070 Ti | 60 | 11 | 1 | 20% |
| RTX 5090 | 170 | 33 | 1 | 20% |

These are resource ceilings, not production worker counts for every workload; also cap by agent slots and measured demand.

Proposed implementation in agentd_prepare() (agentd.cu lines 1200-1208 cap workers by AGD_MAX_WORKERS and max_agents, but not device size):

```cpp
int device; cudaDeviceProp prop{};
cudaGetDevice(&device); cudaGetDeviceProperties(&prop, device);
const uint32_t sm_count = prop.multiProcessorCount;
const uint32_t resident_budget = sm_count / 5;   // reserve 80% for inference
if (resident_budget < 2) return -1;              // reject or nonpersistent mode
const uint32_t worker_cap = resident_budget - 1; // dispatcher included
nworkers = std::min(nworkers, worker_cap);
nworkers = std::min(nworkers, max_agents);
```

Expose: `AGENTD_WORKERS=auto`, `AGENTD_SM_BUDGET_PERCENT=20`, `AGENTD_BLOCK_THREADS=128` (new options, not implemented today). The 20% budget is a starting heuristic; it does not reserve physical SMs, and optional persistent Python/C runtime blocks must be included in the total budget.

### 3. Can stream priorities solve this on Ampere?

They can influence scheduling but cannot guarantee progress or evict already-resident persistent blocks. Stream priorities are documented as scheduling hints. Test anyway:
- Separate-stream: engine stream at greatest priority, agentd stream at least (cudaStreamCreateWithPriority).
- Folded graph: cudaGraphInstantiateFlagUseNodePriority (CUDA 12.8) — per-node priorities; lower for agentd node, higher for inference nodes. Still a preference, not correctness.

Other mechanisms: cooperative launch (low usefulness here), `__nanosleep()` (reduces polling but sleeping is not yielding — a sleeping block still holds its registers), CUDA Green Contexts (high experimental interest, integration work), bounded kernel execution (highest long-term value, architectural change).

### 4. CUDA Green Contexts could be very interesting for GCPU

Driver API spatial partitioning since CUDA 12.4 — available on the 12.8 toolchain: cuDeviceGetDevResource / cuDevSmResourceSplitByCount / cuDevResourceGenerateDesc / cuGreenCtxCreate / cuGreenCtxStreamCreate. Ampere partition minimum 4 SMs (multiples of 2); experimental finer via CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING. Concept: 4+6 SM split on the A2 (control plane vs compute plane). Caveat in NVIDIA docs: even disjoint SM partitions do not guarantee concurrent forward progress. Treat as research branch; validate graph compatibility, memory sharing, partition availability, progress on the actual A2 driver.

### 5. Should agentd use 128-thread blocks? Yes — alongside the worker cap; also split the dispatcher.

| Config | Regs/block | Register-limited blocks/SM |
|---|---|---|
| 256 thr x 254 reg | 65,024 | 1 |
| 128 thr x 254 reg | 32,512 | 2 |
| 256 thr x 128 reg | 32,768 | 2 |
| 128 thr x 128 reg | 16,384 | 4 |
| 32 thr x 254 reg | 8,128 | 8 |

Source-level finding: 128 threads appear feasible. Worker declares `__shared__ int sh[3*256+8]`, but sbx_tok_gpu.cuh implements block-parallel encoding with `B = blockDim.x` (scratch proportional to blockDim.x); request-ring publication also uses runtime block dimension. All transitive tool functions and reductions still require correctness testing.

- Experiment A: keep `__launch_bounds__(256)` but launch `agd_kernel<<<1+nworkers, 128>>>` and set graph node `kp.blockDim = dim3(128)` — cleanest, changes runtime footprint without new compiler constraint.
- Experiment B: `__launch_bounds__(128, 2)` and `__launch_bounds__(128, 4)` variants — may spill; measure compiler output and tool performance before committing to a register cap. Do not force the whole tool runtime to 64/128 regs/thread blindly — deep shell/interpreter/tool paths could spill away the benefit.

### 6. Split the dispatcher into its own lightweight kernel (possibly the best low-level optimization)

Dispatcher needs one active thread but inherits the combined kernel's resource allocation. Refactor:
```cpp
__global__ void __launch_bounds__(32)  agd_dispatch_kernel(Agd *D) { if (threadIdx.x==0) agd_dispatch(D); }
__global__ void __launch_bounds__(128,2) agd_worker_kernel(Agd *D) { agd_worker(D); }
agd_dispatch_kernel<<<1,32,0,dispatch_stream>>>(D);
agd_worker_kernel<<<nworkers,128,0,worker_stream>>>(D);
```
Schematic: worker indexing currently starts at blockIdx 1 and shutdown uses a shared D->exited counter — both need adjustment, with worker monitoring, deadlines, graph construction.

### 7. Next experiment matrix — A2-D2 (keep four agent slots)

| Test | Workers | Threads | Mode | Purpose |
|---|---|---|---|---|
| D2.1 | 1 | 256 | Folded | Minimal configuration fix |
| D2.2 | 1 | 256 | Separate | Scheduling isolation |
| D2.3 | 2 | 256 | Folded | Find residency threshold |
| D2.4 | 4 | 128 | Folded | Reduce block footprint |
| D2.5 | 4 | 128 | Separate | Isolate graph scheduling |
| D2.6 | 4 | 128 | Separate, prioritized | Test scheduling preference |
| D2.7 | 4 | 128 | Split dispatcher | Test structural improvement |
| D2.8 | 4 | 256 | A2000 folded | Regression control |

If AGENTD_WORKERS=1 passes: first confirmed operational workaround. If four 128-thread workers also pass: strong additional evidence register residency contributes. If neither passes: stop tuning worker counts, identify the exact decode graph node where execution stalls.

Instrument actual SM placement (device-side):
```cpp
__device__ __forceinline__ unsigned current_smid() { unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
```
Record SM id per persistent block at entry; markers around decode child-graph execution. Distinguishes: scheduler never launched / launched but blocked / decode graph selected but not executed / started but not finished.

### 8. The proper upstream fix: three stages
1. Device-aware residency budget (immediate): cap workers by SM count, include tool kernels, config overrides, liveness checks.
2. Lightweight agent runtime: 128-thread workers, split dispatcher, measure register pressure.
3. Explicit forward-progress architecture (long-term portability): convert persistent services into bounded execution quanta scheduled through explicit graph dependencies instead of indefinite concurrent kernel execution. Requires converting blocking request submissions and tool waits into resumable state machines; retains GPU-resident orchestration without CPU launching every step.

### 9. What this means for GCPU research
Two distinct forms of accelerator capacity: memory capacity (model+KV+runtime fit) vs **execution residency capacity** (can the card simultaneously host the resident services needed for progress?). The A2 has more VRAM than the A2000 yet cannot run the same resident architecture reliably — VRAM alone is insufficient for sizing GPU-native agent systems. Add a benchmark metric: resident control-plane resource overhead (allocated registers, persistent blocks, shared memory, SM footprint, idle power, resulting inference-throughput reduction).

Preferred commit sequence: fix: cap resident agentd workers by SM budget; feat: configurable agentd block dimensions; perf: separate dispatcher and worker kernels; feat: instrument resident SM placement and graph progress; test: GA107 resident scheduling regression suite; research: bounded GPU-resident service scheduling.

Remaining uncertainty: whether folded and separate failures share the exact same internal scheduling mechanism. Reviewer reviewed pinned source + CUDA docs but did not execute changes on our hardware. Worker-count test + decode-node instrumentation should narrow it.
