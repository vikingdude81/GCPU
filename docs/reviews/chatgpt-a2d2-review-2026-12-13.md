# ChatGPT review — A2-D2 results (sent 2026-12-13 ~03:04 PST, thread "Review A2 bug and benchmarks")

Input: D2.1 fold+1w PASS 15.01s; D2.2 separate+1w PASS 18.0s; D2.3 fold+2w FAIL (150.08s, turns=0, threshold=exactly 1 worker); D2.8 A2000 control PASS 6.01s. Stage-1 patch description (auto cap sm/5-1 in agentd_prepare). Questions: (1) why do 3 blocks/7 free SMs stall — candidates a/b/c + ptxas dump? (2) %smid + D2.4/D2.5 128-thread plan?

ChatGPT key content ("A2-D2: the compatibility workaround is confirmed"):

1. Register math: 254 regs x 256 threads = 65,024 regs = 99.22% of one Ampere SM register file (65,536). A2 with 5 resident blocks = 50% of GPU register capacity; A2000 = 19.2%. Caution: 5 free SMs "should theoretically permit ordinary finite CUDA kernels to run in waves — the 50% occupation alone does not completely explain a permanent deadlock."

2. SM-aware worker cap = "the compatibility workaround"; reducing resident register footprint = "the optimization"; explicit bounded scheduling = "the more fundamental solution". Proposed agentd_prepare auto formula (A2->1, A2000->4, 3060->4, 4070Ti->11, 5090->33 workers keeping <=20% footprint). Guard underflow for <5-SM devices; distinguish unset/auto/invalid/override.

3. Stream priorities on Ampere: medium usefulness — "cannot evict resident blocks". Green Contexts: "high experimental interest, requires integration work" — research branch, not production fix. __nanosleep reduces polling but "does not release registers or SM residency". Bounded kernel execution = highest long-term value, architectural change.

4. 128-thread blocks feasible per source review: worker has `__shared__ int sh[3*256+8]` (fixed size) but sbx_tok_gpu.cuh block-parallel encoder uses `const int B = blockDim.x` and ring publication uses blockDim.x — runtime-sized. Experiment A: keep __launch_bounds__(256), launch <<<1+nworkers, 128>>> + fold node kp.blockDim=dim3(128). Experiment B: __launch_bounds__(128,2)/(128,4). Do NOT force whole tool runtime to 64/128 regs — spilling risk. Split dispatcher into own __launch_bounds__(32) kernel.

5. Matrix D2.4a (2w/128/fold — "preserves the failing three-block grid configuration while halving its register demand") + D2.7 (2w/256 separate control) added. Interpretation table: 2x128 pass & 2x256 fail => per-block resource demand matters; 4x128 pass => reduced footprint restores pool; 2x128 still fails => worker count/graph topology dominates; 2x256 separate passes => folded graph scheduling major contributor.

6. Instrumentation: %smid diag fields (threadIdx.x==0 && D->diag -> D->diag->agd_smid[blockIdx.x]=read_smid() + threadfence_system), sched_last_smid + entry counter; MODEL_ENTER/MODEL_EXIT finite marker kernels around the selected child graph inside the conditional branch. Decision table: agd starts no sample entry -> graph root scheduling; sample enters no completion -> sampling grid; sched enters no exit -> sched internals/barriers; model enter no exit -> captured model graph; model exit no next sample -> conditional loop transition. Caveat: marker nodes change graph scheduling; keep uninstrumented reproducer. SM IDs are identifiers, not dense indices. Preserve the running Stage-1 build; bundle instrumentation + block-size knob into next compile.

7. A2-D3 synthetic residency reproducer (no Qwen/vLLM): configurable persistent kernel with near-agentd register pressure + finite sampling kernel + finite scheduler kernel + conditional WHILE graph + 1-6 resident blocks sweep at 128/256 threads + host-visible progress counters + bounded shutdown. If same 2-3 block transition occurs => minimal CUDA-level upstream bug report.

8. Stage-1 acceptance criteria (8): A2 auto -> shm offset 52 == 1; A2000 auto -> offset 52 == 4; both A2 cards functional regression with exact answers (second by GPU UUID); A2000 perf vs 6s pilot; explicit override preserved; 100 consecutive tasks no stalled lane; concurrent API+agent traffic both progress.

9. Cluster projection from pilots (extrapolated, not measured): A2000 ~40 tasks/min + 2x A2 ~16 each => ~72 tasks/min combined, +80% over A2000 alone. "Even before optimizing the resident kernel footprint, getting the A2 working with one worker is already useful."

Research framing: "GPU-resident service architectures can become constrained by execution liveness well before they exhaust either VRAM or aggregate SM resources." Remaining limitation: worker-count-dependent liveness failure established, precise hardware/library scheduling mechanism not yet.
