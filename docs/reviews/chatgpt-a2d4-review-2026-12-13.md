# ChatGPT review — A2-D4 next-steps round (2026-12-13)

Reviewer lane: ChatGPT web (Dot acct, BrowserOS neo), continued in the A2-D3 thread
https://chatgpt.com/c/6b1e6af9-0f58-83e8-be1a-5077b7274e1c
Input posted: state delta since A2-D3 (auto-cap live, Stage-1 5/8 scorecard, cross-arch reproducer matrix, 6 regressions fixed, multi-engine A2 lane-pump bug) + my ranked next-steps list + critique questions.

---

## Review verbatim

GCPU next steps — mechanism isolation and research validation

The synthetic A2-D3 results change my prioritization substantially. You now have a model-independent reproducer exhibiting different forward-progress behavior across GPU architectures and driver environments. That is potentially more significant than the original A2 compatibility problem.

I would separate this into three research tracks:

Production reliability: Stage-1 acceptance, agent correctness, multi-engine deployment.

CUDA execution research: Conditional graph liveness, persistent kernel residency, LMEM, driver dependence.

Performance research: GPU-native agent throughput, efficiency and heterogeneous cluster scaling.

Keeping these tracks separate prevents a model-generated tool loop or a frontend regression from contaminating the CUDA scheduling findings.

### 1. Revised priority ranking

1. Validate the Blackwell silent zero-iteration result — mechanism signal: Exceptional — cost: Very low
2. Synthetic graph topology isolation — Exceptional — Low
3. LMEM stack-limit sweep on the synthetic reproducer — High — Low
4. Close Stage-1 override and concurrent-traffic tests — Moderate — Low
5. Diagnose the two looping agents — High for production — Low
6. Same-GPU driver/toolkit isolation — High — Moderate
7. Multi-engine A2 lane-pump isolation — Moderate-high — Moderate
8. 100-task soak — Low for mechanism; high for reliability — Moderate

I would start drafting the Stage-3 research document now, while explicitly leaving the conclusions provisional.

The biggest change from your ranking is that I would prioritize the synthetic reproducer over completing the entire production acceptance matrix. You have already removed the most expensive experimental dependencies: Qwen, vLLM, tokenizer tables, KV allocation and agentd's lengthy compilation cycle. That is where you can obtain the most useful evidence per GPU-hour.

### 2. Critical finding from reviewing the newly committed reproducer

I pulled the latest roadmap commit 7feec03, the cross-platform experiment commit b994348, and the actual reproducer sources.

There is a serious experimental validity issue that needs fixing before the Blackwell result can support the Stage-3 claim.

**P0 — Out-of-bounds writes in the Blackwell experiments.** In experiments/a2d3_dev.cu, the SM placement buffer is `__device__ int g_smlog[64];` but the persistent kernels write `g_smlog[blockIdx.x] = (int)smid;`. The Blackwell experiments launch 70 and 170 persistent blocks respectively.

- Allocated capacity: 64 entries
- RTX 3060: 28 entries (safe)
- RTX 4070 Ti: 60 entries (safe)
- RTX 5070 Ti: 6 out-of-bounds writes
- RTX 5090: 106 out-of-bounds writes

The Python loader does not enforce the 64-block limit that the original C reproducer enforces. The two Blackwell experiments contain out-of-bounds device-memory writes, while the RTX 3060 and 4070 Ti experiments do not — a confound correlated directly with the observed architecture-dependent failure. It does not prove memory corruption caused the silent graph completion, but we cannot yet attribute that result to Blackwell or CUDA graph scheduling.

Fix before anything else:

```c++
constexpr unsigned MAX_PERSISTENT_BLOCKS = 1024;
__device__ int g_smlog[MAX_PERSISTENT_BLOCKS];
if (threadIdx.x == 0 && blockIdx.x < MAX_PERSISTENT_BLOCKS) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    g_smlog[blockIdx.x] = smid;
}
```

Better: allocate the diagnostic array dynamically based on requested grid size; the host loader should retrieve and validate the symbol's actual size rather than hardcoding a 64-entry readback.

**P0 — Shared stop flag undermines the recovery test.** Both the persistent kernel and conditional graph use `__device__ int g_stop = 0;`. The host sets it to release persistent blocks, but body3 also uses it to terminate the WHILE graph — the release operation simultaneously requests termination of the workload whose recovery you are trying to measure. Separate the controls (`g_release_persistent` vs `g_stop_graph`) with a proper atomic/synchronized publication protocol. Corrected recovery experiment: release persistent blocks, let the graph continue independently, verify sustained progress, then terminate. The current RTX 5090 "16 increments after release" could be one body execution followed by shutdown — some post-release execution, not sustained recovery.

**P0 — Multiple writers and data races.** Body kernels launch 16 blocks, each indexing g_work by only threadIdx.x → multiple blocks modify the same elements; body3 reads neighbours while other threads write; the persistent kernel also modifies g_work[0]; sixteen block leaders increment g_iters and update the same conditional handle. The reported iteration count is therefore not a count of completed WHILE iterations. Use disjoint buffers, a single conditional-handle writer, a single iteration-counter writer; start with one-thread graph bodies, scale up only after the minimal case validates. Run bounded versions through Compute Sanitizer memcheck (note: racecheck covers shared-memory hazards, not all global races).

Mark the existing cross-platform matrix **exploratory**, requiring replication with a corrected reproducer. The original GCPU worker-count-dependent liveness failure remains a valid observation.

### 3. Highest mechanism signal per GPU-hour (after corrections, before driver upgrades or agentd rebuilds)

- D3.1 Corrected zero-block control — conditional graph correctness — P0
- D3.2 Corrected Blackwell replication — memory corruption vs scheduling — P0
- D3.3 Independent release and graph stop — reversible vs persistent starvation — P0
- D3.4 Ordinary graph vs conditional graph — conditional-executor specificity — P1
- D3.5 Partial occupancy ladder — resource threshold — P1
- D3.6 LMEM stack presets — allocation-related synchronization — P1
- D3.7 Launch-order and connection controls — work-distribution mechanism — P2
- D3.8 Matched driver comparison — driver dependence — P2

Graph topology experiment is particularly valuable: keep the same persistent kernel, register demand and finite workload; change only how the finite workload is submitted (ordinary stream vs static graph vs conditional graph). Outcome mapping:

- Only conditional graphs stall → strong evidence of conditional-graph-specific behavior
- Static and conditional stall → broader graph execution interaction
- All three stall → general scheduling or residency issue
- All three progress after corrections → previous synthetic result was an experimental artifact

NVIDIA explicitly warns concurrent forward progress is not guaranteed even with disjoint SM partitions (work-queue resources etc). So ordinary starvation alone would not demonstrate a CUDA defect. But a valid conditional graph reporting successful completion without executing its required body is materially different.

### 4. Strengthen the silent-completion experiment

Potentially your strongest upstream finding if it survives the corrected reproducer. Per NVIDIA WHILE semantics (nonzero condition → body executes, condition re-evaluated after body; default condition applied at launch). Build the smallest graph with a deterministic iteration requirement:

```
Graph prologue: record entry sentinel
WHILE (remaining_iterations > 0):
    increment body counter; decrement remaining_iterations; update conditional handle
Graph epilogue: record completion sentinel
```

Initial condition = 1, require exactly 100 iterations. Run with and without competing persistent blocks. Expect: prologue=1, iterations=100, remaining=0, epilogue=1, sync=SUCCESS. A graph reporting successful completion with epilogue executed but zero body iterations, despite correctly initialized nonzero condition, is strong evidence of an execution-semantic anomaly. Also capture separate completion events for persistent stream and graph stream (the post-release probe only shows another finite kernel can execute, not that persistent blocks exited or the GPU is free). Use an external timeout rather than unbounded cuStreamSynchronize for potentially stalled configs.

### 5. LMEM: move ahead of the driver upgrade

Inexpensive but needs one control: the real scheduler reports 8,576 B stack footprint; the synthetic graph body may not have comparable stack requirements — raising the synthetic context stack limit may not exercise the GCPU mechanism. Add a deliberately stack-heavy finite kernel and verify compiled resource usage. Arms L1–L7: {default, 8192, 12288, 16384} x {lightweight} plus {default, 12288, 16384} x {stack-heavy}, last prewarmed. Run selected configs with CU_CTX_LMEM_RESIZE_TO_MAX on/off, flags set before primary-context activation. Record actual stack limit and context flags, not just requested env vars (CUDA can auto-grow stack; resize-to-max prevents shrinking only). Implementation note: the committed C reproducer's usage comment mentions stack_bytes but its third positional argument currently sets watchdog_s — make sure the stack parameter is actually wired into the CUDA API before interpreting results.

### 6. Driver isolation: not yet a clean causal comparison

Current matrix confounds driver (621.x vs 595.x) with OS (Windows vs Linux), GPU models, host implementation (Python Driver API vs C Runtime API), and compiled artifact (device-only cubin vs native C executable). The Python-loaded kernel also contains an assembly constraint retaining register pressure absent from the original C source. First run the corrected Python loader on Linux with the same sm_86 cubin, and the corrected native harness where practical. Only then change the Linux driver. Cleanest design: same-GPU, same-OS, same-cubin, same-harness driver A/B, using a supported Linux driver release for the X99 cards — do not assume the Windows 621.x branch has a Linux equivalent. A fix demonstrates driver sensitivity under matched config; it still wouldn't prove architectural differences in the wider matrix are driver-caused.

Cheap scheduling controls before upgrading: CUDA_DEVICE_MAX_CONNECTIONS in {1, 8, 32} in fresh processes; persistent-first vs graph-first launch order; blocking vs nonblocking streams; folded vs separate graph topology. May reveal work-queue sensitivity without touching the driver.

### 7. Stage-1 acceptance needs stricter adjudication

Discrepancy in experiments/swarm4.py. Committed prompts expect:

- 37**7 → 94931877133
- sum(range(1,501)) → 125250
- multiples of seven in range(1000) → 143
- 2**53-1 → 9007199254740991

The reported "successful" answers 125025 and 142 are incorrect for those prompts. Unless a different prompt set ran, the current result demonstrates task completion, not exact functional correctness. The harness prints final answers but does not automatically assert correctness. Split Stage-1 acceptance into independent dimensions:

- Automatic worker selection — Confirmed
- Engine liveness — Partial workload completion
- Exact answer correctness — Requires revalidation
- GPU tool placement — Regressed or configuration-dependent
- Performance — Preliminary
- Long-running reliability — Untested
- Mixed API/agent concurrency — Untested

A2000 per-task 6–9 s should not be treated as a pass against a six-second total batch wall-time baseline — different metrics.

**Diagnose the looping agents before the 100-task soak.** Same tasks looped on both GPU types → prioritize a shared-cause hypothesis (model, prompt, tokenizer, tool-policy, runtime config) over GPU scheduling. Capture the complete chain: original prompt → generated tool invocation → parsed arguments → placement decision and reason → actual tool output → tool-result tokens returned to model → next model response. Plus a deterministic forced-tool trace bypassing autonomous tool selection. Separates: (1) can the GPU runtime execute the operation, (2) does the model receive/interpret results correctly, (3) does the model know when to stop. Only then commit GPU time to 100 autonomous tasks; a deterministic 100-request ABI soak can proceed earlier as pure lane-liveness.

### 8. Multi-engine A2 bug: keep separate for now

Do not package the A2-D3 synthetic failure and the multi-engine lane-pump failure as one defect yet; they may share a mechanism but existing evidence doesn't establish it. Minimal coexistence matrix: A2 engine alone; A2+A2000 engine; A2 + second A2 engine; two engines on one physical GPU if memory permits; A2 with launch order reversed; A2 with boot process unfrozen. Log GPU UUID, context identity, shm inode, lane number, worker activation counters, engine heartbeat per process. Zero worker activations suggests failure before meaningful tool execution — find the first divergent counter between working single-engine and failing multi-engine runs. If both defects reduce to the same synthetic reproducer, combine; otherwise separate upstream reports, cross-referenced.

### 9. What could falsify or materially change Stage-3

- Corrected reproducer eliminates Blackwell failures → withdraw the architecture-specific conclusion; retain the original GCPU liveness observation.
- Only full-residency configurations stall → withdraw the claim that synthetic liveness fails before accelerator resources are exhausted.
- Stack preallocation eliminates the stall → reframe mechanism around LMEM allocation/synchronization rather than conditional graph dispatch alone.
- Static graphs and ordinary streams also stall → broaden mechanism to general concurrent execution.
- Corrected partial-residency graph stalls persist → strengthens the resident-execution-liveness claim.
- Valid graph completes successfully with missing required iterations → strong evidence of a separate execution-semantic anomaly suitable for NVIDIA escalation.

Distinction: the synthetic kernel uses ~140 regs/thread at 256 threads/block — that can restrict one such block per SM but does not exhaust every register/warp/shared-memory resource. Call it **full SM coverage by persistent blocks**, not full hardware occupancy. The corrected experiment should sweep actual residency from partial to full coverage; verify residency with block-entry/exit diagnostics, not assumed launch ratios.

### 10. Cheap measurements that would most strengthen the paper

Requested vs completed graph iterations; per-node entry/exit counters; persistent block entry/exit counts; unique SM IDs; kernel register and stack usage; post-release sustained iteration rate; graph-stream completion status; cubin/executable SHA-256; driver/toolkit/OS/execution-mode record; repeated fresh-process trials. Target ten independent fresh-context repetitions of each critical pass/fail pair; report observed failure frequency rather than PASS/FAIL per card.

### 11. The Stage-3 paper

Viable standalone systems investigation even if the Blackwell result does not survive corrections. Proposed title: "Forward Progress of GPU-Resident Conditional Graphs Under Persistent Kernel Residency: An Empirical Cross-Architecture Investigation." Distinguish: memory capacity vs aggregate execution-resource capacity vs actual concurrent execution liveness vs graph execution correctness. Original GCPU results motivate the distinction; the synthetic reproducer establishes how much generalizes beyond GCPU. Contribution is not that CUDA concurrency is unguaranteed (documented) but characterizing reproducible failure boundaries, configuration-dependent recovery, and — if independently validated — an unexpected successful-completion behavior.

### Final recommended order

0. Fix reproducer buffer bounds, races and independent stop flags
1. Rerun Blackwell zero-iteration experiment
2. Compare ordinary streams, static graphs and conditional graphs
3. Run partial-residency and LMEM controls
4. Correct Stage-1 answer assertions and diagnose looping tools
5. Close override and mixed-traffic acceptance arms
6. Run deterministic 100-task liveness soak
7. Perform matched driver-branch experiments
8. Isolate the multi-engine A2 failure
9. Finalize Stage-3 findings and upstream reports

Do not upgrade the driver or spend another expensive agentd compilation cycle before correcting the synthetic reproducer. Those source-level findings are the most valuable result of this review.

Caveat stated by reviewer: inspected committed roadmap, reproducer code, Blackwell logs and swarm harness; has not executed corrected CUDA experiments. OOB writes and shared-state problems are source-level findings; causal contribution to observed failures untested.

---

## HERMES adjudication (claims checked against source, 2026-12-13)

All P0 claims VERIFIED:
- `experiments/a2d3_dev.cu` line 8: `__device__ int g_smlog[64];` with unguarded `g_smlog[blockIdx.x]` writes at lines 17 and 41. `experiments/py_a2d3_loader.py` lines 153–155 read back exactly 256 bytes and index `min(64, nblocks)` — the 64-cap applies to printing, not to the kernel-side write. A2D3_MATRIX ran 70/170-block grids on Blackwell → OOB writes real; the Blackwell cells of the matrix are contaminated until rerun.
- Shared `g_stop` (line 7) used by persistent loops (lines 20, 44) AND the WHILE condition update `cudaGraphSetConditional(h, g_stop == 0 ? 1 : 0)` (line 65) — release and graph-stop are the same flag. Confirmed.
- Body kernels launched 16-wide with per-thread g_work indexing (multi-writer race; g_iters has 16 writers). Confirmed.
- swarm4.py expected values re-derived locally: 37**7=94931877133, sum(range(1,501))=**125250**, count(x%7==0 for x in range(1000))=**143**, 2**53-1=9007199254740991. The Stage-1c finals 125025 and 142 are therefore WRONG answers. Corrected scorecard: exact-answer correctness is **0/4**, not 2/4 — the tasks completed with near-miss model answers. ROADMAP_NEXT_2026-12-13.md §"5/8 green" is accordingly a corrigendum: PASS count drops to 4/8 (auto-caps x2, per-task latency as a metric only, liveness-partial); "2/4 exact" claim WITHDRAWN.

Accepted priority revision: reproducer fixes (D3.0) > Blackwell rerun (D3.2) > topology isolation (D3.4) > partial-residency + LMEM controls > Stage-1 assertion fixes + loop diagnosis > acceptance arms > soak > driver A/B > multi-engine isolation > Stage-3 draft. Driver upgrade and agentd recompiles explicitly deferred until D3.0–D3.2 land.
