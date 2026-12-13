# ChatGPT external review — A2-D3 round (resident-liveness mechanism)
Chat: https://chatgpt.com/c/6b1e6af9-0f58-83e8-be1a-5077b7274e1c
Date: 2026-12-13 (captured before X99 reboot; hub pushed 7f73b2c)

## Verdict
Stage-1.1 resource dump narrows the investigation without another expensive agentd compilation.

| Kernel | Regs/thread | Static shared | Stack/thread |
|---|---|---|---|
| sched_kernel | 79 | 8,108 B | 8,576 B |
| sample_kernel | 36 | 64 B | — |
| copy_kernel | 28 | — | — |
| agd_kernel | 254 | 4,448 B | Unknown |

Scheduler needs 20,224 raw regs/block vs agentd's 65,024 → scheduler-register hypothesis substantially weakened. Agrees: Stage-1 validate, then bundle diagnostics + 128-thread option in ONE agentd rebuild.

## Three distinctions to preserve before recording root cause
1. **LMEM stays an active hypothesis.** sched stack 8,576 B × 256 = ~2.09 MiB nominal per block; LMEM is device-backed (context-wide allocation/sync behavior, not per-SM occupancy). CU_CTX_LMEM_RESIZE_TO_MAX prevents shrinking after resize, NOT growth. Discrepancy: agentd default stack limit 7,168 B vs sched reported 8,576 B/thread (Δ1,408 B) — warrants testing. Before graph launch log: cudaDeviceGetLimit(cudaLimitStackSize), cuCtxGetFlags → lmem_resize_to_max bit. Fresh-process tests at stack limits 8,192 / 12,288 / 16,384 preset before graph execution. If the failing 2-worker config starts working with bigger preallocated stack → LMEM becomes much stronger candidate.
2. **Graph-execution correction:** sched_kernel is NOT resident across model child-graph execution — it completes before its dependent graph nodes execute; only agentd blocks stay resident across iterations. Conditional-graph scheduling hypothesis stays plausible; CUDA documents nested conditional/child graphs in one context but no concurrent forward-progress guarantees for persistent sibling kernels. Minor: A2000 (26 SM) is GA106, not GA102.
3. **A2-D3 reversible-release control:** synthetic reproducer gets a host-visible stop flag so persistent blocks terminate independently of the engine. 2 blocks → progress; 3 blocks → stall; signal exit → if engine resumes: reversible resource/scheduling dependency. If permanently stalled: graph executor state / sync dependency / async failure. Needs no Qwen/tokenizer/agent runtime/30-min compile.

## Updated hypothesis ledger
- GPU enumeration — strongly weakened
- General PCIe doorbell failure — strongly weakened
- Scheduler register pressure alone — strongly weakened
- Persistent worker-count dependency — CONFIRMED
- Aggregate SM occupancy alone — insufficient explanation
- Conditional graph scheduling interaction — LEADING
- LMEM allocation/resize interaction — open
- Captured model kernel residency assumption — open
- Exact stalled graph node — pending instrumentation

## Recommended research-log claim ("resident execution liveness under partial accelerator occupancy")
> On the tested GA107 accelerator, a GPU-resident inference graph exhibits a reproducible liveness failure when the number of register-intensive persistent sibling blocks increases from two to three, despite substantial aggregate SM capacity remaining available. Reducing the persistent worker count restores end-to-end agent execution without reducing the configured number of concurrent agents. The underlying scheduling mechanism remains under investigation.

Meaningful empirical systems result without claiming an undocumented CUDA hardware defect.

## Roadmap
Stage-1 restores compatibility. Stage-2 investigates mechanism (add LMEM stack-limit control + reversible persistent-kernel release test). Stage-3 turns it into a standalone systems research finding / possible upstream NVIDIA report.
