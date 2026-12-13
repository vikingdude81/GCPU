# GCPU on X99 — current status (2026-12-13)

Single page for what works **now** on this box. Everything older lives in
`docs/RESULTS_Qwen3_2026-12-12.md` (Phases 1–3, kept as the historical log;
its §9 "untested" list is superseded by its own addenda — see the note there).

## Running right now
| service | where | state |
|---|---|---|
| Model engine `:8811` (Qwen3-4B-FP8 + agentd, GPU python3) | RTX A2000 12GB (CUDA dev 0) | healthy, boot `ready` in ~75 s |
| Sandbox HTTP API `:8820` | NVIDIA A2 (dev 2) | healthy, `gpu_python3:false` (native cubin lane not built; rvvm path is on :8811) |
| Third A2 | — | idle (spare engine slot) |

One engine = one card: a single CUDA graph holds model weights, agent slots, and the VRAM VFS. Multi-card = run separate engines (demoed with :8811/:8820 on separate cards).

## Validated on this hardware (Ampere sm_86: 3x A2 15GB + RTX A2000 12GB, driver 595.99.02, CUDA 12.8, vLLM 0.32, tree at the commit this file ships in)
1. Full userspace build over SSH only (micromamba, zig 0.13; **zero sudo**) with `ARCH=sm_86`.
2. Chat + agent tasks correct; tool calls placed **on-GPU** incl. ground-truth anti-hallucination checks (`placements {"GPU":1}`).
3. `python3` inside agentd's on-GPU riscv VM (userspace-built `python.snap`).
4. HTTP sandbox API: auth/quotas, exec (161–415 µs GPU-side), CoW **fork 128/118 ms**, unified diff, AEAD enclaves (`aead_rejects:0`), **session DELETE works** (live-verified 2026-12-13; earlier "missing route" note was our doc error — route is `sandbox_api.py:626`).
5. Concurrency: 4-slot batch (4 tasks / 6.08 s); 6 tasks → two FIFO waves with full isolation.
6. MCP lane: 9 `sandbox_*` tools bridged into the served model's loop (one-tool-call-per-turn guard required for Qwen3-4B).
7. Bench-scale: sandbox 18.4x faster than bwrap; 133.9x faster than git worktrees; 201.4 agent turns/s (baseline-sensitive — see caveats).

## Open / known issues
- **Ours (fixed in docs):** "no session DELETE" claim corrected 2026-12-13.
- **Upstream, observed here:** `gcpu_serve.py` watchdog crashes on boot failure (`TypeError` on `pid=None` in `/proc/<pid>/stat`).
- **Upstream, from `sandbox/results/security_report.md`:** no general per-call *time* watchdog (budgets are step-based); `sbx_tmp` post-OOM 8 KiB shared reserve is fragile.
- Spec-decode ngram dead at `core/csrc/engine.cu:2229` (hybrid-only ABI); patches committed inert.
- Native nvptx64 CPython lane (`make agentd-npy`) untested on sm_86 (vendor numbers are A100).
- Benchmarks need per-result environment blocks + repeated-run distributions (next docs pass).
- MPS fault containment on Ampere needs MIG.

## Hardware matrix (this lane's claims are scoped to this table)
| arch | device | validated? |
|---|---|---|
| sm_86 (Ampere) | A2 15GB, RTX A2000 12GB | **yes — everything above** |
| sm_80 (A100) | vendor numbers (STATUS.md, upstream) | upstream-tested, not by us |
| sm_120 (RTX 5090) | home workstation | **not yet** — proposed next milestone: minimal build + model boot + sandbox + concurrency probe |

## Reproduction
`docs/RESULTS_Qwen3_2026-12-12.md` §10 has the full end-to-end recipe
(env bootstrap → build → model boot → agentd Qwen3 patch → sandbox serve →
python.snap build → MCP bridge client).
