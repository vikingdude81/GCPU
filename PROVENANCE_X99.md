# PROVENANCE — X99 local lane

This repository is a **private backup** of our local working tree of
[Generated-Computers/GCPU](https://github.com/Generated-Computers/GCPU)
(Apache-2.0, upstream commit `ef6cfbf`) — the GPU-resident agent OS.
It is **not** a contribution branch: nothing here is intended for upstream.

## Hardware / environment
- Host: X99 box (E5-2686 v4, 61 GB RAM) with 3x NVIDIA A2 (sm_86, 15 GB) + 1x RTX A2000 12GB, driver 595.99.02.
- Entire stack installed userspace over SSH only — micromamba env (`cuda-toolkit=12.8`, `gxx_linux-64=13`), zig 0.13, no sudo anywhere.
- Build: `ARCH=sm_86`. Model: Qwen3-4B-FP8 via the `vllm32` adapter (vLLM 0.32), `GCPU_KV_TOKENS=16384`.

## Our commits on top of upstream (newest first)
| commit | what |
|---|---|
| `9824d40` | docs: Phase 3-A MCP agent-loop bridge + Phase 3-C GPU python3 (rvvm snapshot) results |
| `0e8bf55` | docs: Phase 3-B multi-agent concurrency results (4 slots batched, 6-task FIFO waves) |
| `a789bc7` | experimental ngram spec-decode routing for vllm32 (inert; engine ABI is hybrid-only) + Phase 2 addendum (sandbox API, MCP lane, enclaves) |
| `f59bf9a` | results report Phase 1+2 (docs) |
| `4761668` | Qwen3-4B compatibility: JSON tool-call parser + token enum in `sbx_agent.h`/`agentd.cu` (`-DGCPU_QWEN3`), rebuilt `libsbx_agentd.so` |

## Start here
**`docs/STATUS_X99.md`** — single current-status page (what runs now, validated matrix, open issues, hardware scope). `docs/RESULTS_Qwen3_2026-12-12.md` is the full historical log.

## Validated on this box (see docs/RESULTS_Qwen3_2026-12-12.md for full detail)
1. Engine boots with Qwen3-4B-FP8 on one card; chat + agent tasks correct.
2. Agent tool calls placed **on-GPU** (ground-truth byte-count tasks; random unguessable arithmetic `placements {GPU:1}`).
3. `python3` executes inside agentd's on-GPU riscv VM (userspace-built zygote `python.snap`, built per `vm/guests/python/build.sh`).
4. Sandbox HTTP API (`:8820`): auth'd tenants, fork (CoW: 128 forks/118 ms), encrypted enclaves (AEAD selftest, 0 rejects).
5. Multi-agent concurrency: 4 slots batched (6.08 s for 4 tasks), 6-task FIFO waves, clean per-task isolation.
6. MCP bridge: 9 `sandbox_*` tools driven by the served model client-side; one-call-per-turn guard required (model writes fake TOOL RESULTs otherwise).
7. Bench-scale: GCPU sandbox 18.4x faster than bwrap, 133.9x faster than git worktrees; 201.4 turns/s agent loop.

## Known dead-ends / limits
- Spec-decode (ngram): blocked at `core/csrc/engine.cu:2229` — hybrid speculation gate; patches committed inert.
- One engine = one card (single CUDA graph holds model + agents + VRAM VFS); multi-card = multiple engines.
- `/v1/agent/stats` route does not exist; native nvptx64 CPython lane (`make agentd-npy`) untested on sm_86.
