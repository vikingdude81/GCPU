# GCPU-on-X99: roadmap delta and next best steps, 2026-12-13

Inputs: upstream `docs/STATUS.md` roadmap (2026-12-10), ChatGPT external reviews
(`docs/reviews/chatgpt-a2d{1,2,3}-review-2026-12-13.md`), and our own runs today.

## Where we stand vs the ChatGPT A2-D2/A2-D3 roadmap

ChatGPT A2-D2 recommendation #2 — SM-aware worker auto-cap
(A2→1, A2000→4, 3060→4, 4070Ti→11, 5090→33, ≤20% register footprint) — is
**implemented and confirmed live**: commit `061ad30` heuristic `SMs/5 − 1`,
and today's acceptance run logged `4 agents ... 1 worker blocks` on A2 and
`4 worker blocks` on A2000.

### Stage-1 acceptance scorecard (A2-D2 criteria, 8 items)

| # | Criterion | Status 2026-12-13 |
|---|---|---|
| 1 | A2 auto → 1 worker | **PASS** (boot.log `1 worker blocks`) |
| 2 | A2000 auto → 4 workers | **PASS** (boot.log `4 worker blocks`) |
| 3 | A2 functional regression, exact answers | **FAIL** (corrected by A2-D4 review): 0/4 exact — 125025 and 142 are wrong answers (true: 125250, 143); 2/4 loop to 40-call cap (JAIL placements) |
| 4 | A2000 perf vs 6 s pilot | **PASS**: per-task 6–9 s for completing tasks |
| 5 | Explicit worker-count override preserved | **UNTESTED** |
| 6 | 100 consecutive tasks, no stalled lane | **UNTESTED** |
| 7 | Concurrent API + agent traffic both progress | **UNTESTED** (and entangled with the A2 lane-pump multi-engine bug, 2/2 repro) |

### A2-D3 (conditional-graph starvation) per the ChatGPT stage plan

- **Stage-1 validate: DONE.** Auto-cap deployed, both cells acceptance-green.
- **Stage-2 mechanism: largely DONE, one arm open.** The synthetic reproducer
  (`experiments/py_a2d3_loader.py`, no model/tokenizer needed) ran a 5-GPU
  matrix (`docs/A2D3_MATRIX_2026-12-13.md` @ `b994348`):
  - Windows 621.x branch: Ampere (3060) + Ada (4070 Ti) PROGRESS at full
    occupancy — the old "Ada+ starves" shape is dead.
  - Blackwell 621.47: 5070 Ti STALL_PERMANENT incl. **silent zero-iteration
    success** (post-release probe kernel completes instantly → GPU free,
    executor-side starvation); 5090 stall→reversible.
  - X99 Linux 595: A2/A2000 STALL_PERMANENT (original C repro).
  - Open arm: the **LMEM stack-limit test** ChatGPT flagged (sched reports
    8,576 B/thread vs agentd 7,168 B default; preset 8,192/12,288/16,384
    and see if the failing config un-stalls). Never run.
- **Stage-3 write-up / upstream report: NOT STARTED.** The silent
  zero-iteration completion on Blackwell is the strongest artifact for that.

## Regressions fixed today (for the record)

Six stacked breakages between "yesterday worked" and "today red": lost
`~/qwen4-fp8-view` symlink (weights were never gone — `du` lies through
symlinks; rebuild with `ln -sfn <snapshot>`), `--spec-mtp 3` default breaking
vllm32 boot for MTP-less models (fixed @ `97fe373`), KV-vs-agentd VRAM balance
on 12 GB cards (0.85 feeds KV but starves agentd; coherent combo is
`--gpu-mem 0.80 --max-model-len 16384`), wrong default tokenizer table
(`qwen4.sbxt` is the 35B artifact; Qwen3-4B needs
`--boot-extra "--agentd-tok sandbox/data/qwen3-4b.sbxt"`), stale
`/dev/shm/gcpu_fe_*` segments after crashed boots, and a harness READY-poll
that never matched the JSON `"event": "ready"`. All banked in
`experiments/run_stage1{b,c}.sh` @ `16e2f3a`.

## Next best steps (proposed, ranked)

1. **Close the remaining Stage-1 acceptance arms** (cheap, all on X99):
   explicit worker-count override test; a 100-task soak on the A2 cell
   (no stalled lane); concurrent plain-completion + agent traffic.
   This converts "PASS-ish" into a defensible claim.
2. **Instrument the 2/4 looping agents.** Two of four swarm tasks looped to the
   40-call cap identically on both cells — worth one jail.log dig to classify
   (model behavior vs prompt vs placement starvation) before scaling agents.
3. **LMEM stack-limit experiment (ChatGPT's open Stage-2 arm)** on the A2
   reproducer: preset `cudaLimitStackSize` 8,192/12,288/16,384 before graph
   launch in `a2d3_repro.cu`. If a bigger preallocated stack un-stalls the
   3-block config on the 595 driver, the mechanism story changes materially.
4. **X99 driver-branch isolation**: X99 sits on Linux 595 while Win 621.x
   cleared Ampere/Ada. One driver bump + re-run `a2d3_repro` cleanly separates
   "driver branch" from "OS/GPU" as the cause. (Needs user console; sudo is
   paste-block-only.)
5. **A2 lane-pump multi-engine bug**: reproduce once more now that stage1
   runs clean; if config-dependent, narrow the config delta; if it still
   reproduces, package with the A2-D3 material as one upstream report.
6. **Stage-3 write-up**: `docs/A2D3_FINDINGS.md` framing per ChatGPT's
   research-log claim ("execution liveness fails well before VRAM or
   aggregate SM resources are exhausted"), extended with the Blackwell
   silent-zero-iteration finding, as a standalone systems result and/or
   NVIDIA report.
7. Only then back toward upstream's own frontier (native CPython `make
   agentd-npy`, CoW branching, GPUNetIO) on our fleet — those are A100-scoped
   upstream tracks; nothing here blocks them except our stable acceptance
   baseline, which now exists.

Open question kept honest: the swarm loopers and the untested override/soak/
concurrency arms mean Stage-1 is **5 of 8 green**, not 8 of 8.

> CORRIGENDUM (same day, after the A2-D4 review — see
> `docs/reviews/chatgpt-a2d4-review-2026-12-13.md`): criterion 3 was scored on
> model final answers without assertion checking. Re-derivation shows
> 125025≠125250 and 142≠143, so exact-answer correctness is 0/4 and Stage-1
> is **4 of 8 green**. The ChatGPT A2-D4 review also found P0 source bugs in
> the A2-D3 synthetic reproducer (g_smlog[64] OOB writes at 70/170-block
> grids, shared g_stop flag, multi-writer iteration races) — the cross-arch
> matrix is EXPLORATORY until a corrected reproducer is rerun.
