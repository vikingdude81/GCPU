# A2-D5 instrumentation + harness hardening — 2026-12-13

Companion to `reviews/chatgpt-a2d5-stage1d-review-2026-12-13.md` (accepted checklist)
and `D334_TOPOLOGY_2026-12-13.md`. Covers checklist items 1–2 (provenance + canary)
and the Stage-1d harness evolution through three validation runs.

## 1. What was built

### 1.1 Tool-path canary (a2d5 §Acceptance item 2)
At serve startup, before the agent pool starts, one command goes through the **real
jail pipeline** (`publish → jail_worker`):

```
python3 -c "print(7919 * 104729)"     → expected stdout "829348951"
```

Gate: exit==0 AND stdout==829348951. Emits a JSON event to `jail.out`
(`"event": "canary"`) and a provenance record to `jail.jsonl`; failure prints
`CANARY FAILED` to stderr and flips the health flag (run labeled INVALID_INFRA,
worker not blocked — failure must not be silent).

### 1.2 Provenance record per tool call (`jail.jsonl`)
Fields (post-a2d6): `task, call, agent, tool, net, approved, mode, place, cmd[:300], exit,
killed, out_len, out_sha256, pub_len, pub_sha256, truncated, wall, result_published`.
- `mode`: `"userns"` | `"jail_fallback"` — which jail path executed the call
  (fallback cohort vs production path are now distinguishable post-hoc).
- `out_sha256`: hash of the ORIGINAL command output — enables the randomized-fixture
  check (a2d5 item 3) — hash comparison, not just exit codes.
- `pub_sha256` / `pub_len` / `truncated` (a2d6): publish() clips output to the ring
  response slot, so the published payload can differ from the executed one. The soak
  reconciliation oracle must compare the harness-observed text against the PUBLISHED
  hash, and flag `truncated:true` as FAIL_RESULT_PUBLICATION if the model-visible
  answer was silently clipped.
- `result_published: true/false` (renamed from `delivered`/`result_delivered` — the
  write confirms the ring-slot publication, NOT model consumption; instr3 records
  below predate the rename). `result_published:false` + `infra_error` on safe-serve failures.

### 1.3 Component health (a2d5 item 2 anti-pattern kill)
`/health` returns `engine_ready, agentd_ready, jail_ready, jail_mode,
jail_canary_ok, jail_canary_gen_match, jail_canary_pid, jail_alive, jail_restarts,
tool_execution_ready`. A green engine can no longer imply a working tool path: the
harness gates on `tool_execution_ready == true` (`TOOL_NOT_READY` abort).
- a2d6 generation binding: the canary is a *jail-execution* canary (`kind: "jail_exec"` —
  it calls `jl_off.run()` directly, not the full ring round-trip). `tool_execution_ready`
  now additionally requires `jail_canary_gen_match`: the canary record's `pid` equals the
  CURRENT jail worker pid, so a stale canary from a previous generation after a
  jail-worker restart cannot gate readiness green (readiness-regression gate).

## 2. Harness evolution (run_stage1d.sh)

| run | outcome | lesson |
|---|---|---|
| run_instr1 | both cells printed green health incl canary ok, but harness aborted TOOL_NOT_READY | FastAPI JSON is **compact** (`"k":true`) — grep for `"k": true` never matches. Fixed: `grep -E '"k":[[:space:]]*true'`. Ironically the gate working-as-designed: abort happened, no reps wasted. |
| run_instr2 | A2d BOOT_TIMEOUT; run voided | (a) **VRAM teardown race**: harness `kill -9`s the previous serve, vLLM needs seconds to release; next boot saw 0.68/14.61 GiB free. Fixed: quiesce loop (`nvidia-smi memory.used < 500 MiB`, ≤120 s) before every boot. (b) early `return 1` on BOOT_TIMEOUT/TOOL_NOT_READY **skipped the teardown block** → stranded serve held ~12 GiB on GPU0 indefinitely. Fixed: fail-flag, teardown ALWAYS runs, cell returns `$fail`. (c) `gcpu_serve.shutdown()` crashed on `proc_state(None)` when boot never returned a pid — TypeError guards added. |
| run_instr3 | see §3 | first clean run on the fully-patched stack |

## 3. run_instr3 (production userns path, instrumented) — PASS 2026-12-13 16:24

| cell | health | reps | jail_exit1 | jail_ok | canary | delivered | modes |
|---|---|---|---|---|---|---|---|
| A2d (GPU0, 0.85/32K) | all-green, `jail_mode:"userns"`, `tool_execution_ready:true` | 3× `ASSERT 4/4`, rep_rc=0 | 0 | 16 | 1/1 | 15/15, undelivered=0 | userns only |
| A2000d (GPU1 A2000, 0.80/16K) | same | 3× `ASSERT 4/4`, rep_rc=0 | 0 | 16 | 1/1 | 15/15, undelivered=0 | userns only |

`STAGE1D_DONE 16:24:15`. quiesce loops passed in 3 s both cells (post-teardown-fix).
This is the acceptance protocol for Soak A: same gates, 25 batches × 4 tasks, plus
the randomized-fixture check via `out_sha256`.

## 4. Cohort bookkeeping after this change

- Stage-1 production userns: **24/24** (run_userns2) — instrumented rerun adds
  canary+provenance evidence to the same protocol.
- Stage-1 jail_fallback (GCPU_JAIL_NO_USERNS): **24/24** (run_stage1d 16:05 log,
  pre-instrumentation; rerun with mode labels pending — provenance now proves
  which path each call took instead of relying on the env flag alone).
- Soak A/B (a2d5 items 4/6) is next once instr3 lands; out_sha256 makes the
  randomized-fixture gate implementable without new plumbing.
