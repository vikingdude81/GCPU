# Stage-1d RESULT: acceptance + deterministic soak PASS (2026-12-13, jail_fallback cohort)

Run: `GCPU_JAIL_NO_USERNS=1 bash experiments/run_stage1d.sh` on X99 (repo `9b6ebc7`,
log `logs/stage1d/run_fallback.log`).

| Cell | gpu | port | boot | reps | ASSERT | jail exit=1 / exit=0 |
|---|---|---|---|---|---|---|
| A2d | A2 (auto-cap 1 worker) | 8861 | OK (kv 7.95 GiB) | 3 | 4/4, 4/4, 4/4 (rc=0 x3) | 0 / 15 |
| A2000d | RTX A2000 12G (4 workers) | 8862 | OK (kv 4.83 GiB) | 3 | 4/4, 4/4, 4/4 (rc=0 x3) | 0 / 15 |

All four ground-truth answers (37**7, sum(range(1,501)), multiples-of-7 in range(1000),
2**53-1) returned exact via JAIL-placed python3 execs: 24/24 task finals correct;
typical turns=2, wall 3-9 s per task. Deterministic finals/turns/calls across reps.

Cohort caveat: X99 still has `kernel.apparmor_restrict_unprivileged_userns=1`, so these
ran under the flag-gated `jail.py` fallback (`GCPU_JAIL_NO_USERNS=1`, commit 9b6ebc7):
bwrap setuid-direct, plain-dir workspace instead of size-limited tmpfs; namespaces,
seccomp BPF and rlimits intact. Rerun under the sysctl=0 userns path is the pending
production-baseline rep.

Before the fix the same harness scored 0/4 every rep (fabricated finals + 40-call loops)
— the A2-D4 corrigendum's exact-answer assertion (0b2a2ce) is what exposed the dead jail.

## UPDATE 2026-12-13 15:19 — production userns cohort CLOSED

`kernel.apparmor_restrict_unprivileged_userns=0` set via console (runtime-only; reverts
on reboot). Two runs under the real userns path (`logs/stage1d/run_userns.log`,
`run_userns2.log`):

- run 1: A2d 3/3 ASSERT 4/4 PASS; A2000d BOOT_TIMEOUT — `agentd: 0.8 GiB free; 4 agents
  need 0.6 GiB`. Classified **INVALID_INFRA**: an interactive graphical session had
  logged in at 14:42 and was holding ~0.5 GiB on the A2000 (identical config booted
  clean at 14:16 and 15:17). Not a jail/userns finding.
- run 2 (after desktop logout, A2000 freed 567→148 MiB): **A2d 3/3 + A2000d 3/3, all
  ASSERT 4/4 exact, jail_exit1=0, jail_ok=45/30.**

Production-path totals: **24/24 task finals exact, 75 jail execs, zero exit=1.**
Stage-1 acceptance is CLOSED on the production jail path for both cards. Ops rule:
check `who` + per-GPU `memory.used` before A2000 cells — a desktop login is enough to
fail agentd prepare on the 12 G card.
