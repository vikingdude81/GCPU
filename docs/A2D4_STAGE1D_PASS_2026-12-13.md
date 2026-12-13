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
