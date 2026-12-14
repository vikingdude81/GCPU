"""Soak reconciliation oracle (a2d6 review fix 3).

INDEPENDENT of the system under test: the oracle's truth is what the HARNESS
observed (task ids, api-reported call counts, exact expected answers) plus raw
provenance records it re-parses itself. It never trusts a component's own
"delivered/ok" summary line. Incomplete provenance can NEVER count as pass
(FAIL_OBSERVABILITY).

Usage:
  python3 soak_oracle.py --results harness.jsonl --prov jail.jsonl \
      --health health.jsonl [--expect-mode userns]

STRENGTHENED (ChatGPT 2026-12-13 reliability audit): the oracle RECOMPUTES
answer correctness from stored final+expected (digit/word-boundary, never
substring containment), enforces the registered task total, requires >=1
published execution per task, enforces exit==0 and killed==False per call,
enforces (task,call) id uniqueness, requires every task status == finished,
requires required fields in every health sample, and compares expected command
output bytes against the published out_sha256. Harness exact_match flags are
counted but never trusted.

Taxonomy labels (verdict = "PASS" only if findings list is empty):
  FAIL_MISSING_EXECUTION    harness task with zero published prov executions
  FAIL_RESULT_PUBLICATION   unpublished record; truncation that could hide the
                            expected answer (len(expected) > pub_len); or no
                            call whose out_sha256 matches the expected bytes
  FAIL_OBSERVABILITY        orphan/duplicate records, call-id duplicate,
                            call-count mismatch, task total < --expect-tasks,
                            missing/failed/duplicate-pid canary, unparseable
                            provenance line, missing required health/prov fields
  FAIL_TOOL_EXECUTION       published call with exit != 0 or killed == True
  FAIL_AGENT_LIVENESS       task status other than finished
  FAIL_EXACT_ANSWER         stored final does not contain expected as a
                            standalone alphanumeric token (oracle recomputes)
  FAIL_RESTART              jail_restarts > 0 during the run
  FAIL_READINESS_REGRESSION tool_execution_ready or gen_match went false after
                            the warmup sample
  FAIL_CONFIG_DRIFT         provenance mode differs from --expect-mode
"""
import argparse
import hashlib
import json
import re
import sys


def parse_jsonl(path):
    recs, bad = [], 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except ValueError:
                bad += 1
    return recs, bad


def token_match(want, final):
    """expected must appear as a standalone alphanumeric token — '142' must NOT
    match '1420' (ChatGPT audit: substring containment is unsound)."""
    return bool(re.search(rf"(?<![0-9A-Za-z]){re.escape(want)}(?![0-9A-Za-z])", final or ""))


def expected_output_hashes(want):
    """sha256 of the command output bytes an exact answer implies: python print
    appends a newline; accept with/without as the two canonical variants."""
    b = want.encode("utf-8", "replace")
    return {hashlib.sha256(b).hexdigest(), hashlib.sha256(b + b"\n").hexdigest()}


HEALTH_REQUIRED = ("jail_restarts", "tool_execution_ready", "jail_mode", "jail_canary_gen_match")


def reconcile(harness, prov, health, expect_mode=None, warmup=True, expect_tasks=None):
    """harness: [{tid, expected, calls, status, final}]  prov: jail.jsonl recs
    health: [/health samples]  -> (findings list, counts dict)."""
    findings, counts = [], {}
    canaries = [r for r in prov if r.get("event") == "canary"]
    calls = [r for r in prov if r.get("event") != "canary"]

    tids = {str(r["tid"]) for r in harness}
    # ---- registered task total ----
    if expect_tasks is not None and len(harness) < expect_tasks:
        findings.append(("FAIL_OBSERVABILITY", f"tasks recorded {len(harness)} < expected {expect_tasks}"))

    # ---- call-level provenance vs harness task view ----
    by_task = {}
    for r in calls:
        by_task.setdefault(str(r.get("task")), []).append(r)
    # call-record identity: server-issued call_uid must exist and be unique
    # (agent-provided call index is NOT unique — model may repeat it; audit 2026-12-13)
    no_uid = sum(1 for r in calls if not r.get("call_uid"))
    if no_uid:
        findings.append(("FAIL_OBSERVABILITY", f"{no_uid} call records missing server call_uid (provenance predates unique-id fix; re-run required for formal acceptance)"))
    uids = [r["call_uid"] for r in calls if r.get("call_uid")]
    dup = sorted({u for u in uids if uids.count(u) > 1})
    if dup:
        findings.append(("FAIL_OBSERVABILITY", f"duplicate call_uid records: {dup[:8]}"))
    harness_calls = 0
    for h in harness:
        want_tid, want_ans = str(h["tid"]), str(h.get("expected", ""))
        recs = by_task.get(want_tid, [])
        pub = [r for r in recs if r.get("result_published") is True]
        unp = [r for r in recs if r.get("result_published") is not True]
        harness_calls += h.get("calls") or 0
        # every task requires >=1 published execution, regardless of api count
        if not pub:
            findings.append(("FAIL_MISSING_EXECUTION", f"task {want_tid} api_calls={h.get('calls')} published=0"))
        if unp:
            findings.append(("FAIL_RESULT_PUBLICATION", f"task {want_tid} unpublished={len(unp)}"))
        # api call count vs published count: exact or never PASS (observation gap)
        if pub and (h.get("calls") is not None) and len(pub) != h["calls"]:
            findings.append(("FAIL_OBSERVABILITY",
                             f"task {want_tid} api_calls={h['calls']} published={len(pub)}"))
        # agent liveness: registered contract is status == finished
        if h.get("status") != "finished":
            findings.append(("FAIL_AGENT_LIVENESS", f"task {want_tid} status={h.get('status')!r}"))
        # answer correctness recomputed by the oracle, never from harness flags
        if not token_match(want_ans, h.get("final")):
            findings.append(("FAIL_EXACT_ANSWER",
                             f"task {want_tid} expected={want_ans!r} final={str(h.get('final'))[:80]!r}"))
        for r in pub:  # truncation could silently hide the answer
            if r.get("truncated") is True and want_ans and (r.get("pub_len") or 0) < len(want_ans):
                findings.append(("FAIL_RESULT_PUBLICATION",
                                 f"task {want_tid} pub_len={r.get('pub_len')} < len(expected)={len(want_ans)}"))
            # exit-status enforcement (tool-execution success is part of the contract)
            if "exit" not in r:
                findings.append(("FAIL_OBSERVABILITY", f"task {want_tid} call {r.get('call')} missing exit field"))
            elif r.get("exit") != 0 or r.get("killed") is True:
                findings.append(("FAIL_TOOL_EXECUTION",
                                 f"task {want_tid} call {r.get('call')} exit={r.get('exit')} killed={r.get('killed')}"))
        # expected command output bytes must appear among published outputs
        if pub and want_ans:
            variants = expected_output_hashes(want_ans)
            if not any(r.get("out_sha256") in variants for r in pub):
                findings.append(("FAIL_RESULT_PUBLICATION",
                                 f"task {want_tid} no published out_sha256 matches expected output bytes"))
    orphan = [t for t in by_task if t not in tids]
    if orphan:
        findings.append(("FAIL_OBSERVABILITY", f"provenance tasks not in harness: {sorted(orphan)[:8]}"))

    # ---- canary: >=1, all ok, unique pid ----
    if not canaries:
        findings.append(("FAIL_OBSERVABILITY", "no canary record in provenance"))
    pids = [c.get("pid") for c in canaries]
    if len(pids) != len(set(pids)):
        findings.append(("FAIL_OBSERVABILITY", "duplicate canary pid (generation ambiguity)"))
    if any(c.get("ok") is not True for c in canaries):
        findings.append(("FAIL_OBSERVABILITY", "canary ok!=true present"))

    # ---- health timeline gates ----
    if health:
        missing = [i for i, hh in enumerate(health) if any(k not in hh for k in HEALTH_REQUIRED)]
        if missing:
            findings.append(("FAIL_OBSERVABILITY", f"health samples missing required fields: {missing[:8]}"))
        first = health[0]
        if first.get("jail_restarts", 0) > 0 or any(hh.get("jail_restarts", 0) > first.get("jail_restarts", 0) for hh in health[1:]):
            findings.append(("FAIL_RESTART", f"max jail_restarts={max(hh.get('jail_restarts', 0) for hh in health)}"))
        tail = health[1:] if warmup else health
        for hh in tail:
            if hh.get("tool_execution_ready") is not True:
                findings.append(("FAIL_READINESS_REGRESSION", "tool_execution_ready false mid-run"))
                break
        else:
            if tail and tail[-1].get("jail_canary_gen_match") is not True:
                findings.append(("FAIL_OBSERVABILITY", "final canary not bound to live worker generation"))
        modes = {hh.get("jail_mode") for hh in health if hh.get("jail_mode")}
        if len(modes) > 1:
            findings.append(("FAIL_CONFIG_DRIFT", f"health jail_mode drift: {sorted(modes)}"))
    else:
        findings.append(("FAIL_OBSERVABILITY", "no health samples recorded"))

    # ---- mode drift in provenance ----
    if expect_mode:
        bad = sorted({r.get("mode") for r in calls if r.get("mode") != expect_mode})
        if bad:
            findings.append(("FAIL_CONFIG_DRIFT", f"prov modes {bad} != expected {expect_mode}"))

    counts = dict(tasks=len(harness), harness_calls=harness_calls,
                  prov_records=len(calls), published=sum(1 for r in calls if r.get("result_published") is True),
                  truncated=sum(1 for r in calls if r.get("truncated") is True),
                  canaries=len(canaries), exact=sum(1 for h in harness if h.get("exact_match")),
                  exact_oracle=sum(1 for h in harness if token_match(str(h.get("expected", "")), h.get("final"))))
    return findings, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--prov", required=True)
    ap.add_argument("--health", required=True)
    ap.add_argument("--expect-mode", default=None)
    ap.add_argument("--expect-tasks", type=int, default=None)
    a = ap.parse_args()
    harness, bad_h = parse_jsonl(a.results)
    prov, bad_p = parse_jsonl(a.prov)
    health_all, bad_he = parse_jsonl(a.health)
    # health fetch failures are gaps, not regressions — but a large gap rate is observability debt
    fetch_err = sum(1 for hh in health_all if "fetch_error" in hh)
    health = [hh for hh in health_all if "fetch_error" not in hh]
    findings, counts = reconcile(harness, prov, health, a.expect_mode, expect_tasks=a.expect_tasks)
    if fetch_err > max(5, len(health) // 10):
        findings.append(("FAIL_OBSERVABILITY", f"health fetch failures {fetch_err} vs {len(health)} samples"))
    counts["health_fetch_errors"] = fetch_err
    if bad_h or bad_p or bad_he:
        findings.append(("FAIL_OBSERVABILITY", f"unparseable lines h={bad_h} p={bad_p} he={bad_he}"))
    verdict = "PASS" if not findings else "FAIL"
    print(json.dumps(dict(verdict=verdict, counts=counts,
                          findings=[list(f) for f in findings]), indent=1))
    sys.exit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main()
