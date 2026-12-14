"""Soak reconciliation oracle (a2d6 review fix 3).

INDEPENDENT of the system under test: the oracle's truth is what the HARNESS
observed (task ids, api-reported call counts, exact expected answers) plus raw
provenance records it re-parses itself. It never trusts a component's own
"delivered/ok" summary line. Incomplete provenance can NEVER count as pass
(FAIL_OBSERVABILITY).

Usage:
  python3 soak_oracle.py --results harness.jsonl --prov jail.jsonl \
      --health health.jsonl [--expect-mode userns]

Taxonomy labels (verdict = "PASS" only if findings list is empty):
  FAIL_MISSING_EXECUTION    harness task/call with no published prov record
  FAIL_RESULT_PUBLICATION   unpublished record, or truncation that could hide
                            the expected answer (len(expected) > pub_len)
  FAIL_OBSERVABILITY        orphan/duplicate records, call-count mismatch,
                            missing/failed/duplicate-pid canary, unparseable
                            provenance line
  FAIL_RESTART              jail_restarts > 0 during the run
  FAIL_READINESS_REGRESSION tool_execution_ready or gen_match went false after
                            the warmup sample
  FAIL_CONFIG_DRIFT         provenance mode differs from --expect-mode
"""
import argparse
import json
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


def reconcile(harness, prov, health, expect_mode=None, warmup=True):
    """harness: [{tid, expected, calls, status, final}]  prov: jail.jsonl recs
    health: [/health samples]  -> (findings list, counts dict)."""
    findings, counts = [], {}
    canaries = [r for r in prov if r.get("event") == "canary"]
    calls = [r for r in prov if r.get("event") != "canary"]

    tids = {str(r["tid"]) for r in harness}
    # ---- call-level provenance vs harness task view ----
    by_task = {}
    for r in calls:
        by_task.setdefault(str(r.get("task")), []).append(r)
    harness_calls = 0
    for h in harness:
        want = str(h["tid"])
        recs = by_task.get(want, [])
        pub = [r for r in recs if r.get("result_published") is True]
        unp = [r for r in recs if r.get("result_published") is not True]
        harness_calls += h.get("calls") or 0
        if (h.get("calls") or 0) > 0 and not pub:
            findings.append(("FAIL_MISSING_EXECUTION", f"task {want} api_calls={h.get('calls')} published=0"))
        if unp:
            findings.append(("FAIL_RESULT_PUBLICATION", f"task {want} unpublished={len(unp)}"))
        # api call count vs published count: exact or never PASS (observation gap)
        if pub and (h.get("calls") is not None) and len(pub) != h["calls"]:
            findings.append(("FAIL_OBSERVABILITY",
                             f"task {want} api_calls={h['calls']} published={len(pub)}"))
        for r in pub:  # truncation could silently hide the answer
            exp = str(h.get("expected", ""))
            if r.get("truncated") is True and exp and (r.get("pub_len") or 0) < len(exp):
                findings.append(("FAIL_RESULT_PUBLICATION",
                                 f"task {want} pub_len={r.get('pub_len')} < len(expected)={len(exp)}"))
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
                  canaries=len(canaries), exact=sum(1 for h in harness if h.get("exact_match")))
    return findings, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--prov", required=True)
    ap.add_argument("--health", required=True)
    ap.add_argument("--expect-mode", default=None)
    a = ap.parse_args()
    harness, bad_h = parse_jsonl(a.results)
    prov, bad_p = parse_jsonl(a.prov)
    health_all, bad_he = parse_jsonl(a.health)
    # health fetch failures are gaps, not regressions — but a large gap rate is observability debt
    fetch_err = sum(1 for hh in health_all if "fetch_error" in hh)
    health = [hh for hh in health_all if "fetch_error" not in hh]
    findings, counts = reconcile(harness, prov, health, a.expect_mode)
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
