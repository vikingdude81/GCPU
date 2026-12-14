"""Adjudicator fault-injection tests for soak_oracle.reconcile (a2d6 review fix 3).

Each test injects exactly one fault into an otherwise-PASS scenario and asserts
the fault's taxonomy label appears (and for the clean control, that no finding
appears at all). Run: python3 test_soak_oracle.py
"""
import hashlib
import sys
from soak_oracle import reconcile

MODE = "userns"


def outh(want):
    return hashlib.sha256((want + "\n").encode()).hexdigest()


def clean():
    harness = [dict(tid=1, expected="125250", calls=2, status="finished", final="...125250...", exact_match=True),
               dict(tid=2, expected="143", calls=1, status="finished", final="...143...", exact_match=True)]
    prov = [dict(event="canary", kind="jail_exec", ok=True, pid=100, mode=MODE),
            dict(task=1, call=1, call_uid="1:1", mode=MODE, result_published=True, truncated=False, pub_len=9,
                 exit=0, killed=False, out_sha256=outh("125250")),
            dict(task=1, call=2, call_uid="1:2", mode=MODE, result_published=True, truncated=False, pub_len=9,
                 exit=0, killed=False, out_sha256=outh("125250")),
            dict(task=2, call=1, call_uid="1:3", mode=MODE, result_published=True, truncated=False, pub_len=3,
                 exit=0, killed=False, out_sha256=outh("143"))]
    health = [dict(jail_restarts=0, tool_execution_ready=True, jail_canary_gen_match=True, jail_mode=MODE)]
    return harness, prov, health


def labels(findings):
    return {f[0] for f in findings}


def check(name, findings, want=None, want_none=None):
    ls = labels(findings)
    if want and want not in ls:
        print(f"FAIL {name}: expected {want} in {findings}")
        return 1
    if want_none and want_none in ls:
        print(f"FAIL {name}: unexpected {want_none}")
        return 1
    print(f"ok   {name}")
    return 0


def main():
    rc = 0
    h, p, he = clean()
    f, c = reconcile(h, p, he, MODE)
    rc += check("clean control PASSes", f, want_none="FAIL_MISSING_EXECUTION")
    if f:
        print("FAIL clean control produced findings:", f)
        rc += 1

    # fault: task ran calls but zero published records -> missing execution
    h, p, he = clean()
    p = [r for r in p if r.get("task") != 2]
    rc += check("deleted record", reconcile(h, p, he, MODE)[0], want="FAIL_MISSING_EXECUTION")

    # fault: unpublished record (publish crashed after execution)
    h, p, he = clean()
    p[1]["result_published"] = False
    rc += check("unpublished", reconcile(h, p, he, MODE)[0], want="FAIL_RESULT_PUBLICATION")

    # fault: truncation shorter than the expected answer
    h, p, he = clean()
    p[3].update(truncated=True, pub_len=2)
    rc += check("answer-hiding truncation", reconcile(h, p, he, MODE)[0], want="FAIL_RESULT_PUBLICATION")

    # fault: harmless truncation (pub_len still >= len(expected)) must NOT fail publication
    h, p, he = clean()
    p[3].update(truncated=True, pub_len=50)
    rc += check("benign truncation not a publication fault",
                reconcile(h, p, he, MODE)[0], want_none="FAIL_RESULT_PUBLICATION")

    # fault: published count != api calls (silent extra/dup)
    h, p, he = clean()
    p.append(dict(task=2, call=2, mode=MODE, result_published=True, truncated=False, pub_len=3))
    rc += check("duplicate call record", reconcile(h, p, he, MODE)[0], want="FAIL_OBSERVABILITY")

    # fault: orphan provenance (record for unknown task)
    h, p, he = clean()
    p.append(dict(task=99, call=1, mode=MODE, result_published=True, truncated=False, pub_len=3))
    rc += check("orphan record", reconcile(h, p, he, MODE)[0], want="FAIL_OBSERVABILITY")

    # fault: no canary at all (component "green" but tool path unproven)
    h, p, he = clean()
    p = [r for r in p if r.get("event") != "canary"]
    rc += check("missing canary", reconcile(h, p, he, MODE)[0], want="FAIL_OBSERVABILITY")

    # fault: two canaries with same pid after a claimed restart (generation ambiguity)
    h, p, he = clean()
    p.append(dict(event="canary", kind="jail_exec", ok=True, pid=100, mode=MODE))
    rc += check("duplicate canary pid", reconcile(h, p, he, MODE)[0], want="FAIL_OBSERVABILITY")

    # fault: failed canary present
    h, p, he = clean()
    p.append(dict(event="canary", kind="jail_exec", ok=False, pid=101, mode=MODE))
    rc += check("failed canary", reconcile(h, p, he, MODE)[0], want="FAIL_OBSERVABILITY")

    # fault: stale canary generation at final health (worker restarted, old pid)
    h, p, he = clean()
    he.append(dict(jail_restarts=0, tool_execution_ready=True, jail_canary_gen_match=False, jail_mode=MODE))
    rc += check("canary gen mismatch at end", reconcile(h, p, he, MODE)[0], want="FAIL_OBSERVABILITY")

    # fault: worker restart during soak
    h, p, he = clean()
    he.append(dict(jail_restarts=1, tool_execution_ready=True, jail_canary_gen_match=True, jail_mode=MODE))
    rc += check("restart", reconcile(h, p, he, MODE)[0], want="FAIL_RESTART")

    # fault: readiness regresses mid-run
    h, p, he = clean()
    he.append(dict(jail_restarts=0, tool_execution_ready=False, jail_canary_gen_match=True, jail_mode=MODE))
    rc += check("readiness regression", reconcile(h, p, he, MODE)[0], want="FAIL_READINESS_REGRESSION")

    # fault: jail mode drift in provenance (fallback leaked into userns soak)
    h, p, he = clean()
    p[2]["mode"] = "jail_fallback"
    rc += check("mode drift", reconcile(h, p, he, MODE)[0], want="FAIL_CONFIG_DRIFT")

    # fault: health mode drift across timeline
    h, p, he = clean()
    he.append(dict(jail_restarts=0, tool_execution_ready=True, jail_canary_gen_match=True, jail_mode="jail_fallback"))
    rc += check("health mode drift", reconcile(h, p, he, MODE)[0], want="FAIL_CONFIG_DRIFT")

    # fault: zero health samples
    h, p, he = clean()
    rc += check("no health samples", reconcile(h, p, [], MODE)[0], want="FAIL_OBSERVABILITY")

    # ---- strengthened-contract injections (ChatGPT 2026-12-13 audit) ----
    # fault: near-miss answer containment (expected 142, actual 1420-style)
    h, p, he = clean()
    h[1]["final"] = "the output is 1430"   # contains '143' as substring only
    rc += check("near-miss answer 1430 for 143", reconcile(h, p, he, MODE)[0], want="FAIL_EXACT_ANSWER")

    # fault: registered task total not met (99 of 100)
    h, p, he = clean()
    rc += check("task total 2 < expected 3",
                reconcile(h, p, he, MODE, expect_tasks=3)[0], want="FAIL_OBSERVABILITY")

    # fault: correct answer but ZERO tool calls (model hallucinated the answer)
    h, p, he = clean()
    h[1]["calls"] = 0
    p = [r for r in p if r.get("task") != 2]
    rc += check("correct answer, zero executions", reconcile(h, p, he, MODE)[0], want="FAIL_MISSING_EXECUTION")

    # fault: published result whose command exited nonzero
    h, p, he = clean()
    p[3]["exit"] = 1
    rc += check("nonzero exit published", reconcile(h, p, he, MODE)[0], want="FAIL_TOOL_EXECUTION")

    # fault: duplicate call id with otherwise matching shape
    h, p, he = clean()
    p.append(dict(p[3]))
    rc += check("duplicate call id", reconcile(h, p, he, MODE)[0], want="FAIL_OBSERVABILITY")

    # fault: task status other than finished
    h, p, he = clean()
    h[1]["status"] = "timeout"
    rc += check("task not finished", reconcile(h, p, he, MODE)[0], want="FAIL_AGENT_LIVENESS")

    # fault: health sample missing a required field
    h, p, he = clean()
    he.append(dict(jail_restarts=0, tool_execution_ready=True, jail_canary_gen_match=True))
    rc += check("health missing required field", reconcile(h, p, he, MODE)[0], want="FAIL_OBSERVABILITY")

    # fault: published output bytes do not hash to the expected answer
    h, p, he = clean()
    p[3]["out_sha256"] = hashlib.sha256(b"999\n").hexdigest()
    rc += check("out_sha256 mismatch vs expected", reconcile(h, p, he, MODE)[0], want="FAIL_RESULT_PUBLICATION")

    print("RESULT:", "ALL PASS" if rc == 0 else f"{rc} FAILURES")
    sys.exit(1 if rc else 0)


if __name__ == "__main__":
    main()
