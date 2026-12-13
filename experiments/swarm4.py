import json, urllib.request, threading, time, sys
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8841

def post(port, prompt):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/agent/tasks", method="POST",
                               headers={"content-type": "application/json"},
                               data=json.dumps({"prompt": prompt}).encode())
    with urllib.request.urlopen(r, timeout=30) as resp:
        d = json.loads(resp.read().decode())
    return port, d.get("task_id") or d["id"]

def poll(port, tid):
    t0 = time.time()
    d = {}
    while time.time() - t0 < 150:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/agent/tasks/{tid}", timeout=15) as resp:
                d = json.loads(resp.read().decode())
        except Exception as e:
            time.sleep(3); continue
        if (d.get("status") or d.get("state")) == "finished":
            return dict(port=port, tid=tid, final=(d.get("final") or "")[:130].replace("\n"," "),
                        turns=d.get("turns"), calls=d.get("calls"),
                        placements=d.get("placements"),
                        wall=round(time.time()-t0, 2))
        time.sleep(3)
    return dict(port=port, tid=tid, status="timeout", turns=d.get("turns"))

P_A = 'Use bash to run exactly this command and report its exact output: python3 -c "print(37**7)"'
P_B = 'Use bash to run exactly this command and report its exact output: python3 -c "print(sum(range(1,501)))"'
P_C = 'Use bash to run exactly this command and report its exact output: python3 -c "print(len([x for x in range(1000) if x%7==0]))"'
P_D = 'Use bash to run exactly this command and report its exact output: python3 -c "print(2**53-1)"'

# ground truth (recomputed 2026-12-13; the 125025/142 scoring slip came from
# trusting final text without asserting these — see A2-D4 review corrigendum)
EXPECTED = {
    P_A: "94931877133",
    P_B: "125250",
    P_C: "143",
    P_D: "9007199254740991",
}

pairs = []
for port, p in ((PORT, P_A), (PORT, P_B), (PORT, P_C), (PORT, P_D)):
    pr, tid = post(port, p)
    pairs.append((pr, tid, p))
    print("posted", pr, tid)
res = {}
def run(pr, tid, p):
    res[(pr, tid)] = poll(pr, tid)
th = [threading.Thread(target=run, args=(pr, tid, p)) for pr, tid, p in pairs]
t0 = time.time()
[t.start() for t in th]
[t.join() for t in th]
print(f"total wall {time.time()-t0:.2f}s")
exact = 0
for pr, tid, p in pairs:
    r = res[(pr, tid)]
    want = EXPECTED[p]
    # assertion: the exact expected number must appear in the reported final
    ok = want in (r.get("final") or "")
    r["expected"] = want
    r["exact_match"] = ok
    exact += ok
    print(r)
print(f"ASSERT {exact}/4 exact")
sys.exit(0 if exact == 4 else 1)
