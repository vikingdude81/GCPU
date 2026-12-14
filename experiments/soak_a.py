"""Soak A harness driver (a2d6 contract): 25 batches x 4 tasks, randomized
fixtures with harness-computed ground truth. This driver does NOT judge — it
records; the verdict comes from soak_oracle.py run separately over the artifacts.

Artifacts written to --dir: soak_results.jsonl (harness truth), soak_health.jsonl
(/health timeline sampled every 5 s; failed fetches recorded as fetch_error lines).
"""
import argparse
import json
import random
import re
import threading
import time
import urllib.request

TEMPLATES = 4


def token_match(want, final):
    """strict answer match: expected must appear as a standalone alphanumeric
    token (substring containment would accept '1420' for '142')."""
    return bool(re.search(rf"(?<![0-9A-Za-z]){re.escape(want)}(?![0-9A-Za-z])", final or ""))


def gen(rng):
    t = rng.randrange(TEMPLATES)
    if t == 0:
        a, b = rng.randint(10, 99), rng.randint(3, 7)
        return (f'python3 -c "print({a}**{b})"', str(a ** b))
    if t == 1:
        n = rng.randint(200, 900)
        return (f'python3 -c "print(sum(range(1,{n})))"', str(sum(range(1, n))))
    if t == 2:
        m, k = rng.randint(500, 2000), rng.randint(3, 13)
        return (f'python3 -c "print(len([x for x in range({m}) if x%{k}==0]))"',
                str(sum(1 for x in range(m) if x % k == 0)))
    e = rng.randint(32, 62)
    return (f'python3 -c "print(2**{e}-1)"', str(2 ** e - 1))


def post(port, prompt):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/agent/tasks", method="POST",
                                 headers={"content-type": "application/json"},
                                 data=json.dumps({"prompt": "Use bash to run exactly this command "
                                                 f"and report its exact output: {prompt}"}).encode())
    with urllib.request.urlopen(req, timeout=30) as resp:
        d = json.loads(resp.read().decode())
    return d.get("task_id") or d["id"]


def poll(port, tid, limit=150):
    t0, d = time.time(), {}
    while time.time() - t0 < limit:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/agent/tasks/{tid}", timeout=15) as resp:
                d = json.loads(resp.read().decode())
        except Exception:
            time.sleep(3)
            continue
        if (d.get("status") or d.get("state")) == "finished":
            return dict(tid=tid, status="finished", final=(d.get("final") or "")[:130].replace("\n", " "),
                        turns=d.get("turns"), calls=d.get("calls"),
                        placements=d.get("placements"), wall=round(time.time() - t0, 2))
        time.sleep(3)
    return dict(tid=tid, status="timeout", turns=d.get("turns"), wall=round(time.time() - t0, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--batches", type=int, default=25)
    ap.add_argument("--tasks", type=int, default=0, help="override: ceil(tasks/4) batches, last batch partial")
    ap.add_argument("--delay", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261213)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            rec = {"t": time.time()}
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=5) as resp:
                    rec.update(json.loads(resp.read().decode()))
            except Exception as ex:
                rec.update({"fetch_error": repr(ex)[:120]})
            with open(f"{a.dir}/soak_health.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            time.sleep(5)

    sh = threading.Thread(target=sampler, daemon=True)
    sh.start()
    t0 = time.time()
    n_done = 0
    nb = (a.tasks + 3) // 4 if a.tasks else a.batches
    total = a.tasks if a.tasks else a.batches * 4
    done = 0
    with open(f"{a.dir}/soak_results.jsonl", "w") as out:
        for b in range(nb):
            batch = [(gen(rng)) for _ in range(min(4, total - done))]
            pairs = []
            for cmd, want in batch:
                tid = post(a.port, cmd)
                pairs.append((tid, cmd, want))
            res = {}
            th = [threading.Thread(target=lambda t=p[0], r=res: res.__setitem__(t, poll(a.port, t)))
                  for p in pairs]
            [x.start() for x in th]
            [x.join() for x in th]
            for tid, cmd, want in pairs:
                r = res[tid]
                r.update(prompt=cmd, expected=want, batch=b)
                r["exact_match"] = token_match(want, r.get("final") or "")
                n_done += r["exact_match"]
                out.write(json.dumps(r) + "\n")
                out.flush()
            done += len(pairs)
            print(f"batch {b+1}/{nb} exact={sum(1 for p in pairs if res[p[0]]['exact_match'])}/{len(pairs)} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)
            if b + 1 < nb:
                time.sleep(a.delay)
    stop.set()
    print(f"soak harness done: {n_done}/{total} exact, wall {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
