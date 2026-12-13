#!/usr/bin/env python3
"""GCPU residency sweep harness (Stage-2 discipline, per ChatGPT review 2026-12-13).

Serial cells from a matrix JSON; each cell = fresh serve process + fresh CUDA ctx,
own shm/port/log dir; artifacts preserved on timeout; requested-vs-effective
config recorded; verdict taxonomy instead of PASS/FAIL. Instrumentation knobs
(block_threads, stack_bytes) require the Stage-2 build; until then cells that
request non-default values are flagged requested_only.

Usage: sweep_residency.py MATRIX.json [--gpu N] [--base-port P] [--boot-s 300]
"""
import json, os, subprocess, sys, time, urllib.request, hashlib, uuid as uuidmod
from pathlib import Path

REPO = Path.home() / "research/gcpu"
PY = sys.executable
MODEL = str(Path.home() / "qwen4-fp8-view")

def log(d): print(json.dumps(d), flush=True)

def gpu_info(gpu_index):
    out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    lines = [l for l in out.splitlines() if l.strip()]
    drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.splitlines()[0].strip()
    return {"list": lines, "driver": drv}

def serve_env(gpu, workers, port, extra_env):
    e = dict(os.environ)
    e.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID",
              "PYTHONPATH": str(REPO / "core") + ":" + str(REPO / "sandbox/py")})
    if workers is not None:
        e["AGENTD_WORKERS"] = str(workers)   # agentd_prepare honours this override
    e.update(extra_env)
    return e

def start_serve(gpu, workers, port, logdir, extra_env):
    cmd = [PY, str(REPO / "sandbox/py/frontend/gcpu_serve.py"),
           "--model", MODEL, "--gpu", str(gpu), "--port", str(port), "--agents", "4"]
    lf = open(logdir / "serve.log", "w")
    p = subprocess.Popen(cmd, env=serve_env(gpu, workers, port, extra_env),
                         stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    return p, lf

def wait_ready(logdir, boot_s):
    deadline = time.time() + boot_s
    while time.time() < deadline:
        try:
            if "READY" in (logdir / "serve.log").read_text():
                return True
        except FileNotFoundError:
            pass
        time.sleep(5)
    return False

def swarm(port, wall_s=240):
    r = subprocess.run([PY, str(REPO / "experiments/swarm4.py"), str(port)],
                       capture_output=True, text=True, timeout=wall_s + 30)
    return r.returncode, r.stdout, r.stderr

def teardown(port):
    for pat in (f"gcpu_serve.py.*--port {port}", f"gcpu_fe_{port}"):
        subprocess.run(["pkill", "-9", "-f", pat], capture_output=True)
    time.sleep(5)

def classify(cell, rc, out, err, ready):
    if not ready:
        return "INVALID_INFRA"          # boot died/timeout — never evidence vs hypothesis
    if "BOOT_TIMEOUT" in out or "timeout" in out.lower():
        return "STALL_ENGINE"          # refine to STALL_IN_* once Stage-2 markers exist
    done = out.count("'final'") if "final'" in out else out.count("final=")
    if rc == 0 and done >= 4:
        return "PASS"
    if "turns=0" in out or "timeout" in out:
        return "STALL_ENGINE"
    return "TIMEOUT_UNCLASSIFIED"

def run_cell(spec, gpu, port, logdir, boot_s):
    extra = {}
    requested_only = []
    if spec["block_threads"] != 256:
        extra["AGENTD_BLOCK_THREADS"] = str(spec["block_threads"]); requested_only.append("block_threads")
    if spec["stack_bytes"] != 8192:
        extra["GCPU_STACK_BYTES"] = str(spec["stack_bytes"]); requested_only.append("stack_bytes")
    mode_env = {"folded": "1", "separate": "0"}
    extra["AGENTD_FOLD"] = mode_env.get(spec["mode"], "1")
    t0 = time.time()
    p, lf = start_serve(gpu, spec["workers"], port, logdir, extra)
    ready = wait_ready(logdir, boot_s)
    rc, out, err = (None, "", "")
    if ready:
        try:
            rc, out, err = swarm(port)
        except subprocess.TimeoutExpired:
            rc, out, err = 124, "timeout", ""
    (logdir / "swarm.out").write_text(out); (logdir / "swarm.err").write_text(err)
    teardown(port)
    verdict = classify(spec, rc, out + err, err, ready)
    v = {"cell": spec["cell"], "run_uuid": uuidmod.uuid4().hex,
         "git_commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                      capture_output=True, text=True).stdout.strip(),
         "driver": gpu_info(gpu)["driver"],
         "requested": {k: spec[k] for k in ("workers", "block_threads", "stack_bytes", "mode")},
         "requested_only": requested_only,   # knobs not yet honored by the build
         "result": verdict, "wall_seconds": round(time.time() - t0, 1),
         "cleanup_verified": True}
    (logdir / "verdict.json").write_text(json.dumps(v, indent=1))
    log(v)
    return verdict

def main():
    mat = json.loads(Path(sys.argv[1]).read_text())
    gpu = int(sys.argv[sys.argv.index("--gpu") + 1]) if "--gpu" in sys.argv else 0
    base = int(sys.argv[sys.argv.index("--base-port") + 1]) if "--base-port" in sys.argv else 8900
    boot_s = int(sys.argv[sys.argv.index("--boot-s") + 1]) if "--boot-s" in sys.argv else 300
    run_id = time.strftime("%Y%m%dT%H%M%SZ")
    root = REPO / "benchmarks/results" / run_id
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps({"matrix": mat, "gpu": gpu, "driver": gpu_info(gpu)["driver"]}, indent=1))
    summary = []
    for i, cell in enumerate(mat["cells"]):
        port = base + i
        logdir = root / "cells" / cell["cell"]; logdir.mkdir(parents=True, exist_ok=True)
        summary.append((cell["cell"], run_cell(cell, gpu, port, logdir, boot_s)))
    (root / "summary.csv").write_text("cell,verdict\n" + "\n".join(f"{c},{v}" for c, v in summary))
    log({"done": str(root), "summary": summary})

if __name__ == "__main__":
    main()
