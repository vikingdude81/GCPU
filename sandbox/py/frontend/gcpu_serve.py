"""gcpu_serve: one command that boots GCPU on a GPU and serves it over HTTP (127.0.0.1 only).

  1. boot the engine with agentd (python -m gcpu_core.boot ... --agentd N), or --attach to a running one;
  2. SIGSTOP the boot process (from here on the engine and agentd run on the GPU alone) and start the host jail
     worker (the only host code in the agent loop: it runs the calls that need a real process);
  3. serve:
       GET  /v1/models
       POST /v1/chat/completions                 OpenAI-compatible, streaming or not, tools (own engine lane)
       POST /v1/agent/tasks                      {prompt, repo, ref?, profile?, max_new?, skills?} -> {id}
       GET  /v1/agent/tasks/{id}                 status, turns, calls by placement, final answer
       GET  /v1/agent/tasks/{id}/events          SSE: TURN / CALL / RESULT / FINAL / ERROR / STATS
       GET  /v1/agent/tasks/{id}/diff            workspace export as a git diff (?format=json, ?binary=1)
       POST /v1/agent/tasks/{id}/cancel          best effort (see agent_api.AgentService.cancel)
       DELETE /v1/agent/tasks/{id}               forget an ended task, remove its clone
       GET  /v1/gcpu/stats                       engine + agentd counters, host CPU of boot / server / jail worker

usage:
  gcpu_serve.py --model FP8_VIEW --gpu 0 --port 8811 --agents 8
  gcpu_serve.py --attach gcpu_fe_dev --model FP8_VIEW --port 8811        # engine booted earlier with that --shm
  gcpu_serve.py --boot-only --model FP8_VIEW --gpu 0 --shm gcpu_fe_dev   # boot, print READY, leave it running
Stop with SIGINT/SIGTERM: the server stops agentd, the jail worker and the engine it booted, and removes its
/dev/shm regions (an attached engine is resumed (SIGCONT) and left running).
"""
import argparse
import asyncio
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SBX_PY = os.path.dirname(HERE)
SBX = os.path.dirname(SBX_PY)
CORE = os.path.join(os.path.dirname(SBX), "core")
for _p in (HERE, SBX_PY, CORE):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def log(**kw):
    print(json.dumps(dict(kw, t=round(time.time(), 3))), flush=True)


def cpu_s(pid, children=False):
    """utime + stime (all threads) of a process in seconds (children=True: of its waited-for children: git, the
    bwrap jails); None if it is gone."""
    try:
        f = open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()
        k = 13 if children else 11
        return (int(f[k]) + int(f[k + 1])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, TypeError):
        return None


def proc_state(pid):
    if pid is None:
        return None
    try:
        return open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()[0]
    except (OSError, TypeError):
        return None


def _pdeathsig(sig):
    def f():
        import ctypes
        ctypes.CDLL("libc.so.6").prctl(1, sig)       # PR_SET_PDEATHSIG: do not outlive the server
    return f


def boot_args(a):
    adapter = a.adapter
    if adapter == "auto":
        adapter = "vllm32" if "qwen4" in os.path.basename(a.model.rstrip("/")).lower() else "vllm"
    spec = ["--spec-mtp", str(a.spec_mtp)] if (adapter == "vllm32" and a.spec_mtp > 0) else []
    return ["--adapter", adapter, "--dtype", "bfloat16", "--slots", str(a.agents + a.api_slots),
            "--max-model-len", str(a.max_model_len), "--decode-buckets", a.decode_buckets, "--gpu-mem", str(a.gpu_mem),
            "--agentd", str(a.agents)] + spec + (["--agentd-gpu-only"] if a.gpu_only else []) + \
        (["--agentd-python", a.python] if a.python else []) + (["--agentd-py-cubin", a.py_cubin] if a.py_cubin else []) + \
        shlex.split(a.boot_extra)


def boot_engine(a, shm, log_dir, keep=False, timeout_s=1800):
    """Start gcpu_core.boot on --gpu; wait for READY. Returns (Popen, ready dict)."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), PYTHONPATH=CORE)
    out_p, err_p = os.path.join(log_dir, "boot.out"), os.path.join(log_dir, "boot.log")
    cmd = [sys.executable, "-m", "gcpu_core.boot", "--model", a.model, "--shm", shm] + boot_args(a)
    log(event="booting", gpu=a.gpu, shm=shm, cmd=" ".join(cmd[1:]), log=err_p)
    p = subprocess.Popen(cmd, env=env, cwd=CORE, stdout=open(out_p, "w"), stderr=open(err_p, "w"),
                         stdin=subprocess.DEVNULL, start_new_session=True,
                         preexec_fn=None if keep else _pdeathsig(signal.SIGKILL))
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        for line in open(out_p):
            if line.startswith("{") and '"READY"' in line:
                return p, json.loads(line)
        if p.poll() is not None:
            raise RuntimeError("boot failed (rc=%s):\n%s" % (p.returncode, open(err_p).read()[-4000:]))
        time.sleep(1)
    p.kill()
    raise RuntimeError("boot timed out")


def find_boot_pid(shm):
    key = ("--shm\x00" + shm + "\x00").encode()
    for x in os.listdir("/proc"):
        if x.isdigit():
            try:
                if key in open("/proc/%s/cmdline" % x, "rb").read() and b"gcpu_core.boot" in open("/proc/%s/cmdline" % x, "rb").read():
                    return int(x)
            except OSError:
                pass
    return None


class Runtime:
    """The processes this server owns or attached to, and their shutdown."""

    def __init__(self, a):
        self.a = a
        self.shm = a.attach or a.shm or ("gcpu_fe_%d" % a.port)
        self.agd = self.shm + "-agentd"
        self.owned = not a.attach
        self.boot = None                 # Popen (owned) or None
        self.boot_pid = None
        self.ready = None
        self.jail = None
        self.cpu0 = {}
        self.t_ready = None
        self.lane = None
        self.agents = None
        self.jail_restarts = 0
        self._down = False

    def start(self):
        a = self.a
        os.makedirs(a.log_dir, exist_ok=True)
        if self.owned:
            if os.path.exists("/dev/shm/" + self.shm):
                raise SystemExit("/dev/shm/%s exists (an engine with this tag?); use --attach or another --shm" % self.shm)
            self.boot, self.ready = boot_engine(a, self.shm, a.log_dir)
            self.boot_pid = self.boot.pid
            log(event="ready", pid=self.boot_pid, kv_gib=self.ready.get("kv_gib"), kv_blocks=self.ready.get("kv_blocks"),
                gpu_mem_gib=self.ready.get("gpu_mem_gib"), agentd=self.ready.get("agentd"),
                load_s=self.ready.get("load_s"), capture_s=self.ready.get("capture_s"))
        else:
            self.boot_pid = find_boot_pid(self.shm)
            if self.boot_pid is None:
                raise SystemExit("no gcpu_core.boot process with --shm %s" % self.shm)
            log(event="attached", pid=self.boot_pid, shm=self.shm)
        if not a.no_freeze:
            os.kill(self.boot_pid, signal.SIGSTOP)     # engine + agentd are GPU-only from here on
            for _ in range(50):
                if proc_state(self.boot_pid) == "T":
                    break
                time.sleep(0.02)
            time.sleep(0.2)
        self.t_ready = time.time()
        self.cpu0["boot"] = cpu_s(self.boot_pid)
        if not a.no_jail_worker and not a.gpu_only:     # GPU-only: there is no host jail at all
            self._spawn_jail()
            threading.Thread(target=self._supervise_jail, name="jail-supervisor", daemon=True).start()

    def _spawn_jail(self):
        """The host jail worker (agentd_host.jail_worker via jail_compat), its output in <log-dir>/jail.out."""
        a = self.a
        jlog = os.path.join(a.log_dir, "jail.jsonl")
        out = open(os.path.join(a.log_dir, "jail.out"), "a")
        self.jail = subprocess.Popen([sys.executable, os.path.join(HERE, "jail_compat.py"), self.agd, jlog],
                                     env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), stdin=subprocess.DEVNULL,
                                     stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                                     preexec_fn=_pdeathsig(signal.SIGTERM))
        out.close()
        log(event="jail_worker", pid=self.jail.pid, log=jlog, out=os.path.join(a.log_dir, "jail.out"))

    def _supervise_jail(self):
        """Restart the jail worker if it dies (e.g. jail.py being edited): agentd's jail requests wait meanwhile; a
        request the dead worker had taken but not answered is answered by the next worker (the ring head only
        advances after the answer)."""
        k = 0
        while not self._down:
            time.sleep(1)
            if self._down or self.jail is None or self.jail.poll() is None:
                continue
            self.jail_restarts += 1
            delay = min(30, 2 * 2 ** k)
            k += 1
            log(event="warn", msg="jail worker exited (rc=%s); restarting in %d s" % (self.jail.returncode, delay))
            time.sleep(delay)
            if not self._down:
                self._spawn_jail()

    def jail_profile(self):
        try:
            for line in reversed(open(os.path.join(self.a.log_dir, "jail.out")).read().splitlines()):
                if '"seccomp"' in line:
                    return json.loads(line)["seccomp"]
        except (OSError, ValueError):
            pass
        return None

    def jail_canary(self):
        """Last canary record from jail.out (agentd_host.jail_worker prints it at startup)."""
        try:
            for line in reversed(open(os.path.join(self.a.log_dir, "jail.out")).read().splitlines()):
                if '"event": "canary"' in line:
                    return json.loads(line)
        except (OSError, ValueError):
            pass
        return None

    def mark_serving(self):
        """CPU baselines once the HTTP server is up (startup work - imports, tokenizer load - is reported apart)."""
        self.cpu0["server"] = cpu_s(os.getpid())
        self.cpu0["server_children"] = cpu_s(os.getpid(), True)
        if self.jail is not None:
            self.cpu0["jail"] = cpu_s(self.jail.pid)

    def cpu(self):
        d = dict(boot_pid=self.boot_pid, boot_state=proc_state(self.boot_pid),
                 boot_cpu_s_since_ready=_sub(cpu_s(self.boot_pid), self.cpu0.get("boot")),
                 server_pid=os.getpid(), server_cpu_s=_sub(cpu_s(os.getpid()), 0),
                 server_cpu_s_since_serving=_sub(cpu_s(os.getpid()), self.cpu0.get("server")),
                 server_children_cpu_s=_sub(cpu_s(os.getpid(), True), self.cpu0.get("server_children")),
                 uptime_s=round(time.time() - self.t_ready, 1) if self.t_ready else None)
        if self.jail is not None:
            d.update(jail_pid=self.jail.pid, jail_cpu_s=cpu_s(self.jail.pid), jail_children_cpu_s=cpu_s(self.jail.pid, True),
                     jail_alive=self.jail.poll() is None, jail_restarts=self.jail_restarts, jail_seccomp=self.jail_profile())
        return d

    def shutdown(self):
        if self._down:
            return
        self._down = True
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        a = self.a
        log(event="shutdown", owned=self.owned, cpu=self.cpu())
        if self.agents is not None:
            try:
                if self.owned:
                    self.agents.cl.r.stop()             # agentd's kernel ends; the jail worker sees state != running
            except Exception as ex:  # noqa: BLE001
                log(event="warn", msg="agentd stop: %r" % ex)
            self.agents.close(remove_dirs=not a.keep_work)
        if self.jail is not None:
            _terminate(self.jail.pid, self.jail)
        if self.boot_pid:
            try:
                os.kill(self.boot_pid, signal.SIGCONT)
            except ProcessLookupError:
                pass
        if self.lane is not None:
            try:
                self.lane.close(stop_engine=self.owned)
            except Exception as ex:  # noqa: BLE001
                log(event="warn", msg="lane close: %r" % ex)
        elif self.owned and self.boot_pid:
            try:
                from gcpu_core import abi
                c = abi.Client(self.shm, wait_s=5)
                c.stop_engine()
                c.close()
            except Exception as ex:  # noqa: BLE001
                log(event="warn", msg="engine stop: %r" % ex)
        if self.owned and self.boot is not None:
            try:
                self.boot.wait(timeout=90)
            except subprocess.TimeoutExpired:
                log(event="warn", msg="boot process did not exit; SIGKILL %d" % self.boot.pid)
                self.boot.kill()
                self.boot.wait(timeout=30)
            for n in (self.shm, self.agd):
                try:
                    os.unlink("/dev/shm/" + n)
                except FileNotFoundError:
                    pass
            try:
                os.unlink("/tmp/agentd-%s-egress.sock" % self.agd)
            except OSError:
                pass
        log(event="stopped")


def _sub(x, y):
    return None if x is None or y is None else round(x - y, 3)


def _terminate(pid, popen=None, wait_s=10):
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if popen is not None and popen.poll() is not None:
            return
        time.sleep(0.1)
    try:
        os.kill(pid, signal.SIGKILL)
        if popen is not None:
            popen.wait(timeout=5)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass


def create_app(rt, chat, agents, model_name, auth=None):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
    from openai_api import BadRequest
    from agent_api import TaskError
    from auth import AuthRegistry

    auth = auth or AuthRegistry(None)
    app = FastAPI(title="GCPU", docs_url=None, redoc_url=None, openapi_url=None)

    def err(code, msg, etype="invalid_request_error"):
        return JSONResponse({"error": {"message": msg, "type": etype, "code": code}}, status_code=code)

    def who(req: Request):
        return auth.authenticate(req.headers.get("authorization"), req.headers.get("x-api-key"))

    @app.get("/v1/models")
    async def models(request: Request):
        if who(request) is None:
            return err(401, "missing or invalid API key", "authentication_error")
        return {"object": "list", "data": [{"id": model_name, "object": "model", "created": int(rt.t_ready or 0),
                                            "owned_by": "gcpu", "max_model_len": rt.a.max_model_len}]}

    @app.get("/health")
    async def health():
        c = rt.jail_canary()                                # component health (A2-D5 item 2): a green engine
        jail_alive = rt.jail is not None and rt.jail.poll() is None   # must never imply a working tool path
        # a2d6 review: the canary (kind=jail_exec) is only valid for the generation that emitted it — after a
        # jail-worker restart the stale record must NOT gate readiness green (pid match = current generation).
        gen_ok = bool(c and jail_alive and c.get("pid") == rt.jail.pid)
        return {"ok": True, "auth_enabled": auth.enabled,
                "engine_ready": rt.t_ready is not None, "agentd_ready": rt.t_ready is not None,
                "jail_ready": c is not None, "jail_mode": c["mode"] if c else None,
                "jail_canary_ok": bool(c and c.get("ok")), "jail_canary_gen_match": gen_ok,
                "jail_canary_pid": c.get("pid") if c else None, "jail_alive": jail_alive,
                "jail_restarts": rt.jail_restarts,
                "tool_execution_ready": bool(gen_ok and c and c.get("ok"))}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        if who(request) is None:
            return err(401, "missing or invalid API key", "authentication_error")
        loop = asyncio.get_running_loop()
        try:
            body = await request.json()
        except ValueError:
            return err(400, "body is not JSON")
        try:
            p = await loop.run_in_executor(None, chat.prepare, body)
        except BadRequest as ex:
            return err(ex.code, str(ex))
        if p["stream"]:
            async def gen():
                try:
                    async for s in chat.stream(p, loop):
                        yield s
                except BadRequest as ex:
                    yield "data: " + json.dumps({"error": {"message": str(ex), "type": "invalid_request_error"}}) + "\n\n"
            return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
        try:
            return await chat.complete(p, loop)
        except BadRequest as ex:
            return err(ex.code, str(ex))

    @app.post("/v1/agent/tasks")
    async def create_task(request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key", "authentication_error")
        loop = asyncio.get_running_loop()
        try:
            body = await request.json()
        except ValueError:
            return err(400, "body is not JSON")
        if not isinstance(body, dict):
            return err(400, "body must be an object")
        req_prof = body.get("profile") or agents.default_profile
        if req_prof not in p.profiles:
            return err(403, f"profile {req_prof!r} is not permitted for tenant {p.tenant!r}", "permission_error")
        active_own = sum(1 for x in agents.tasks.values() if x.owner == p.tenant and not x.terminal())
        if active_own >= p.max_tasks:
            return err(429, f"tenant task quota exceeded ({p.max_tasks})", "rate_limit_error")
        body = dict(body, _tenant=p.tenant)
        try:
            t = await loop.run_in_executor(None, agents.create, body)
        except TaskError as ex:
            return err(ex.code, str(ex))
        except (ValueError, TypeError) as ex:
            return err(400, str(ex))
        return JSONResponse(t.summary(full=False) | {"skipped_files": [dict(path=p, reason=r) for p, r in t.skipped[:200]]},
                            status_code=201)

    @app.get("/v1/agent/tasks")
    async def list_tasks(request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key", "authentication_error")
        return {"data": [t.summary(full=False) for t in agents.tasks.values() if auth.check_owner(p, t.owner)]}

    def get_task(tid, principal):
        try:
            t = agents.tasks.get(int(tid))
        except ValueError:
            return None
        if t is None or not auth.check_owner(principal, t.owner):
            return None
        return t

    @app.get("/v1/agent/tasks/{tid}")
    async def task(tid: str, request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key", "authentication_error")
        t = get_task(tid, p)
        return t.summary() if t else err(404, "no such task")

    @app.get("/v1/agent/tasks/{tid}/events")
    async def task_events(tid: str, request: Request, start: int = 0):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key", "authentication_error")
        t = get_task(tid, p)
        if t is None:
            return err(404, "no such task")
        lei = request.headers.get("last-event-id")
        i = int(lei) + 1 if lei and lei.isdigit() else start
        loop = asyncio.get_running_loop()

        async def gen():
            nonlocal i
            while True:
                ev = asyncio.Event()
                t.waiters.append((loop, ev))
                while i < len(t.events):
                    e = t.events[i]
                    yield "id: %d\nevent: %s\ndata: %s\n\n" % (i, e["kind"], json.dumps(e, ensure_ascii=False))
                    i += 1
                if t.terminal():
                    yield "event: done\ndata: %s\n\n" % json.dumps(t.summary(full=False), ensure_ascii=False)
                    return
                try:
                    await asyncio.wait_for(ev.wait(), 15)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/v1/agent/tasks/{tid}/diff")
    async def task_diff(tid: str, request: Request, format: str = "text", binary: int = 0):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key", "authentication_error")
        t = get_task(tid, p)
        if t is None:
            return err(404, "no such task")
        loop = asyncio.get_running_loop()
        try:
            d = await loop.run_in_executor(None, agents.diff, t, bool(binary))
        except TaskError as ex:
            return err(ex.code, str(ex))
        if format == "json":
            return d
        return PlainTextResponse(d["diff"], media_type="text/x-diff")

    @app.post("/v1/agent/tasks/{tid}/cancel")
    async def task_cancel(tid: str, request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key", "authentication_error")
        t = get_task(tid, p)
        if t is None:
            return err(404, "no such task")
        ok = agents.cancel(t)
        return {"id": str(t.id), "cancel_sent": ok, "status": t.status}

    @app.delete("/v1/agent/tasks/{tid}")
    async def task_delete(tid: str, request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key", "authentication_error")
        t = get_task(tid, p)
        if t is None:
            return err(404, "no such task")
        try:
            agents.delete(t)
        except TaskError as ex:
            return err(ex.code, str(ex))
        return {"id": str(t.id), "deleted": True}

    @app.get("/v1/gcpu/stats")
    async def gstats(request: Request):
        if who(request) is None:
            return err(401, "missing or invalid API key", "authentication_error")
        return dict(cpu=rt.cpu(), engine=chat.lane.c.stats(), agentd=agents.cl.r.stats(), api=chat.stats,
                    api_active=chat.lane.active(), tasks=len(agents.tasks))

    return app


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model directory (FP8 view); its tokenizer-compat/ is used")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--port", type=int, default=8811)
    ap.add_argument("--agents", type=int, default=8, help="agentd agent slots")
    ap.add_argument("--api-slots", type=int, default=4, help="engine slots for the OpenAI API (on top of --agents)")
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--decode-buckets", default="1,2,4")
    ap.add_argument("--gpu-mem", type=float, default=0.80)
    ap.add_argument("--adapter", default="auto", choices=["auto", "vllm", "vllm32"],
                    help="engine adapter: auto (vllm32 for qwen4, vllm for standard HF models like Qwen3/Llama)")
    ap.add_argument("--api-keys", default=os.environ.get("GCPU_API_KEYS"),
                    help="enable Bearer API key auth & per-tenant isolation ('tenant:key,...' or JSON file)")
    ap.add_argument("--spec-mtp", type=int, default=0)
    ap.add_argument("--boot-extra", default="", help="more gcpu_core.boot arguments")
    ap.add_argument("--shm", default=None, help="engine region name (default gcpu_fe_<port>); agentd: <shm>-agentd")
    ap.add_argument("--attach", default=None, metavar="SHM", help="use an engine already booted with --shm SHM")
    ap.add_argument("--boot-only", action="store_true", help="boot, print READY, exit (engine keeps running)")
    ap.add_argument("--no-freeze", action="store_true", help="do not SIGSTOP the boot process")
    ap.add_argument("--no-jail-worker", action="store_true", help="another process serves agentd's jail ring")
    ap.add_argument("--python", default=os.environ.get("GCPU_PYTHON"), metavar="SNAP",
                    help="python3 on the GPU: the zygote snapshot (vm/README.md, 'python3 in agentd'); default $GCPU_PYTHON")
    ap.add_argument("--py-cubin", default=os.environ.get("GCPU_PY_CUBIN"), help="its JIT-compiled kernel (optional)")
    ap.add_argument("--gpu-only", action="store_true",
                    help="GPU-only system: boot agentd with --agentd-gpu-only, start no host jail worker, default profile "
                         "gpu-only. Calls the GPU cannot run get 'not available on this GPU system: <program>'")
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--thinking", action="store_true", help="API default: the model reasons (<think>) before answering")
    ap.add_argument("--default-max-tokens", type=int, default=8192)
    ap.add_argument("--profile", default="offline", help="default agent policy profile (default/offline/gpu-only)")
    ap.add_argument("--agent-max-new", type=int, default=4096, help="default per-turn token limit of agent tasks")
    ap.add_argument("--encoder", default="official", choices=["official", "compat"],
                    help="prompt encoder: the model's Qwen4 encoder (anti-injection; trust_remote_code from --model) or the "
                         "tokenizer-compat Jinja template")
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--work-dir", default=None, help="where task clones live (removed at exit unless --keep-work)")
    ap.add_argument("--keep-work", action="store_true")
    a = ap.parse_args(argv)
    if a.gpu_only and a.profile == "offline":
        a.profile = "gpu-only"
    tag = a.attach or a.shm or ("gcpu_fe_%d" % a.port)
    import tempfile
    a.log_dir = a.log_dir or os.path.join(tempfile.gettempdir(), "gcpu_serve-" + tag)
    a.work_dir = a.work_dir or os.path.join(a.log_dir, "work")

    if a.boot_only:
        os.makedirs(a.log_dir, exist_ok=True)
        p, ready = boot_engine(a, tag, a.log_dir, keep=True)
        print(json.dumps(dict(ready, boot_pid=p.pid)), flush=True)
        return

    def _exit(sig, frame):
        raise SystemExit(128 + sig)
    # uvicorn re-raises the signal it caught after a graceful shutdown: make SIGTERM an exception (like SIGINT),
    # so the cleanup below always runs
    signal.signal(signal.SIGTERM, _exit)
    rt = Runtime(a)
    server = None
    try:
        rt.start()
        from transformers import AutoTokenizer
        from openai_api import ChatService, EngineLane
        from agent_api import AgentService
        tokdir = os.path.join(a.model, "tokenizer-compat")
        tok_dec = AutoTokenizer.from_pretrained(tokdir)
        tok_enc = None
        if a.encoder == "official":
            # the model's own Qwen4 chat encoder: message text is encoded with allow_special=False, so text can never
            # become a control token (the Jinja template in tokenizer-compat has no such protection); same ids otherwise
            try:
                tok_enc = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
            except Exception as ex:  # noqa: BLE001
                log(event="warn", msg="official Qwen4 encoder unavailable (%r); using the tokenizer-compat template" % ex)
        if tok_enc is None:
            tok_enc = AutoTokenizer.from_pretrained(tokdir)
        log(event="tokenizer", encoder=type(tok_enc).__name__, decoder=type(tok_dec).__name__)
        enc_lock = threading.Lock()
        rt.lane = EngineLane(rt.shm)
        rt.agents = AgentService(rt.agd, tok_enc, enc_lock, rt.lane, a.work_dir, max_new=a.agent_max_new, profile=a.profile)
        name = a.served_model_name or os.path.basename(a.model.rstrip("/"))
        import uvicorn

        async def _serve():
            from auth import AuthRegistry
            auth = AuthRegistry(a.api_keys)
            chat = ChatService(rt.lane, tok_enc, tok_dec, enc_lock, name, a.max_model_len, asyncio.Semaphore(a.api_slots),
                               default_thinking=a.thinking, default_max_tokens=a.default_max_tokens)
            app = create_app(rt, chat, rt.agents, name, auth=auth)
            url = "http://127.0.0.1:%d" % a.port
            try:                                          # the console: GET /console, /console/screen.txt, POST /console/cmd
                sys.path.insert(0, os.path.dirname(HERE))
                from console.commands import Console
                from console.observe import Observer
                from console.web import install
                install(app, Console(Observer(rt.shm, gpu=str(a.gpu).split(",")[0]), api=url))
                fj = "/dev/shm/%s.frontend.json" % rt.shm
                with open(os.open(fj, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
                    json.dump(dict(url=url, console=url + "/console", pid=os.getpid()), f)
            except Exception as ex:  # noqa: BLE001 - the API works without the console
                log(event="warn", msg="console unavailable: %r" % ex)
            nonlocal server
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=a.port, log_level="warning",
                                                   timeout_keep_alive=30, timeout_graceful_shutdown=5))
            rt.mark_serving()
            log(event="serving", url="http://127.0.0.1:%d" % a.port, model=name, shm=rt.shm, agentd=rt.agd,
                lane=rt.lane.c.lane, agentd_lane=rt.agents.cl.r.g32("lane"))
            await server.serve()
        asyncio.run(_serve())
    finally:
        rt.shutdown()


if __name__ == "__main__":
    main()
