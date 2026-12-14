"""Host side of agentd (csrc/agentd.cu): start it inside the engine's boot process, submit agent tasks, read
the event stream, and answer jail requests (the only host work in the agent loop).

Region /dev/shm/<name>: AgdCtrl (4 KiB), task slots, event slots, jail request slots, jail response slots.
Layouts mirror the C structs in agentd.cu.
"""
import ctypes
import json
import mmap
import os
import struct
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.environ.get("GCPU_AGENTD_LIB") or os.path.join(HERE, "..", "csrc", "libsbx_agentd.so")   # override: a dev build

# AgdCtrl
C32 = dict(magic=0, version=4, max_agents=8, think=12, ntask=16, task_bytes=20, nev=24, ev_bytes=28, njail=32,
           jail_bytes=36, lane=40, state=44, stop=48, nworkers=52, gpu_only=56)
C64 = dict(task_tail=64, task_head=72, ev_tail=80, ev_head=88, jq_tail=96, jq_head=104, jr_tail=112, jr_head=120,
           heartbeat=128, stat=136, cancel_tail=264, cancel_head=272, cancel_ids=280, approve_tail=536,
           approve_head=544, approve=552)
STATS = ["turns", "calls", "gpu", "jail", "net", "denied", "invalid", "tasks_done", "tool_cycles", "encode_cycles",
         "jobs", "want_overwrites", "job_cycles", "py_calls", "py_instr", "py_ns"]
TASK_HDR = 1104          # AgdTask
EV_HDR = 48              # AgdEvent
JQ_HDR = JR_HDR = 40     # AgdJailReq / AgdJailRes
EV_KIND = {1: "TURN", 2: "CALL", 3: "RESULT", 4: "FINAL", 5: "ERROR", 6: "STATS", 7: "FILE", 8: "DELETED", 9: "WSDONE",
           10: "ASK"}
PLACE = {0: "GPU", 1: "JAIL", 2: "NET", 3: "HOSTFS", 4: "DEVICE", 5: "INVALID"}
VERDICT = {0: "allow", 1: "deny", 2: "ask"}
TOOL_NAMES = ["bash", "read", "write", "edit", "glob", "grep", "list", "todowrite", "webfetch", "skill", "task", "powershell",
              "unknown"]

PROFILES = {   # gpu, jail, net, hostfs, device, attended, max_calls, max_jail, max_net, max_turns
    "default": (1, 1, 1, 0, 0, 0, 200, 100, 50, 40),
    "attended": (1, 0, 0, 0, 0, 1, 200, 100, 50, 40),    # GPU only, the user approves each host command or fetch
    "offline": (1, 1, 0, 0, 0, 0, 200, 100, 0, 40),
    "gpu-only": (1, 0, 0, 0, 0, 0, 200, 0, 0, 40),
}
DEFAULT_ALLOW = "huggingface.co,*.huggingface.co,hf.co,*.hf.co,pypi.org,files.pythonhosted.org,github.com,*.github.com,*.githubusercontent.com,registry.npmjs.org"


def prepare(engine_shm_ptr, name, tok_path, agents=4, think=0, ino=16384, data=64 << 20, arena=64 << 20, turn_tokens=32768):
    """Boot process, after the engine region exists and BEFORE its resident loop is launched (allocations and
    copies would wait for an idle device afterwards). Returns (lib, handle, lane); then call launch()."""
    L = ctypes.CDLL(LIB)
    L.agentd_prepare.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32,
                                 ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    L.agentd_launch.argtypes = [ctypes.c_void_p]
    h = ctypes.c_void_p()
    lane = L.agentd_prepare(engine_shm_ptr, name.encode(), tok_path.encode(), agents, think, ino, data, arena, turn_tokens,
                            ctypes.byref(h))
    if lane < 0:
        raise RuntimeError("agentd_prepare failed")
    return L, h, lane


def fold(started, engine_lib, engine_handle):
    """Instead of launch(): add agentd's persistent kernel to the engine's resident graph (before the engine's
    launch), so one graph launch starts the whole system. Call mark_running(started) after the engine launch."""
    L, h, lane = started
    engine_lib.gcpu_engine_graph.restype = ctypes.c_void_p
    engine_lib.gcpu_engine_graph.argtypes = [ctypes.c_void_p]
    engine_lib.gcpu_engine_reinstantiate.argtypes = [ctypes.c_void_p]
    L.agentd_fold.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    L.agentd_mark_running.argtypes = [ctypes.c_void_p]
    if L.agentd_fold(h, engine_lib.gcpu_engine_graph(engine_handle)) != 0:
        raise RuntimeError("agentd_fold failed")
    if engine_lib.gcpu_engine_reinstantiate(engine_handle) != 0:
        raise RuntimeError("engine reinstantiate failed: " + engine_lib.gcpu_engine_error().decode())
    return started


def mark_running(started):
    L, h, lane = started
    L.agentd_mark_running(h)
    return started


def launch(started):
    """After the engine's loop is launched: start the agentd kernel (non-blocking stream)."""
    L, h, lane = started
    if L.agentd_launch(h) != 0:
        raise RuntimeError("agentd_launch failed")
    return started


class Region:
    def __init__(self, name, wait_s=600):
        path = "/dev/shm/" + name
        t0 = time.time()
        while True:
            try:
                fd = os.open(path, os.O_RDWR)
                if os.fstat(fd).st_size > 4096:
                    break
                os.close(fd)
            except FileNotFoundError:
                pass
            if time.time() - t0 > wait_s:
                raise TimeoutError("no agentd region " + path)
            time.sleep(0.1)
        self.mm = mmap.mmap(fd, os.fstat(fd).st_size)
        os.close(fd)
        while self.g32("magic") != 0x44474741 or self.g32("state") != 1:
            if time.time() - t0 > wait_s:
                raise TimeoutError("agentd not running")
            time.sleep(0.1)
        self.ntask, self.task_bytes = self.g32("ntask"), self.g32("task_bytes")
        self.nev, self.ev_bytes = self.g32("nev"), self.g32("ev_bytes")
        self.njail, self.jail_bytes = self.g32("njail"), self.g32("jail_bytes")
        self.task_off = 4096
        self.ev_off = self.task_off + self.ntask * self.task_bytes
        self.jq_off = self.ev_off + self.nev * self.ev_bytes
        self.jr_off = self.jq_off + self.njail * self.jail_bytes

    def g32(self, k):
        return struct.unpack_from("<I", self.mm, C32[k])[0]

    def g64(self, k):
        return struct.unpack_from("<Q", self.mm, C64[k])[0]

    def s64(self, k, v):
        struct.pack_into("<Q", self.mm, C64[k], v)

    def stats(self):
        v = struct.unpack_from("<%dQ" % len(STATS), self.mm, C64["stat"])
        return dict(zip(STATS, v), heartbeat=self.g64("heartbeat"))

    def stop(self):
        struct.pack_into("<I", self.mm, C32["stop"], 1)

    WMON_OFF = 1064            # AgdCtrl.wmon[64]: {u32 agent, u16 kind, u16 aux, u64 t_start, u64 t_progress} (24 B)
    CMON_OFF = 1064 + 64 * 24  # AgdCtrl.cmon[32]: {u32 state, phase, pc, pad, u64 icount} (cvm slots)
    WKIND = {0: "idle", 1: "job", 2: "python3", 3: "cc"}

    def workers(self):
        """What each agentd worker is doing now (the mapped mirror): agent slot, kind, job or pyvm/cvm slot, and
        how long since the job started / since its last progress (s, by the GPU's %globaltimer)."""
        out = []
        n = self.g32("nworkers")
        rows = [struct.unpack_from("<IHHQQ", self.mm, self.WMON_OFF + 24 * i) for i in range(n)]
        now = max([r[4] for r in rows] + [0])
        for i, (agent, kind, aux, t0, tp) in enumerate(rows):
            out.append(dict(worker=i + 1, kind=self.WKIND.get(kind, kind), agent=agent, aux=aux,
                            busy_s=round((now - t0) / 1e9, 1) if kind and t0 else 0.0,
                            since_progress_s=round((now - tp) / 1e9, 1) if kind and tp else 0.0))
        return out

    def cvm_slots(self, n=32):
        return [dict(zip(("state", "phase", "pc", "pad", "icount"), struct.unpack_from("<IIIIQ", self.mm, self.CMON_OFF + 24 * i)))
                for i in range(n)]


def ws_image(files):
    b = [struct.pack("<I", len(files))]
    for p, d in files.items():
        # "\x00skills/..." entries go to the read-only /skills namespace, everything else under /workspace
        pb = ("/" + p[1:] if p.startswith("\x00") else "/workspace/" + p.lstrip("/")).encode()
        b += [struct.pack("<I", len(pb)), pb, struct.pack("<I", len(d)), d]
    return b"".join(b)


class Client:
    """Submit tasks and read events (one client process per region)."""

    def __init__(self, name):
        self.r = Region(name)
        self.ev_head = self.r.g64("ev_head")

    def submit(self, task_id, prompt_ids, files, profile="default", allow=DEFAULT_ALLOW, max_new=2048, prefix_len=0,
               skills=None, temperature=0.0, seed=0):
        """prefix_len: leading prompt ids that are the system + tools prefix (subagents reuse it);
        skills: {name: SKILL.md text} loaded read-only at /skills/<name>/SKILL.md;
        temperature/seed: sampling parameters (0.0 = greedy; packed into AgdTask.sample)."""
        files = dict(files)
        for name, text in (skills or {}).items():
            files["\x00skills/%s/SKILL.md" % name] = text.encode() if isinstance(text, str) else text
        r = self.r
        tail = r.g64("task_tail")
        while tail - r.g64("task_head") >= r.ntask:
            time.sleep(0.01)
        off = r.task_off + (tail % r.ntask) * r.task_bytes
        img = ws_image(files)
        body = struct.pack("<%di" % len(prompt_ids), *prompt_ids) + img
        assert TASK_HDR + len(body) <= r.task_bytes, "task too large"
        al = allow.encode()[:1023]
        t_milli = min(0xFFFF, max(0, int(round(float(temperature) * 1000.0))))
        sample = (((int(seed) & 0xFFFF) << 16) | t_milli) if (t_milli or seed) else 0
        hdr = struct.pack("<QQ10IIIIIII", 0, task_id, *PROFILES[profile], max_new, len(prompt_ids), len(img), len(al),
                          prefix_len, sample)
        r.mm[off: off + len(hdr)] = hdr
        r.mm[off + 80: off + 80 + len(al)] = al
        r.mm[off + TASK_HDR: off + TASK_HDR + len(body)] = body
        struct.pack_into("<Q", r.mm, off, tail + 1)          # seq last
        r.s64("task_tail", tail + 1)

    def cancel(self, task_id):
        """End a task (and its subagents): a generating agent stops now, one waiting on the jail or a subagent when
        that returns. The task still exports its workspace; its events end with ERROR, WSDONE, STATS."""
        r = self.r
        tail = r.g64("cancel_tail")
        while tail - r.g64("cancel_head") >= 32:
            time.sleep(0.001)
        struct.pack_into("<Q", r.mm, C64["cancel_ids"] + 8 * (tail % 32), task_id)
        r.s64("cancel_tail", tail + 1)

    def approve(self, task_id, call, allow):
        """Answer an ASK event (attended profile): task_id as in the event (e["sub"] for a subagent, else e["task"]),
        call = e["call"]. allow: the call runs on the host (in the jail; a network call through an egress proxy that
        admits any public host); deny: the agent gets an error result and continues."""
        r = self.r
        tail = r.g64("approve_tail")
        while tail - r.g64("approve_head") >= 32:
            time.sleep(0.001)
        struct.pack_into("<QII", r.mm, C64["approve"] + 16 * (tail % 32), task_id, call, 1 if allow else 0)
        r.s64("approve_tail", tail + 1)

    def events(self):
        r = self.r
        out = []
        tail = r.g64("ev_tail")
        while self.ev_head < tail:
            off = r.ev_off + (self.ev_head % r.nev) * r.ev_bytes
            seq, task, kind, turn, call, place, verdict, ex, n, total = struct.unpack_from("<QQIIIIIiII", r.mm, off)
            if seq != self.ev_head + 1:
                break
            payload = bytes(r.mm[off + EV_HDR: off + EV_HDR + n])
            parent = (task >> 8) & ((1 << 55) - 1) if task >> 63 else None     # a subagent's events
            out.append(dict(task=parent if parent is not None else task, sub=task if parent is not None else None,
                            kind=EV_KIND.get(kind, kind), turn=turn, call=call, place=PLACE.get(place, place),
                            verdict=VERDICT.get(verdict, verdict), exit=ex, total=total, payload=payload))
            self.ev_head += 1
        r.s64("ev_head", self.ev_head)
        return out


class WorkspaceExport:
    """Assembles the workspace export a task emits when it ends (FILE chunks, DELETED paths, then WSDONE).
    feed(event) for each event of the task; done is True after WSDONE; files = {path: bytes}, modes = {path: mode},
    deleted = [paths]; summary = dict(files, deleted, bytes, dropped) from the GPU."""

    def __init__(self):
        self.files, self.modes, self.deleted, self.summary, self.done = {}, {}, [], None, False
        self._buf = {}

    def feed(self, e):
        k, pl = e["kind"], e["payload"]
        if k == "FILE":
            (pn,) = struct.unpack_from("<I", pl, 0)
            path = pl[4:4 + pn].decode("utf-8", "surrogateescape")
            size, off, mode = struct.unpack_from("<III", pl, 4 + pn)
            b = self._buf.setdefault(path, bytearray(size))
            chunk = pl[16 + pn:]
            b[off:off + len(chunk)] = chunk
            if off + len(chunk) >= size:
                self.files[path] = bytes(b)
                self.modes[path] = mode
                del self._buf[path]
        elif k == "DELETED":
            self.deleted.append(pl.decode("utf-8", "surrogateescape"))
        elif k == "WSDONE":
            f, d, n, drop = struct.unpack_from("<IIII", pl, 0)
            self.summary = dict(files=f, deleted=d, bytes=n, dropped=drop)
            self.done = True
        return self.done


def jail_worker(name, log=None, limits=None, poll_s=0.0005, threads=8, canary=True):
    """Answer agentd's jail requests with the bubblewrap jail (+ egress proxy for NET). Runs until stopped.
    Requests are copied out of their ring slot (freeing it) and run concurrently on `threads` threads, so one slow
    command (a 120 s test run) does not hold up every other agent's host calls. agentd matches each response to its
    agent by (agent, task id): responses need not come back in request order. threads=1: one call at a time."""
    import hashlib
    import sys
    import threading
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, HERE)
    import egress
    import jail
    r = Region(name)
    sock = "/tmp/agentd-%s-egress.sock" % name
    eg = egress.Egress(sock, log_path=(log + ".egress") if log else None)
    lim = dict(wall_s=120, cpu_s=120, disk="1g")
    lim.update(limits or {})
    jl_off, jl_net = jail.Jail(limits=lim), jail.Jail(net_sock=sock, limits=lim)
    mode = "userns" if jl_off.userns else "jail_fallback"
    pub, logl = threading.Lock(), threading.Lock()
    any_net = {}
    _wseq = 0                                                  # monotonic wlog sequence (server-side record ids)

    def wlog(rec):                                           # one provenance record per line (A2-D5)
        if not log:
            return
        try:
            with logl, open(log, "a") as f:
                nonlocal _wseq
                rec = dict(rec)
                rec.setdefault("call_uid", "%d:%d" % (os.getpid(), _wseq))  # server-issued unique record id (reliability audit 2026-12-13): agent-provided call index is NOT unique (model may repeat it)
                _wseq += 1
                f.write(json.dumps(rec) + "\n")
        except Exception as ex:  # noqa: BLE001
            print("jail_worker: log:", repr(ex), file=sys.stderr, flush=True)

    def jail_any():                                       # approved network calls: any public host
        if "j" not in any_net:
            sock_any = "/tmp/agentd-%s-egress-any.sock" % name
            egress.Egress(sock_any, allow=["*"], log_path=(log + ".egress") if log else None)
            any_net["j"] = jail.Jail(net_sock=sock_any, limits=lim)
        return any_net["j"]

    def serve(task, agent, call, tool, place, cmd, files):
        t0 = time.time()
        approved, place = bool(place & 0x100), place & 0xFF
        net = place == 2
        jnet = jail_any() if approved and net else jl_net
        tname = TOOL_NAMES[tool] if tool < len(TOOL_NAMES) else "unknown"
        if tname == "webfetch":
            run = "curl -sSL --max-time 30 --max-filesize 5000000 -A gcpu-agent " + _sq(cmd)
            res = jnet.run("exec 2>&1; " + run, files={}, shell="/bin/bash")
            res["changed"], res["deleted"] = {}, []
        elif tname != "bash":                             # e.g. PowerShell the GPU shell declined: no pwsh on the host
            res = dict(out="Error: this %s command is not supported in the GPU sandbox, and the host has no %s." % (tname, tname),
                       exit=1, killed=False, changed={}, deleted=[])
        else:
            res = (jnet if net else jl_off).run("exec 2>&1; cd /workspace; " + cmd, files=files, shell="/bin/bash")
        pub_out = publish(task, agent, call, res)          # last step that may fail: exactly one answer per call
        outb_ = res["out"].encode("utf-8", "replace")      # execution provenance per invocation (A2-D5 item 1)
        wlog(dict(t=time.time(), task=task, call=call, agent=agent, tool=tname, net=net, approved=approved,
                  mode=mode, place=place, cmd=cmd[:300], exit=res["exit"], killed=res["killed"],
                  out_len=len(outb_), out_sha256=hashlib.sha256(outb_).hexdigest(),   # hash of ORIGINAL command output
                  pub_len=len(pub_out), pub_sha256=hashlib.sha256(pub_out).hexdigest(),  # hash of what the ring slot got
                  truncated=len(pub_out) < len(outb_),     # publish() clipped output to the response slot
                  wall=round(time.time() - t0, 3), result_published=True,
                  changed=len(res["changed"]), deleted=len(res["deleted"]), files_in=len(files)))

    def publish(task, agent, call, res):
        outb = res["out"].encode("utf-8", "replace")
        if res["killed"]:
            outb += b"\n(command timed out)"
        ch = [struct.pack("<I", len(res["changed"]))]
        for path, d in res["changed"].items():
            pb = path.encode("utf-8", "surrogateescape")
            ch += [struct.pack("<I", len(pb)), pb, struct.pack("<I", len(d)), d]
        dl_ = [struct.pack("<I", len(res["deleted"]))]
        for path in res["deleted"]:
            pb = path.encode("utf-8", "surrogateescape")
            dl_ += [struct.pack("<I", len(pb)), pb]
        chb, dlb = b"".join(ch), b"".join(dl_)
        room = r.jail_bytes - JR_HDR - len(chb) - len(dlb)
        outb = outb[:max(0, room)]
        with pub:                                         # one response slot at a time
            rtail = r.g64("jr_tail")
            while rtail - r.g64("jr_head") >= r.njail:
                time.sleep(poll_s)
            ro = r.jr_off + (rtail % r.njail) * r.jail_bytes
            r.mm[ro + JR_HDR: ro + JR_HDR + len(outb)] = outb
            q = ro + JR_HDR + len(outb)
            r.mm[q: q + len(chb)] = chb
            r.mm[q + len(chb): q + len(chb) + len(dlb)] = dlb
            struct.pack_into("<QQIIiIII", r.mm, ro, 0, task, agent, call, res["exit"] if res["exit"] is not None else -1,
                             len(outb), len(chb), len(dlb))
            struct.pack_into("<Q", r.mm, ro, rtail + 1)
            r.s64("jr_tail", rtail + 1)
        return outb                                         # what actually landed in the ring slot (may be truncated)

    def serve_safe(*a):
        try:
            serve(*a)
        except Exception as ex:  # noqa: BLE001 - one failed call must not stop the worker, nor leave its agent waiting
            print("jail_worker: request failed:", repr(ex), file=sys.stderr, flush=True)
            try:
                res = dict(out="Error: the host could not run this call (%s)." % type(ex).__name__,
                           exit=1, killed=False, changed={}, deleted=[])
                publish(a[0], a[1], a[2], res)
                wlog(dict(t=time.time(), task=a[0], call=a[2], agent=a[1], mode=mode, exit=1, killed=False,
                          out_len=len(res["out"]), out_sha256=hashlib.sha256(res["out"].encode()).hexdigest(),
                          result_published=True, infra_error=repr(ex)[:200]))
            except Exception as ex2:  # noqa: BLE001
                wlog(dict(t=time.time(), task=a[0], call=a[2], agent=a[1], mode=mode, result_published=False,
                          infra_error=repr(ex2)[:200]))
                print("jail_worker: could not answer:", repr(ex2), file=sys.stderr, flush=True)

    if canary:                                             # A2-D5 item 2: startup jail canary through the real
        t0 = time.time()                                   # pipeline, before any agent sees the tool as available
        try:
            cr = jl_off.run('exec 2>&1; cd /workspace; python3 -c "print(7919 * 104729)"', files={}, shell="/bin/bash")
            cout = (cr["out"] or "").strip()
            cok = cr["exit"] == 0 and cout == "829348951"
        except Exception as ex:  # noqa: BLE001
            cr, cout, cok = dict(exit=None), repr(ex), False
        rec = dict(event="canary", kind="jail_exec", t=time.time(), canary=True, ok=cok, exit=cr["exit"], out=cout[:80],
                   mode=mode, wall=round(time.time() - t0, 3), pid=os.getpid(), gen=os.getpid())  # pid doubles as worker generation id
        print(json.dumps(rec), flush=True)
        wlog(rec)
        if not cok:
            print("jail_worker: CANARY FAILED: tool subsystem UNVERIFIED — soak/acceptance runs must be "
                  "labelled INVALID_INFRA until this passes", file=sys.stderr, flush=True)

    pool = ThreadPoolExecutor(max_workers=max(1, threads))
    head = r.g64("jq_head")
    idle = 0
    while r.g32("state") == 1:
        if r.g64("jq_tail") <= head:
            idle += 1                                     # back off while idle (0.5 ms -> 20 ms)
            time.sleep(min(poll_s * (1 + idle // 64), 0.02))
            continue
        idle = 0
        off = r.jq_off + (head % r.njail) * r.jail_bytes
        seq, task, agent, call, tool, place, cmd_len, ws_len = struct.unpack_from("<QQIIIIII", r.mm, off)
        if seq != head + 1:
            time.sleep(poll_s)
            continue
        p = off + JQ_HDR
        cmd = bytes(r.mm[p: p + cmd_len]).decode("utf-8", "replace")
        p += cmd_len
        nf = struct.unpack_from("<I", r.mm, p)[0]
        p += 4
        files = {}
        for _ in range(nf):
            pl = struct.unpack_from("<I", r.mm, p)[0]; p += 4
            path = bytes(r.mm[p: p + pl]).decode("utf-8", "surrogateescape"); p += pl
            dl = struct.unpack_from("<I", r.mm, p)[0]; p += 4
            files[path] = bytes(r.mm[p: p + dl]); p += dl
        head += 1
        r.s64("jq_head", head)                            # copied out: the request slot is free again
        if threads <= 1:
            serve_safe(task, agent, call, tool, place, cmd, files)
        else:
            pool.submit(serve_safe, task, agent, call, tool, place, cmd, files)
    pool.shutdown(wait=False)


def _sq(s):
    return "'" + s.replace("'", "'\\''") + "'"


if __name__ == "__main__":
    import sys
    jail_worker(sys.argv[1], log=sys.argv[2] if len(sys.argv) > 2 else None)
