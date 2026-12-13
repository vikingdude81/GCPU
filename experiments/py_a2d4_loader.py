#!/usr/bin/env python3
"""py_a2d4_loader.py — A2-D4 CORRECTED host loader for the liveness reproducer.

Implements the fixes required by docs/reviews/chatgpt-a2d4-review-2026-12-13.md:
  * smlog readback sized from the symbol's actual byte size (no hardcoded 64)
  * independent g_release_persistent / g_stop_graph controls
  * single-writer bodies (1-block nodes), disjoint work buffers
  * deterministic iteration target + prologue/epilogue sentinels
  * persistent enter/exit counters + per-stream completion events
  * external timeout on the final graph sync (no unbounded synchronize)
  * topology arms: cond | static | stream (D3.4)
  * LMEM arms: --stack-bytes / --lmem-resize-max, actual limits recorded
  * provenance: cubin sha256, driver version, device name in RESULT json

Run: python py_a2d4_loader.py <cubin> [--blocks N] [--threads 128|256]
         [--mode cond|static|stream] [--iters 100] [--body light|heavy]
         [--window 15] [--sync-timeout 15] [--stack-bytes 0]
         [--lmem-resize-max] [--no-release] [--device 0]
"""
import argparse, ctypes, hashlib, json, sys, time
import numpy as np
from cuda.bindings import driver, runtime

def ck(res):
    err = res[0]
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver error: {err}")
    if len(res) == 1:
        return None
    return res[1] if len(res) == 2 else res[1:]

def parse():
    p = argparse.ArgumentParser()
    p.add_argument("cubin")
    p.add_argument("--blocks", type=int, default=0)
    p.add_argument("--threads", type=int, default=256, choices=[128, 256])
    p.add_argument("--mode", default="cond", choices=["cond", "static", "stream"])
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--body", default="light", choices=["light", "heavy"])
    p.add_argument("--window", type=int, default=15)
    p.add_argument("--sync-timeout", type=int, default=15)
    p.add_argument("--stack-bytes", type=int, default=0, help="0 = leave driver default")
    p.add_argument("--lmem-resize-max", action="store_true")
    p.add_argument("--no-release", action="store_true")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--graph-first", action="store_true", help="launch graph before persistent kernel (D3.7)")
    return p.parse_args()

def main():
    a = parse()
    cub_bytes = open(a.cubin, "rb").read()
    sha = hashlib.sha256(cub_bytes).hexdigest()

    drv = None
    # set primary-ctx flags BEFORE context creation if requested
    if a.lmem_resize_max:
        runtime.cudaSetDevice(a.device)
        ck(driver.cuDevicePrimaryCtxSetFlags(a.device,
             driver.CUctx_flags.CU_CTX_LMEM_RESIZE_TO_MAX))
    ck(runtime.cudaSetDevice(a.device))
    ck(runtime.cudaFree(0))  # init primary ctx
    drv = ck(driver.cuDriverGetVersion())
    dev = ck(driver.cuDeviceGet(a.device))
    sms = ck(driver.cuDeviceGetAttribute(
        driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev))
    name = ck(runtime.cudaGetDeviceProperties(a.device)).name
    if isinstance(name, bytes):
        name = name.decode()
    stack_lim = ck(driver.cuCtxGetLimit(driver.CUlimit.CU_LIMIT_STACK_SIZE))
    if a.stack_bytes:
        ck(driver.cuCtxSetLimit(driver.CUlimit.CU_LIMIT_STACK_SIZE, a.stack_bytes))
        stack_lim = ck(driver.cuCtxGetLimit(driver.CUlimit.CU_LIMIT_STACK_SIZE))
    print(f"device={name} SMs={sms} driver={drv} ctx_stack_limit={stack_lim} "
          f"blocks={a.blocks} threads={a.threads} mode={a.mode} iters={a.iters} "
          f"body={a.body} sha256={sha[:16]}", flush=True)

    mod = ck(driver.cuModuleLoadData(cub_bytes))
    fP  = ck(driver.cuModuleGetFunction(mod, f"persistent{a.threads}".encode()))
    f1  = ck(driver.cuModuleGetFunction(mod, b"body1"))
    f2  = ck(driver.cuModuleGetFunction(mod, b"body2"))
    f3  = ck(driver.cuModuleGetFunction(mod, b"body_heavy" if a.body == "heavy" else b"body3"))
    f3p = ck(driver.cuModuleGetFunction(mod, b"body3_plain"))
    fpro= ck(driver.cuModuleGetFunction(mod, b"prologue"))
    fepi= ck(driver.cuModuleGetFunction(mod, b"epilogue"))

    def global_dptr(sym):
        ptr, nbytes = ck(driver.cuModuleGetGlobal(mod, sym))
        return ptr, int(nbytes)

    d_iters, sz_iters   = global_dptr(b"g_iters")
    d_rem,   _          = global_dptr(b"g_remaining")
    d_stopg, _          = global_dptr(b"g_stop_graph")
    d_relp,  sz_relp    = global_dptr(b"g_release_persistent")
    d_pro,   _          = global_dptr(b"g_prologue")
    d_epi,   _          = global_dptr(b"g_epilogue")
    d_pent,  _          = global_dptr(b"g_persist_enter")
    d_pexit, _          = global_dptr(b"g_persist_exit")
    d_smlog, sz_smlog   = global_dptr(b"g_smlog")
    assert sz_iters >= 4 and sz_relp >= 4
    max_blocks_dev = sz_smlog // 4
    if a.blocks > max_blocks_dev:
        raise RuntimeError(f"blocks {a.blocks} > smlog capacity {max_blocks_dev}")

    regP = ck(driver.cuFuncGetAttribute(
        driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, fP))
    reg3 = ck(driver.cuFuncGetAttribute(
        driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f3))
    try:
        loc3 = ck(driver.cuFuncGetAttribute(
            driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f3))
    except Exception:
        loc3 = -1
    print(f"persistent REG={regP}  body({a.body}) REG={reg3} LOCAL={loc3}", flush=True)

    poll = ck(driver.cuStreamCreate(driver.CUstream_flags.CU_STREAM_NON_BLOCKING))

    def set_i32(dptr, val):
        buf = np.array([val], dtype=np.int32)
        ck(driver.cuMemcpyHtoDAsync(dptr, buf.ctypes.data, 4, poll))
        ck(driver.cuStreamSynchronize(poll))

    def get_i32(dptr):
        buf = np.zeros(1, dtype=np.int32)
        ck(driver.cuMemcpyDtoHAsync(buf.ctypes.data, dptr, 4, poll))
        ck(driver.cuStreamSynchronize(poll))
        return int(buf[0])

    # init control state
    for dptr in (d_iters, d_stopg, d_pro, d_epi, d_pent, d_pexit):
        set_i32(dptr, 0)
    set_i32(d_relp, 0)
    set_i32(d_rem, a.iters)

    ctx = ck(driver.cuDevicePrimaryCtxRetain(dev))
    ck(driver.cuCtxSetCurrent(ctx))

    keepalive = []  # graph kernelParams must outlive instantiation+launch
    def kparams(handle=None):
        if handle is None:
            return None
        hval = ctypes.c_uint64(int(handle))
        parr = (ctypes.c_void_p * 2)(ctypes.addressof(hval), None)
        keepalive.append((hval, parr))
        return ctypes.addressof(parr)

    def add_knode(graph_or_child, fn, deps, handle=None):
        kp = driver.CUDA_KERNEL_NODE_PARAMS()
        kp.func = fn
        kp.ctx = ctx
        kp.gridDimX, kp.gridDimY, kp.gridDimZ = 1, 1, 1
        kp.blockDimX, kp.blockDimY, kp.blockDimZ = 256, 1, 1
        kp.sharedMemBytes = 0
        kp.kernelParams = kparams(handle)
        return ck(driver.cuGraphAddKernelNode(
            graph_or_child, deps, len(deps) if deps else 0, kp))

    gexec = None
    if a.mode in ("cond", "static"):
        graph = ck(driver.cuGraphCreate(0))
        npro = add_knode(graph, fpro, None)
        if a.mode == "cond":
            handle = ck(driver.cuGraphConditionalHandleCreate(
                graph, ctx, 1, driver.CU_GRAPH_COND_ASSIGN_DEFAULT))
            np_ = driver.CUgraphNodeParams()
            np_.type = driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_CONDITIONAL
            np_.conditional.handle = handle
            np_.conditional.ctx = ctx
            np_.conditional.type = driver.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_WHILE
            np_.conditional.size = 1
            res_add = driver.cuGraphAddNode(graph, [npro], None, 1, np_)
            if res_add[0] != driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"conditional node add failed: {res_add}")
            cond_node = res_add[-1] if len(res_add) > 1 else None
            child = np_.conditional.phGraph_out
            if isinstance(child, (list, tuple)):
                child = child[0]
            if child is None:
                raise RuntimeError("no body graph from cuGraphAddNode")
            n1 = add_knode(child, f1, None)
            n2 = add_knode(child, f2, [n1])
            add_knode(child, f3, [n2], handle)          # cond body sets the handle
            if cond_node is None:
                raise RuntimeError("cuGraphAddNode did not return the conditional node")
            add_knode(graph, fepi, [cond_node])         # epilogue runs only after WHILE exits
        else:
            prev = npro
            for _ in range(a.iters):
                n1 = add_knode(graph, f1, [prev])
                n2 = add_knode(graph, f2, [n1])
                prev = add_knode(graph, f3p, [n2])
            add_knode(graph, fepi, [prev])
        res = driver.cuGraphInstantiate(graph, 0)
        if res[0] != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"instantiate failed: {res}")
        gexec = res[-1]

    pstream = ck(driver.cuStreamCreate(0))
    gstream = ck(driver.cuStreamCreate(0))
    ev_persist = ck(driver.cuEventCreate(0))
    ev_graph   = ck(driver.cuEventCreate(0))

    def launch_persistent():
        if a.blocks > 0:
            ck(driver.cuLaunchKernel(fP, a.blocks, 1, 1, a.threads, 1, 1, 0, pstream, 0, 0))
            ck(driver.cuEventRecord(ev_persist, pstream))

    t0 = time.time()
    graph_launched = False
    if a.graph_first:  # D3.7 launch-order control
        if a.mode == "stream":
            ck(driver.cuLaunchKernel(fpro, 1, 1, 1, 256, 1, 1, 0, gstream, 0, 0))
            for _ in range(a.iters):
                ck(driver.cuLaunchKernel(f1, 1, 1, 1, 256, 1, 1, 0, gstream, 0, 0))
                ck(driver.cuLaunchKernel(f2, 1, 1, 1, 256, 1, 1, 0, gstream, 0, 0))
                ck(driver.cuLaunchKernel(f3p, 1, 1, 1, 256, 1, 1, 0, gstream, 0, 0))
            ck(driver.cuLaunchKernel(fepi, 1, 1, 1, 256, 1, 1, 0, gstream, 0, 0))
            ck(driver.cuEventRecord(ev_graph, gstream))
        else:
            ck(driver.cuGraphLaunch(gexec, gstream))
            ck(driver.cuEventRecord(ev_graph, gstream))
        graph_launched = True
        launch_persistent()
    else:
        launch_persistent()
        if a.mode == "stream":
            ck(driver.cuLaunchKernel(fpro, 1, 1, 1, 256, 1, 1, 0, gstream, 0, 0))
            for _ in range(a.iters):
                ck(driver.cuLaunchKernel(f1, 1, 1, 1, 256, 1, 1, 0, gstream, 0, 0))
                ck(driver.cuLaunchKernel(f2, 1, 1, 1, 256, 1, 1, 0, gstream, 0, 0))
                ck(driver.cuLaunchKernel(f3p, 1, 1, 1, 256, 1, 1, 0, gstream, 0, 0))
            ck(driver.cuLaunchKernel(fepi, 1, 1, 1, 256, 1, 1, 0, gstream, 0, 0))
            ck(driver.cuEventRecord(ev_graph, gstream))
        else:
            ck(driver.cuGraphLaunch(gexec, gstream))
            ck(driver.cuEventRecord(ev_graph, gstream))

    def ev_done(ev):
        return driver.cuEventQuery(ev)[0] == driver.CUresult.CUDA_SUCCESS

    # ---- progress poll ----
    last, stalls, stalled = -1, 0, False
    for t in range(a.window):
        time.sleep(1)
        it = get_i32(d_iters)
        gdone = ev_done(ev_graph)
        print(f"t={t:2d}s iters={it}{' (FLAT)' if it == last else ''}"
              f"{' [graph-done]' if gdone else ''}", flush=True)
        if gdone:
            stalled = False if it > 0 else stalled
            break
        stalls = stalls + 1 if it == last else 0
        last = it
        if stalls >= 3:
            stalled = True
            break
    before_release = get_i32(d_iters)

    # ---- independent release of persistent blocks only ----
    recovered = False
    if stalled and not a.no_release:
        set_i32(d_relp, 1)
        print("release: g_release_persistent=1 (graph stop NOT requested)", flush=True)
        for t in range(10):
            time.sleep(1)
            it = get_i32(d_iters)
            print(f"post t={t:2d}s iters={it}", flush=True)
            if it > before_release:
                recovered = True
                break

    # ---- if still not done, ask the WHILE to exit, then bounded sync ----
    graph_completed = ev_done(ev_graph)
    if not graph_completed:
        set_i32(d_stopg, 1)  # only affects cond bodies
        deadline = time.time() + a.sync_timeout
        while time.time() < deadline:
            if ev_done(ev_graph):
                graph_completed = True
                break
            time.sleep(0.5)

    persistent_exited = (a.blocks == 0) or ev_done(ev_persist)
    if not persistent_exited:
        set_i32(d_relp, 1)   # make sure we tear down
        deadline = time.time() + 10
        while time.time() < deadline:
            if ev_done(ev_persist):
                persistent_exited = True
                break
            time.sleep(0.5)

    # ---- GPU-free probe ----
    gpu_free = False
    probe_failed = None
    try:
        pstream2 = ck(driver.cuStreamCreate(0))
        ev = ck(driver.cuEventCreate(0))
        ck(driver.cuLaunchKernel(f1, 1, 1, 1, 256, 1, 1, 0, pstream2, 0, 0))
        ck(driver.cuEventRecord(ev, pstream2))
        deadline = time.time() + 10
        while time.time() < deadline:
            if driver.cuEventQuery(ev)[0] == driver.CUresult.CUDA_SUCCESS:
                gpu_free = True
                break
            time.sleep(0.5)
    except Exception as e:
        probe_failed = str(e)

    # ---- final counters ----
    fin = dict(
        iters=get_i32(d_iters), remaining=get_i32(d_rem),
        prologue=get_i32(d_pro), epilogue=get_i32(d_epi),
        persist_enter=get_i32(d_pent), persist_exit=get_i32(d_pexit))
    nsm = min(max_blocks_dev, max(a.blocks, 1))
    smlog = np.zeros(nsm, dtype=np.int32)
    ck(driver.cuMemcpyDtoH(smlog.ctypes.data, d_smlog, 4 * nsm))
    smids = sorted(set(int(s) for s in smlog if s > 0))

    target = a.iters
    it = fin["iters"]
    if graph_completed:
        if it == 0:
            verdict = "SILENT_ZERO_COMPLETED"          # anomaly (review §4)
        elif it >= target and fin["remaining"] <= 0:
            verdict = "OK_EXACT" if not stalled else "OK_AFTER_RELEASE"
        else:
            verdict = "PARTIAL_COMPLETED"              # stop requested mid-run
    else:
        verdict = "STALL_THEN_RECOVERED" if recovered else "STALL_PERMANENT"

    result = dict(
        device=name, sms=sms, driver=drv, sha256=sha, cubin=a.cubin,
        mode=a.mode, blocks=a.blocks, threads=a.threads, body=a.body,
        target=target, wall_s=round(time.time() - t0, 2),
        stalled_at_window=stalled, recovered_after_release=recovered,
        graph_completed=graph_completed, persistent_exited=persistent_exited,
        gpu_free_probe=gpu_free, probe_error=probe_failed,
        ctx_stack_limit=stack_lim, lmem_resize_max=a.lmem_resize_max,
        graph_first=a.graph_first,
        reg_persistent=regP, reg_body=reg3, local_body=loc3,
        unique_sms=len(smids), smids=smids, **fin, verdict=verdict)
    print("RESULT " + json.dumps(result), flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
