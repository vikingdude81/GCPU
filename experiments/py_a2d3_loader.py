#!/usr/bin/env python3
"""py_a2d3.py — Windows/Linux host driver for the a2d3 liveness reproducer.
Loads a precompiled cubin (built on X99 for sm_86/sm_89/sm_120) via the CUDA
driver API through cuda-python — no MSVC/nvcc needed on the host. Same
semantics as a2d3_repro.cu: conditional-FOREVER graph + N persistent
register-heavy blocks; SDMA-channel progress polling; reversible-release.

Run: python py_a2d3.py <cubin> <nblocks> <nthreads 128|256> [watchdog_s]
"""
import ctypes, sys, time
import numpy as np
from cuda.bindings import driver, runtime

def ck(res):
    err = res[0]
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver error: {err}")
    if len(res) == 1:
        return None
    return res[1] if len(res) == 2 else res[1:]

def main():
    cubin = sys.argv[1]
    nblocks = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    nthreads = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    window = int(sys.argv[4]) if len(sys.argv) > 4 else 15

    ck(runtime.cudaSetDevice(0))
    ck(runtime.cudaFree(0))  # init primary ctx
    dev = ck(driver.cuDeviceGet(0))
    sms = ck(driver.cuDeviceGetAttribute(driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev))
    print(f"device SMs={sms} nblocks={nblocks} nthreads={nthreads} window={window}s", flush=True)

    mod = ck(driver.cuModuleLoadData(open(cubin, "rb").read()))
    fP  = ck(driver.cuModuleGetFunction(mod, f"persistent{nthreads}".encode()))
    f1  = ck(driver.cuModuleGetFunction(mod, b"body1"))
    f2  = ck(driver.cuModuleGetFunction(mod, b"body2"))
    f3  = ck(driver.cuModuleGetFunction(mod, b"body3"))
    d_iters, _ = ck(driver.cuModuleGetGlobal(mod, b"g_iters"))
    d_stop,  _ = ck(driver.cuModuleGetGlobal(mod, b"g_stop"))
    d_smlog, _ = ck(driver.cuModuleGetGlobal(mod, b"g_smlog"))
    attrs = ck(driver.cuFuncGetAttribute(driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, fP))
    print(f"persistent{nthreads} REG={attrs}", flush=True)

    # ---- conditional WHILE graph ----
    graph = ck(driver.cuGraphCreate(0)); print('graph ok', flush=True)
    ctx = ck(driver.cuDevicePrimaryCtxRetain(dev))
    ck(driver.cuCtxSetCurrent(ctx))
    handle = ck(driver.cuGraphConditionalHandleCreate(graph, ctx, 1,
                driver.CU_GRAPH_COND_ASSIGN_DEFAULT))
    np_ = driver.CUgraphNodeParams()
    np_.type = driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_CONDITIONAL
    np_.conditional.handle = handle
    np_.conditional.ctx = ctx
    np_.conditional.type = driver.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_WHILE
    np_.conditional.size = 1; print('params ok', flush=True)
    ck(driver.cuGraphAddNode(graph, None, None, 0, np_))
    child = np_.conditional.phGraph_out
    if isinstance(child, (list, tuple)):
        child = child[0]
    if child is None:
        # fallback: locate the conditional node's child via graph introspection
        nodes = ck(driver.cuGraphGetNodes(graph))[0]
        for nd in nodes:
            ch = ck(driver.cuGraphNodeGetNodes(nd)) if False else None
        raise RuntimeError("no body graph returned from cuGraphAddNode")

    def add_child(fn, params, deps=None):
        kp = driver.CUDA_KERNEL_NODE_PARAMS()
        kp.func = fn
        kp.ctx = ctx
        kp.gridDimX, kp.gridDimY, kp.gridDimZ = 16, 1, 1
        kp.blockDimX, kp.blockDimY, kp.blockDimZ = 256, 1, 1
        kp.sharedMemBytes = 0
        kp.kernelParams = params
        res = driver.cuGraphAddKernelNode(child, deps, len(deps) if deps else 0, kp)
        return ck(res)

    print('pre n1', flush=True)
    n1 = add_child(f1, None); print('n1 ok', flush=True)
    n2 = add_child(f2, None, [n1]); print('n2 ok', flush=True)
    hval = ctypes.c_uint64(int(handle))
    parr = (ctypes.c_void_p * 2)(ctypes.addressof(hval), None)  # void** argv form
    n3 = add_child(f3, ctypes.addressof(parr), [n2]); print('n3 ok', flush=True)

    gexec = ck(driver.cuGraphInstantiate(graph, 0))[0] if False else None
    res = driver.cuGraphInstantiate(graph, 0)
    err, gexec = res[0], res[-1]
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"instantiate failed: {err} res={res}")

    pstream = ck(driver.cuStreamCreate(0))
    gstream = ck(driver.cuStreamCreate(0))
    poll    = ck(driver.cuStreamCreate(driver.CUstream_flags.CU_STREAM_NON_BLOCKING))

    if nblocks > 0:
        ck(driver.cuLaunchKernel(fP, nblocks, 1, 1, nthreads, 1, 1, 0, pstream, 0, 0))

    ck(driver.cuGraphLaunch(gexec, gstream))

    it_host = np.zeros(1, dtype=np.int32)
    def read_iters():
        ck(driver.cuMemcpyDtoHAsync(it_host.ctypes.data, d_iters, 4, poll))
        ck(driver.cuStreamSynchronize(poll))
        return int(it_host[0])

    last, stalls = -1, 0
    for t in range(window):
        time.sleep(1)
        it = read_iters()
        print(f"t={t:2d}s iters={it} {'(FLAT)' if it == last else ''}", flush=True)
        stalls = stalls + 1 if it == last else 0
        last = it
        if stalls >= 3:
            break
    before = last

    one = np.array([1], dtype=np.int32)
    ck(driver.cuMemcpyHtoDAsync(d_stop, one.ctypes.data, 4, poll))
    ck(driver.cuStreamSynchronize(poll))
    print("release: g_stop=1 set; watching for recovery...", flush=True)
    recovered = 0
    for t in range(10):
        time.sleep(1)
        it = read_iters()
        print(f"post t={t:2d}s iters={it}", flush=True)
        if it > before:
            recovered = 1
            break

    # is the GPU actually free after release? launch a plain body1 probe
    pstream2 = ck(driver.cuStreamCreate(0))[0] if False else None
    res = driver.cuStreamCreate(0); pstream2 = ck(res)
    ev = ck(driver.cuEventCreate(0))[0] if False else None
    res = driver.cuEventCreate(0); ev = ck(res)
    free = False
    try:
        ck(driver.cuLaunchKernel(f1, 1, 1, 1, 256, 1, 1, 0, pstream2, 0, 0))
        ck(driver.cuEventRecord(ev, pstream2))
        for t in range(10):
            time.sleep(1)
            err = driver.cuEventQuery(ev)[0]
            if err == driver.CUresult.CUDA_SUCCESS:
                free = True
                print(f"post-release PROBE KERNEL completed at t={t}s -> GPU free", flush=True)
                break
        if not free:
            print("post-release PROBE KERNEL still running after 10s -> persistent blocks never exited", flush=True)
    except Exception as e:
        print("probe launch failed:", e, flush=True)

    ck(driver.cuStreamSynchronize(gstream))  # graph should now exit
    smlog = np.zeros(64, dtype=np.int32)
    ck(driver.cuMemcpyDtoH(smlog.ctypes.data, d_smlog, 256))
    print("persistent block smids:", " ".join(str(smlog[i]) for i in range(min(64, nblocks))))
    verdict = ("PROGRESS (no stall)" if stalls == 0 else
               "STALL_THEN_RECOVERED (reversible scheduling dependency)" if recovered else
               "STALL_PERMANENT (suspect executor state / async failure)")
    print("VERDICT:", verdict)
    return 0

if __name__ == "__main__":
    sys.exit(main())
