// agentd.cu - the GPU-resident agent runtime of GCPU: persistent kernel blocks that are a *client* of the engine.
//
// It owns one engine lane. For every task it submits the prompt (PARK, stop at <|im_end|>), collects the turn's
// tokens from the lane, parses tool calls from the ids, applies the agent's capability policy, runs GPU-class
// calls on the agent's VRAM workspace (sbx_agent.h), tokenizes the results on the GPU and RESUMEs the request -
// no host code runs for any of that. Calls that need a real process or the network become records in a jail
// ring that the host jail worker (agentd_host.jail_worker) answers; that worker is the only CPU in the agent loop.
//
// Blocks: block 0 is the dispatcher (thread 0 only): it drains the engine's token ring, the task ring and the jail
// answers, and hands each agent's next piece of work to the workers. It takes no locks, so it can never stall the
// engine. Blocks 1..W are workers: a worker claims one agent at a time and runs its tools, its tokenization and its
// ring writes. Agents progress in parallel, one worker each. The engine request ring, the event ring and the jail
// ring have several producers (the workers) and are guarded by device locks.
//
// Hand-off (per agent slot): want (job to post: any block) -> work (posted by the dispatcher, when the slot has no
// job running) -> claim (a worker, acquire) -> work = 0, claim = 0 (release). Acquire/release make one agent's
// memory written by one worker visible to the next worker that runs it.
//
// Region /dev/shm/<name> (mapped pinned memory, like the engine's):
//   [ AgdCtrl (4 KiB) ][ task slots ][ event slots ][ jail request slots ][ jail response slots ]
// Each ring slot starts with its sequence number, written last.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include "sbx_tok_gpu.cuh"
// python3 in the GPU shell: agd_py_run (below) runs it on the pyvm kernel (pyvm.h / pyvm.cu)
struct SbxSh; struct SbxArg; struct SbxIO;
__device__ int agd_py_run(SbxSh *S, int argc, SbxArg *av, SbxIO *io);
#define SBX_PY_RUN(S, argc, av, io) agd_py_run(S, argc, av, io)
#include "sbx_cc_hooks.h"   // cc / gcc / make's compiles / ./program: GCPU's C toolchain on the cvm kernel (sbx_cc.h, cvm.cu)
// the GPU shell's guard room for its recursive parts: stack limit - agd_kernel's chain - 576 B (set at prepare)
__device__ uint32_t g_sh_room;
#define SBX_AGENT_STACK_ROOM g_sh_room
// One wall-clock deadline per tool call (AGENTD_CALL_DEADLINE_S, default 900 s; 0 = none): set when a call starts
// (sbx_agent_step, SBX_CALL_BEGIN), checked by anything that can run long (python3 and cc waits, the shell loop) through
// SBX_CALL_EXPIRED(). Indexed by the worker block (one call at a time per worker).
__device__ uint64_t g_call_deadline[65];          // [block]: block 0 is the dispatcher, 1..64 workers
__device__ uint64_t g_call_limit_ns;
__device__ __forceinline__ uint64_t agd_now_ns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void agd_call_begin() {
    g_call_deadline[blockIdx.x] = g_call_limit_ns ? agd_now_ns() + g_call_limit_ns : 0ull;
}
__device__ __forceinline__ uint64_t agd_call_deadline_ns() { return g_call_deadline[blockIdx.x]; }   // 0: none
__device__ __forceinline__ bool agd_call_expired() {
    const uint64_t d = g_call_deadline[blockIdx.x];
    return d && agd_now_ns() > d;
}
#define SBX_CALL_BEGIN() agd_call_begin()
#define SBX_CALL_EXPIRED(...) agd_call_expired()
#include "sbx_agent.h"
#include "pyvm.h"
// the cvm waits in sbx_cc.h: the call's deadline bounds the job, and the worker mirror shows them (agd_wmon below)
__device__ __forceinline__ void agd_wmon(uint32_t kind, uint32_t aux, bool start);
#define SBX_CALL_DEADLINE() agd_call_deadline_ns()
#define SBX_CC_WMON(slot) agd_wmon(3u /* AGW_CC */, (slot), false)
#include "sbx_cc.h"
#include "../../core/csrc/abi.h"

#define AGD_MAGIC 0x44474741u   // 'AGGD'
#define AGD_MAX_AGENTS 1024
#define AGD_MAX_WORKERS 64
enum { AGW_IDLE = 0, AGW_JOB = 1, AGW_PY = 2, AGW_CC = 3 };   // AgdCtrl.wmon[].kind
#define AGD_CMON 32       // cvm slots mirrored in AgdCtrl.cmon
#define AGD_STATS 16
#define AGD_MASK_WORDS (AGD_MAX_AGENTS / 32)

struct AgdCtrl {
    uint32_t magic, version, max_agents, think;
    uint32_t ntask, task_bytes, nev, ev_bytes, njail, jail_bytes, lane, state;
    uint32_t stop, nworkers, gpu_only, pad;   // gpu_only: no host jail / network exists (boot option)
    uint64_t task_tail, task_head;     // client / GPU
    uint64_t ev_tail, ev_head;         // GPU / client
    uint64_t jq_tail, jq_head;         // GPU / worker
    uint64_t jr_tail, jr_head;         // worker / GPU
    uint64_t heartbeat;
    uint64_t stat[AGD_STATS];          // mirror of the device counters (see STATS in agentd_host.py)
    uint64_t cancel_tail, cancel_head; // client / GPU: task ids to cancel
    uint64_t cancel_ids[32];
    uint64_t approve_tail, approve_head; // client / GPU: answers to EV_ASK
    struct { uint64_t task_id; uint32_t call, allow; } approve[32];
    // host-visible mirror of what each worker is doing (agentd_host.Region.workers()): kind AGW_*, the agent slot,
    // the pyvm/cvm job slot it waits on, when the job / tool call started, last progress (%globaltimer ns)
    struct { uint32_t agent; uint16_t kind, aux; uint64_t t_start, t_progress; } wmon[AGD_MAX_WORKERS];   // 24 B each
    // cvm job slots (written by the cvm kernel every slice, cvm_set_mirror): state, phase, pc, icount
    struct { uint32_t state, phase, pc, pad; uint64_t icount; } cmon[AGD_CMON];                          // 24 B each
};
static_assert(sizeof(AgdCtrl) <= 4096, "AgdCtrl must fit one page");

// task slot: header then prompt ids then workspace image ([u32 n] then n x [u32 plen][path][u32 dlen][data])
// prefix_len: the leading prompt ids that are the reusable system + tools prefix (subagent prompts reuse it)
struct AgdTask { uint64_t seq, task_id; uint32_t flags[10]; uint32_t max_new, n_prompt, ws_len, allow_len, prefix_len, sample; char allow[1024]; };
// event slot: header then payload
enum { EV_TURN = 1, EV_CALL = 2, EV_RESULT = 3, EV_FINAL = 4, EV_ERROR = 5, EV_STATS = 6,
       EV_FILE = 7, EV_DELETED = 8, EV_WSDONE = 9,     // workspace export at the end of a task (before STATS)
       EV_ASK = 10 };                                  // attended: the user decides on a call ([reason] NUL [command])
// EV_FILE payload: [u32 path_len][path][u32 size][u32 offset][u32 mode][chunk]; EV_DELETED: path;
// EV_WSDONE: [u32 files][u32 deleted][u32 bytes][u32 dropped]
struct AgdEvent { uint64_t seq, task_id; uint32_t kind, turn, call, place, verdict; int32_t exit; uint32_t len, total; };
// jail request: header, command, workspace image;  response: header, output, changed files image, deleted paths image
struct AgdJailReq { uint64_t seq, task_id; uint32_t agent, call, tool, place, cmd_len, ws_len; };
struct AgdJailRes { uint64_t seq, task_id; uint32_t agent, call; int32_t exit; uint32_t out_len, ch_len, del_len; };

// slot states: AS_BUSY = a worker owns the agent's next step (tokens for it are not expected)
enum { AS_FREE = 0, AS_GEN = 1, AS_WAIT_JAIL = 2, AS_WAIT_CHILD = 3, AS_INIT = 4, AS_BUSY = 5, AS_WAIT_ASK = 6 };
// worker jobs
enum { W_NONE = 0, W_INIT = 1, W_TURN = 2, W_STEP = 3, W_JAIL = 4, W_REJECT = 5, W_CANCEL = 6, W_ASKED = 7 };
// device counters
enum { ST_TURNS = 0, ST_CALLS, ST_GPU, ST_JAIL, ST_NET, ST_DENIED, ST_INVALID, ST_DONE, ST_TOOL_CYC, ST_ENC_CYC,
       ST_JOBS, ST_WANT_OVERWRITE, ST_JOB_CYC, ST_PY_CALLS, ST_PY_INSTR, ST_PY_NS };   // ST_PY_*: mirrored from pyvm

struct AgdSlot {
    uint64_t task_id, rid;     // rid: the engine request id = [child bit][generation:31][slot index:32]
    uint32_t state, max_new, think, ntok, tok_cap, resume_cap, turn_limit, gen, sample;
    SbxPolicy pol;        // staging for a new task's policy (device memory, not the kernel's stack)
    int32_t *prefix; uint32_t prefix_len, prefix_cap;   // system + tools prompt prefix (for subagents)
    int parent, child; uint32_t nchild;                 // task tool: parent/child slots
    uint32_t want, work, claim;                         // hand-off (see the header)
    int32_t rej_code;                                   // W_REJECT: the engine's reason
    uint32_t cancel_req;                                // the client cancelled the task: end it at the next job
    uint32_t ask_allow;                                 // W_ASKED: 1 = the user allowed the call, 2 = denied
    uint64_t task_seq, jr_seq;                          // W_INIT: task ring index; W_JAIL: jail response index
    uint32_t clock0, nino0;                             // VFS clock / inode count right after the workspace was loaded
    SbxAgent *ag;
    int32_t *turn;        // this turn's tokens
    int32_t *resume;      // RESUME tokens
    uint8_t *seg;         // segment text buffer
    int32_t *escr;        // encoder scratch (out_tmp + bpe scratch)
};

struct Agd {
    AgdCtrl *ctl;                    // device view of the agentd region
    uint8_t *task, *ev, *jq, *jr;
    GcpuCtrl *ectl;                  // engine control (device view)
    uint8_t *ereq; GcpuTok *etok;    // this lane's request and token rings (device view)
    uint32_t req_cap, req_rec_bytes, tok_cap, max_prompt;
    SbxTok T;
    uint64_t tok_head;               // dispatcher only
    uint64_t req_tail;               // under lock_req
    uint32_t lane, nworkers, max_agents;
    uint32_t lock_req, lock_ev, lock_jq;
    uint32_t init_busy, jr_busy, stop, exited;
    uint32_t gpu_only;               // AGENTD_GPU_ONLY: every task is GPU-only, whatever its profile
    uint32_t want_mask[AGD_MASK_WORDS], work_mask[AGD_MASK_WORDS];
    unsigned long long stat[AGD_STATS];
    AgdSlot *slot;                   // [max_agents]
};

// ------------------------------------------------------------------ memory-model helpers (gpu scope)
#define VU32(x) (*(volatile uint32_t *)&(x))
#define VU64(x) (*(volatile uint64_t *)&(x))
__device__ __forceinline__ uint32_t ld_acq(const uint32_t *p) {
    uint32_t v; asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void st_rel(uint32_t *p, uint32_t v) {
    asm volatile("st.release.gpu.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t *p) {
    uint32_t v; asm volatile("ld.acquire.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void st_rel_sys(uint32_t *p, uint32_t v) {
    asm volatile("st.release.sys.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t cas_acq(uint32_t *p, uint32_t cmp, uint32_t val) {
    uint32_t old; asm volatile("atom.acquire.gpu.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(p), "r"(cmp), "r"(val) : "memory");
    return old;
}
__device__ __forceinline__ void agd_lock(uint32_t *l) { while (cas_acq(l, 0, 1) != 0) __nanosleep(500); }
__device__ __forceinline__ void agd_unlock(uint32_t *l) { st_rel(l, 0); }
__device__ __forceinline__ uint64_t agd_ns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void agd_stat(Agd *D, int k, unsigned long long v) { atomicAdd(&D->stat[k], v); }

__device__ __forceinline__ uint32_t fmix32(uint32_t h) {
    h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16; return h;
}
__device__ __forceinline__ uint32_t term(uint32_t w, uint32_t i) { return fmix32(w ^ (i * 0x9E3779B9u)); }

__device__ static void vstore64(volatile uint64_t *p, uint64_t v) { *p = v; }
__device__ static uint64_t vload64(const volatile uint64_t *p) { return *p; }

// post a job for slot k (any block): the dispatcher moves it to `work` when the slot has no job running
__device__ __forceinline__ void agd_post(Agd *D, int k, uint32_t job) {
    __threadfence();
    if (atomicExch(&D->slot[k].want, job) != 0) agd_stat(D, ST_WANT_OVERWRITE, 1);
    atomicOr(&D->want_mask[k >> 5], 1u << (k & 31));
}

// ------------------------------------------------------------------ engine record helpers (abi.py mirror)
// Write a request record into the lane (all threads of a block; the caller holds lock_req). Returns false if the
// ring is full (the caller retries).
__device__ __noinline__ bool agd_append(Agd *D, uint32_t type, uint64_t req_id, const int32_t *toks, uint32_t n, uint32_t max_new,
                                        bool park, uint32_t ckpt, uint32_t sample = 0) {
    __shared__ int full;
    __shared__ uint32_t hdr[32];
    __shared__ uint32_t sum;
    __shared__ uint64_t tail;
    const int t = threadIdx.x, B = blockDim.x;
    if (t == 0) {
        tail = VU64(D->req_tail);
        const volatile uint64_t *rh = (const volatile uint64_t *)((uint8_t *)D->ectl + offsetof(GcpuCtrl, lane_out) + 16 * D->lane);
        full = (tail - *rh) >= D->req_cap;
        for (int k = 0; k < 32; k++) hdr[k] = 0;
        hdr[0] = GCPU_REQ_MAGIC; hdr[1] = type;
        hdr[2] = (uint32_t)req_id; hdr[3] = (uint32_t)(req_id >> 32);
        hdr[4] = (uint32_t)tail; hdr[5] = (uint32_t)(tail >> 32);
        hdr[6] = n; hdr[7] = max_new;
        hdr[8] = 0;                  // temperature 0: greedy
        hdr[9] = 0; hdr[10] = 2; hdr[11] = 0;
        if (sample) {
            float tf = (float)(sample & 0xFFFFu) * 0.001f;
            uint32_t tbits = 0; memcpy(&tbits, &tf, 4);
            hdr[8] = tbits;
            hdr[9] = sample >> 16;
        }
        hdr[12] = Q4_IM_END; hdr[13] = Q4_ENDOFTEXT;
        hdr[20] = park ? GCPU_REQF_PARK : 0; hdr[21] = 0;
        hdr[22] = ckpt;              // SUBMIT: the engine's prompt cache checkpoints the shared system + tools prefix
        sum = 0;
    }
    __syncthreads();
    if (full) return false;
    uint32_t part = 0;
    for (uint32_t i = t; i < GCPU_REQ_CHECK_WORDS + n; i += B)
        part += term(i < GCPU_REQ_CHECK_WORDS ? hdr[i] : (uint32_t)toks[i - GCPU_REQ_CHECK_WORDS], i);
    atomicAdd(&sum, part);
    __syncthreads();
    volatile uint32_t *rec = (volatile uint32_t *)(D->ereq + (tail % D->req_cap) * D->req_rec_bytes);
    for (uint32_t i = t; i < n; i += B) rec[32 + i] = (uint32_t)toks[i];
    if (t == 0) { hdr[GCPU_REQ_CHECK_WORDS] = fmix32(sum); for (int k = 0; k < 32; k++) rec[k] = hdr[k]; }
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        VU64(D->req_tail) = tail + 1;
        volatile uint64_t *rt = (volatile uint64_t *)((uint8_t *)D->ectl + offsetof(GcpuCtrl, lane_in) + 16 * D->lane);
        __threadfence_system();
        *rt = tail + 1;
    }
    __syncthreads();
    return true;
}

// Append under the lane lock, waiting while the ring is full (all threads of a block).
__device__ __noinline__ void agd_submit(Agd *D, uint32_t type, uint64_t req_id, const int32_t *toks, uint32_t n, uint32_t max_new,
                                        bool park, uint32_t ckpt = 0, uint32_t sample = 0) {
    __shared__ int ok;
    for (;;) {
        if (threadIdx.x == 0) agd_lock(&D->lock_req);
        __syncthreads();
        bool r = agd_append(D, type, req_id, toks, n, max_new, park, ckpt, sample);
        if (threadIdx.x == 0) { agd_unlock(&D->lock_req); ok = r || VU32(D->stop); }
        __syncthreads();
        if (ok) return;
        if (threadIdx.x == 0) __nanosleep(50000);
        __syncthreads();
    }
}


// ------------------------------------------------------------------ python3 on the GPU (pyvm)
// The workspace layout the pyvm guest reads (vm/src/lx_sbx.h) must be sbx_vfs's
static_assert(sizeof(rv::lx::WsInode) == sizeof(SbxInode) && offsetof(rv::lx::WsInode, data_off) == offsetof(SbxInode, data_off) &&
              offsetof(rv::lx::WsInode, path_off) == offsetof(SbxInode, path_off) && offsetof(rv::lx::WsInode, flags) == offsetof(SbxInode, flags) &&
              offsetof(rv::lx::WsInode, mtime) == offsetof(SbxInode, mtime), "WsInode != SbxInode");
static_assert(sizeof(rv::lx::WsVfs) == sizeof(SbxVfs) && offsetof(rv::lx::WsVfs, htab) == offsetof(SbxVfs, htab) &&
              offsetof(rv::lx::WsVfs, hcap) == offsetof(SbxVfs, hcap) && offsetof(rv::lx::WsVfs, paths) == offsetof(SbxVfs, paths) &&
              offsetof(rv::lx::WsVfs, data) == offsetof(SbxVfs, data) && offsetof(rv::lx::WsVfs, clock) == offsetof(SbxVfs, clock) &&
              offsetof(rv::lx::WsVfs, n_ino) == offsetof(SbxVfs, n_ino), "WsVfs != SbxVfs");
static_assert(rv::lx::WS_TMP_MARK == SBX_TMP_MARK && rv::lx::WS_DIR == SBX_I_DIR && rv::lx::WS_DEAD == SBX_I_DEAD, "workspace flags");

__device__ PyCtl *g_py;            // set by agentd_prepare when python3 is installed (AGENTD_PYTHON)
__device__ AgdCtrl *g_agd_ctl;     // device view of the host-mapped control page (the worker mirror)
__device__ uint32_t g_py_abandon[256];   // pyvm slots whose caller gave up (wall-clock deadline): recycled once DONE
__device__ __forceinline__ void agd_wmon(uint32_t kind, uint32_t aux, bool start) {
    AgdCtrl *c = g_agd_ctl;
    if (!c || blockIdx.x == 0 || blockIdx.x > AGD_MAX_WORKERS) return;
    auto &w = c->wmon[blockIdx.x - 1];
    const uint64_t t = agd_now_ns();
    *(volatile uint16_t *)&w.kind = (uint16_t)kind; *(volatile uint16_t *)&w.aux = (uint16_t)aux;
    if (start) *(volatile uint64_t *)&w.t_start = t;
    *(volatile uint64_t *)&w.t_progress = t;
}

// Commit the guest's overlay (files it created, changed or deleted under /workspace and /tmp) into the agent's VFS.
// Returns false if the workspace ran out of space.
__device__ __noinline__ bool agd_py_commit(SbxVfs *V, SbxArena *A, const PyJob *J) {
    namespace lx = rv::lx;
    uint8_t *rel = sbx_tmp(A, SBX_PATH_MAX);
    bool ok = true;
    for (int pass = 0; pass < 2; pass++)            // directories first, then files and deletions
        for (uint32_t i = 0; i < lx::NOVL; i++) {
            const uint8_t *e = J->kmem + lx::ov(i);
            const uint32_t fl = *(const uint32_t *)(e + lx::OF_FLAGS), pl = *(const uint32_t *)(e + lx::OF_PLEN);
            if (!(fl & lx::OV_USED) || ((fl & lx::OV_DIR) && !(fl & lx::OV_WHITEOUT)) != (pass == 0)) continue;
            const uint8_t *p = e + lx::OF_PATH;
            int rn = -1;
            if (pl > 11 && sbx_eq(p, 11, (const uint8_t *)"/workspace/", 11)) {
                rn = (int)pl - 11; for (int k = 0; k < rn; k++) rel[k] = p[11 + k];
            } else if (pl > 5 && sbx_eq(p, 5, (const uint8_t *)"/tmp/", 5)) {
                rel[0] = SBX_TMP_MARK; for (uint32_t k = 1; k < pl; k++) rel[k] = p[k]; rn = (int)pl;
            }
            if (rn <= 0) continue;                  // outside the workspace: gone with the process
            if (fl & lx::OV_WHITEOUT) {
                int idx = sbx_vfs_lookup(V, rel, (uint32_t)rn);
                if (idx >= 0) sbx_vfs_unlink(V, idx);
            } else if (fl & lx::OV_DIR) {
                if (sbx_vfs_lookup(V, rel, (uint32_t)rn) < 0 && sbx_vfs_parents(V, rel, (uint32_t)rn)) sbx_vfs_get(V, rel, (uint32_t)rn, true);
            } else {
                const uint32_t addr = *(const uint32_t *)(e + lx::OF_ADDR), size = *(const uint32_t *)(e + lx::OF_SIZE);
                if (sbx_vfs_write(V, rel, (uint32_t)rn, addr ? J->ram + addr : rel, addr ? size : 0) == -1) ok = false;
            }
        }
    return ok;
}

// Pack live VFS files & directories into a flat buffer for cross-process MPS npyvm (no VRAM pointers cross processes).
__device__ __noinline__ void agd_py_pack_ws(const SbxVfs *V, uint8_t *buf, uint32_t cap) {
    if (cap < 8) return;
    uint32_t o = 4, n = 0;
    for (uint32_t i = 0; i < V->n_ino; i++) {
        const SbxInode &I = V->ino[i];
        if ((I.flags & (SBX_I_USED | SBX_I_DEAD)) != SBX_I_USED) continue;
        const uint32_t pl = I.path_len, dl = (I.flags & SBX_I_DIR) ? 0u : I.size;
        if (o + 12u + pl + dl > cap) break;
        const uint32_t fl = (I.flags & SBX_I_DIR) ? SBX_I_DIR : 0u;
        for (int b = 0; b < 4; b++) buf[o + b] = (uint8_t)(fl >> (8 * b)); o += 4;
        for (int b = 0; b < 4; b++) buf[o + b] = (uint8_t)(pl >> (8 * b)); o += 4;
        for (uint32_t z = 0; z < pl; z++) buf[o++] = V->paths[I.path_off + z];
        for (int b = 0; b < 4; b++) buf[o + b] = (uint8_t)(dl >> (8 * b)); o += 4;
        if (dl) {
            const uint8_t *wd = sbx_vfs_data(V, (int)i);
            for (uint32_t z = 0; z < dl; z++) buf[o++] = wd[z];
        }
        n++;
    }
    for (int b = 0; b < 4; b++) buf[b] = (uint8_t)(n >> (8 * b));
}

// Commit the compact overlay buffer produced by MPS npyvm into the agent's VFS.
__device__ __noinline__ bool agd_py_commit_mps(SbxVfs *V, SbxArena *A, const uint8_t *buf, uint32_t cap) {
    namespace lx = rv::lx;
    if (cap < 4) return true;
    auto r32 = [&](uint32_t o) -> uint32_t {
        return (uint32_t)buf[o] | ((uint32_t)buf[o + 1] << 8) | ((uint32_t)buf[o + 2] << 16) | ((uint32_t)buf[o + 3] << 24);
    };
    const uint32_t n = r32(0);
    uint8_t *rel = sbx_tmp(A, SBX_PATH_MAX);
    bool ok = true;
    for (int pass = 0; pass < 2; pass++) {
        uint32_t o = 4;
        for (uint32_t i = 0; i < n && o + 12 <= cap; i++) {
            const uint32_t fl = r32(o); o += 4;
            const uint32_t pl = r32(o); o += 4;
            if (o + pl + 4 > cap) break;
            const uint8_t *p = buf + o; o += pl;
            const uint32_t dl = r32(o); o += 4;
            if (o + dl > cap) break;
            const uint8_t *d = buf + o; o += dl;
            if (((fl & lx::OV_DIR) && !(fl & lx::OV_WHITEOUT)) != (pass == 0)) continue;
            int rn = -1;
            if (pl > 11 && sbx_eq(p, 11, (const uint8_t *)"/workspace/", 11)) {
                rn = (int)pl - 11; for (int k = 0; k < rn && k < SBX_PATH_MAX; k++) rel[k] = p[11 + k];
            } else if (pl > 5 && sbx_eq(p, 5, (const uint8_t *)"/tmp/", 5)) {
                rel[0] = SBX_TMP_MARK; for (uint32_t k = 1; k < pl && k < SBX_PATH_MAX; k++) rel[k] = p[k]; rn = (int)pl;
            }
            if (rn <= 0 || rn >= SBX_PATH_MAX) continue;
            if (fl & lx::OV_WHITEOUT) {
                int idx = sbx_vfs_lookup(V, rel, (uint32_t)rn);
                if (idx >= 0) sbx_vfs_unlink(V, idx);
            } else if (fl & lx::OV_DIR) {
                if (sbx_vfs_lookup(V, rel, (uint32_t)rn) < 0 && sbx_vfs_parents(V, rel, (uint32_t)rn)) sbx_vfs_get(V, rel, (uint32_t)rn, true);
            } else {
                if (sbx_vfs_write(V, rel, (uint32_t)rn, dl ? d : rel, dl) == -1) ok = false;
            }
        }
    }
    return ok;
}

// `python3 ARGS` from the GPU shell (thread 0 of an agentd worker): fork the zygote in a free pyvm slot with this
// command line, the shell's cwd, exported variables and stdin, on the agent's workspace; wait; outputs, workspace
// changes and the exit status come back like a process's.
__device__ __noinline__ int agd_py_run(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    PyCtl *c = g_py;
    if (!c) { S->why = "python3 is not installed on this GPU system"; S->why_arg = av[0]; return SBX_UNSUPPORTED; }
    SbxCtx *C = S->C;
    if (!sh_flush_all(S)) return SBX_UNSUPPORTED;    // earlier redirections reach the files first
    PyJob *J = nullptr;
    for (;;) {                                       // a free job slot
        for (uint32_t k = 0; k < c->nslots && !J; k++)
            if (VU32(c->jobs[k].state) == PJ_FREE && cas_acq(&c->jobs[k].state, PJ_FREE, PJ_SETUP) == PJ_FREE) J = &c->jobs[k];
            else if (k < 256 && VU32(g_py_abandon[k]) && VU32(c->jobs[k].state) == PJ_DONE &&
                     cas_acq(&c->jobs[k].state, PJ_DONE, PJ_SETUP) == PJ_DONE) { VU32(g_py_abandon[k]) = 0; J = &c->jobs[k]; }
        if (J) break;
        __nanosleep(200000);
    }
    // request: cwd NUL argc NUL argv... env...  (see vm/guests/python/_gcpu_zygote.py)
    uint8_t *q = J->reqbuf; uint32_t n = 0; const uint32_t cap = J->reqcap - 16;
    auto put = [&](const uint8_t *p, uint32_t m) { for (uint32_t k = 0; k < m && n < cap; k++) q[n++] = p[k]; };
    auto puts_ = [&](const char *t) { put((const uint8_t *)t, sbx_strlen(t)); };
    if (S->ncwd && S->cwd[0] == SBX_TMP_MARK) { puts_("/"); put(S->cwd + 1, S->ncwd - 1); }
    else { puts_("/workspace"); if (S->ncwd && !SBX_RESERVED(S->cwd[0])) { puts_("/"); put(S->cwd, S->ncwd); } }
    q[n++] = 0;
    uint8_t num[12]; uint32_t nn; sh_utoa(argc, num, &nn); put(num, nn); q[n++] = 0;
    for (int i = 0; i < argc; i++) { put(av[i].p, av[i].n); q[n++] = 0; }
    for (int i = 0; i < S->nvar; i++) {
        const ShVar &v = S->var[i];
        if (!(v.flags & SHV_EXPORT) || (v.flags & SHV_ANY_ARR)) continue;
        put(v.name, v.nlen); puts_("="); put(v.val, v.vlen); q[n++] = 0;
    }
    const uint32_t nin = io->nin < J->incap ? io->nin : J->incap;
    for (uint32_t k = 0; k < nin; k++) J->inbuf[k] = io->in[k];
    J->io.req = q; J->io.req_n = n;
    J->io.in = nin ? J->inbuf : nullptr; J->io.in_n = nin;
    J->io.out[0] = J->obuf[0]; J->io.out[1] = J->obuf[1]; J->io.ocap = c->ocap; J->io.on[0] = J->io.on[1] = 0;
    J->io.merged = io->out == io->err;
    const bool is_mps = (c->magic == PY_MPS_MAGIC);
    if (is_mps) {
        agd_py_pack_ws(C->V, J->ram, c->ram_size);
        J->io.ws = nullptr;
    } else {
        J->io.ws = (const rv::lx::WsVfs *)C->V;
    }
    J->io.seed = atomicAdd(&c->seq, 1u) + 1;
    J->budget = 0; J->end = 0;
    if (S->tmo_ns) {   // `timeout DUR python3 ...`: DUR seconds of GPU time at ~6 M guest instructions/s (JIT)
        const uint64_t b = S->tmo_ns / 1000ull * 6ull;   // ns -> instructions (6 per us)
        if (b < c->budget) J->budget = b ? b : 1;
    }
    J->t_post = agd_ns();
    if (is_mps) { __threadfence_system(); st_rel_sys(&J->state, PJ_RUN); }
    else { __threadfence(); st_rel(&J->state, PJ_RUN); }
    const uint32_t slot = (uint32_t)(J - c->jobs);
    agd_wmon(AGW_PY, slot, false);
    for (uint32_t spin = 0; (is_mps ? ld_acq_sys(&J->state) : ld_acq(&J->state)) != PJ_DONE; spin++) {
        __nanosleep(50000);
        if ((spin & 255) == 0) agd_wmon(AGW_PY, slot, false);
        if (agd_call_expired()) {         // the tool call's wall-clock deadline: give up; the slot is recycled when the guest stops
            if (slot < 256) VU32(g_py_abandon[slot]) = 1;
            __threadfence();
            sb_s(io->err, "python3: killed: the tool call exceeded its wall-clock limit on this GPU system\n");
            agd_wmon(AGW_JOB, 0, false);
            return S->tmo_ns ? 124 : 137;
        }
    }
    agd_wmon(AGW_JOB, 0, false);
    // outputs (what one process would have written; beyond 1 MiB per stream it is cut)
    const uint32_t ocap = c->ocap;
    sb_put(io->out, J->obuf[0], J->io.on[0] < ocap ? J->io.on[0] : ocap);
    if (!J->io.merged) sb_put(io->err, J->obuf[1], J->io.on[1] < ocap ? J->io.on[1] : ocap);
    if (nin) io->took = 1;
    const bool ok = is_mps ? agd_py_commit_mps(C->V, C->A, J->kmem, c->ksize) : agd_py_commit(C->V, C->A, J);
    int st;
    const uint32_t end = J->end;
    if (end == PY_EXITED) st = (int)(J->exit_code & 255);
    else if (end == PY_BUDGET && S->tmo_ns) st = 124;   // inside `timeout DUR ...`: GNU timeout's status, no message
    else if (end == PY_BUDGET) { sb_s(io->err, "python3: killed: the call used its whole GPU instruction budget\n"); st = 137; }
    else if (end == PY_STOPPED) { sb_s(io->err, "python3: stopped: the system is shutting down\n"); st = 143; }
    else { sb_s(io->err, "python3: crashed (rvvm cause "); sb_u(io->err, J->cause); sb_s(io->err, " at pc "); sb_u(io->err, J->pc); sb_s(io->err, ")\n"); st = 139; }
    if (!ok) sb_s(io->err, "python3: the workspace is full: some written files were not kept\n");
    if (is_mps) { __threadfence_system(); st_rel_sys(&J->state, PJ_FREE); }
    else { __threadfence(); st_rel(&J->state, PJ_FREE); }
    return st;
}

// ------------------------------------------------------------------ events (thread 0 of a worker)
// One event: payload = h[0..hn) then p[0..n). wait_ns = 0: drop the event if the client is not reading (never block
// the agent loop on a slow observer); otherwise wait up to wait_ns for room (workspace export must not lose data).
// Returns false if the event was dropped.
__device__ __noinline__ bool agd_event2(Agd *D, uint64_t task, uint32_t kind, uint32_t turn, uint32_t call, uint32_t place,
                                        uint32_t verdict, int32_t exit, const uint8_t *h, uint32_t hn, const uint8_t *p, uint32_t n,
                                        uint64_t wait_ns) {
    AgdCtrl *c = D->ctl;
    agd_lock(&D->lock_ev);
    uint64_t tail = vload64((volatile uint64_t *)&c->ev_tail);
    if (tail - vload64((volatile uint64_t *)&c->ev_head) >= c->nev) {
        const uint64_t t0 = agd_ns();
        bool room = false;
        while (wait_ns && agd_ns() - t0 <= wait_ns && !VU32(D->stop)) {
            __nanosleep(20000);
            if (tail - vload64((volatile uint64_t *)&c->ev_head) < c->nev) { room = true; break; }
        }
        if (!room) { agd_unlock(&D->lock_ev); return false; }
    }
    uint8_t *slot = D->ev + (tail % c->nev) * (size_t)c->ev_bytes;
    AgdEvent *e = (AgdEvent *)slot;
    uint32_t cap = c->ev_bytes - sizeof(AgdEvent);
    uint32_t mh = hn < cap ? hn : cap;
    uint32_t m = n < cap - mh ? n : cap - mh;
    volatile uint8_t *pl = slot + sizeof(AgdEvent);
    for (uint32_t k = 0; k < mh; k++) pl[k] = h[k];
    for (uint32_t k = 0; k < m; k++) pl[mh + k] = p[k];
    e->task_id = task; e->kind = kind; e->turn = turn; e->call = call; e->place = place; e->verdict = verdict;
    e->exit = exit; e->len = mh + m; e->total = hn + n;
    __threadfence_system();
    vstore64((volatile uint64_t *)&e->seq, tail + 1);
    __threadfence_system();
    vstore64((volatile uint64_t *)&c->ev_tail, tail + 1);
    agd_unlock(&D->lock_ev);
    return true;
}

__device__ __noinline__ void agd_event(Agd *D, uint64_t task, uint32_t kind, uint32_t turn, uint32_t call, uint32_t place, uint32_t verdict,
                          int32_t exit, const uint8_t *p, uint32_t n) {
    agd_event2(D, task, kind, turn, call, place, verdict, exit, nullptr, 0, p, n, 0);
}

// Workspace export at the end of a top-level task: every file written since the workspace was loaded (EV_FILE chunks)
// and every loaded file that is gone (EV_DELETED), then EV_WSDONE. /tmp and /skills are not exported. Waits for room
// in the event ring (bounded) rather than dropping data; drops are counted in EV_WSDONE.
__device__ __noinline__ void agd_export(Agd *D, AgdSlot *S) {
    AgdCtrl *c = D->ctl;
    const SbxVfs *V = &S->ag->V;
    const uint64_t WAIT = 5000000000ull;          // 5 s per event
    uint32_t nf = 0, nd = 0, dropped = 0; uint64_t bytes = 0;
    const uint32_t cap = c->ev_bytes - sizeof(AgdEvent);
    uint8_t *hb = S->seg;                         // header scratch (the turn is over)
    for (uint32_t i = 0; i < V->n_ino; i++) {
        const SbxInode &I = V->ino[i];
        if (!(I.flags & SBX_I_USED) || I.path_len == 0) continue;
        const uint8_t *p = V->paths + I.path_off;
        if (SBX_RESERVED(p[0])) continue;
        if (I.flags & SBX_I_DEAD) {
            if (i < S->nino0 && !(I.flags & SBX_I_DIR)) {
                if (agd_event2(D, S->task_id, EV_DELETED, 0, 0, 0, 0, 0, nullptr, 0, p, I.path_len, WAIT)) nd++; else dropped++;
            }
            continue;
        }
        if ((I.flags & SBX_I_DIR) || I.mtime <= S->clock0) continue;
        const uint32_t hn = 16 + I.path_len;
        if (hn + 1 > cap) { dropped++; continue; }
        const uint8_t *d = sbx_vfs_data(V, (int)i);
        uint32_t off = 0; bool ok = true;
        do {
            uint32_t n = I.size - off < cap - hn ? I.size - off : cap - hn;
            uint32_t w[4] = {I.path_len, I.size, off, I.mode};
            memcpy(hb, &w[0], 4); memcpy(hb + 4, p, I.path_len); memcpy(hb + 4 + I.path_len, &w[1], 12);
            ok = agd_event2(D, S->task_id, EV_FILE, 0, 0, 0, 0, 0, hb, hn, d + off, n, WAIT);
            off += n;
        } while (ok && off < I.size);
        if (ok) { nf++; bytes += I.size; } else dropped++;
    }
    uint32_t sum[4] = {nf, nd, (uint32_t)(bytes > 0xFFFFFFFFull ? 0xFFFFFFFFull : bytes), dropped};
    agd_event2(D, S->task_id, EV_WSDONE, 0, 0, 0, 0, 0, nullptr, 0, (const uint8_t *)sum, sizeof(sum), WAIT);
}

// per-task totals: one STATS event, and the run-wide placement counters
__device__ __noinline__ void agd_task_stats(Agd *D, uint64_t task, SbxAgent *g) {
    uint32_t st[8] = {g->turns, g->n_calls, g->n_gpu, g->n_jail, g->n_net, g->n_denied, g->n_invalid, g->n_spawn};
    agd_event(D, task, EV_STATS, g->turns, 0, 0, 0, 0, (const uint8_t *)st, sizeof(st));
    for (int k = 2; k <= 6; k++) agd_stat(D, k, (unsigned long long)st[k]);
}

// ------------------------------------------------------------------ block-parallel encode of a text segment
__device__ __noinline__ int agd_encode(Agd *D, AgdSlot *S, const uint8_t *text, int n, int32_t *out, int cap, int *sh) {
    if (n > cap) n = cap;           // ids <= bytes
    int32_t *tmp = S->escr;                     // [n] out_tmp
    int32_t *scr = S->escr + n + 64;            // bpe scratch
    return sbx_encode_block(D->T, text, n, tmp, out, scr, sh);
}

// the parent's pending call (a jail escalation or a subagent) gets its result: record it (thread 0)
__device__ __forceinline__ void agd_record(SbxAgent *g, const uint8_t *out, uint32_t n, int exit) {
    g->last_exit[g->next_call] = exit;
    sbx_agent_put_result(g, out, n);
    g->next_call++;
}

// ------------------------------------------------------------------ jobs: the parts that run on thread 0
// Escalate the current call to the host jail worker (thread 0 of a worker). The agent's state becomes WAIT_JAIL
// before the request is visible, so the answer always finds it waiting.
__device__ __noinline__ void agd_escalate(Agd *D, AgdSlot *S, int k) {
    AgdCtrl *c = D->ctl;
    SbxAgent *g = S->ag;
    const SbxCall &cl = g->calls[g->next_call];
    const SbxParam *p = sbx_param(cl, cl.tool == TOOL_WEBFETCH ? "url" : "command");
    const uint8_t *cmd = p ? p->val : (const uint8_t *)""; uint32_t cn = p ? p->nv : 0;
    agd_lock(&D->lock_jq);
    const uint64_t tail = vload64((volatile uint64_t *)&c->jq_tail);
    while (tail - vload64((volatile uint64_t *)&c->jq_head) >= c->njail && !VU32(D->stop)) __nanosleep(100000);
    uint8_t *slot = D->jq + (tail % c->njail) * (size_t)c->jail_bytes;
    AgdJailReq *q = (AgdJailReq *)slot;
    volatile uint8_t *w = slot + sizeof(AgdJailReq);
    uint32_t cap = c->jail_bytes - sizeof(AgdJailReq), o = 0;
    for (uint32_t z = 0; z < cn && o < cap; z++) w[o++] = cmd[z];
    // workspace image: live files of /workspace (not the private /tmp, not /skills)
    uint32_t nfo = o; o += 4; uint32_t nf = 0;
    const SbxVfs *WV = g->C.V;        // a subagent shares its parent's workspace
    for (uint32_t i = 0; i < WV->n_ino; i++) {
        const SbxInode &I = WV->ino[i];
        if ((I.flags & (SBX_I_USED | SBX_I_DEAD | SBX_I_DIR)) != SBX_I_USED) continue;
        if (I.path_len && SBX_RESERVED(WV->paths[I.path_off])) continue;
        if (o + 8 + I.path_len + I.size > cap) break;
        uint32_t pl = I.path_len, dl = I.size;
        for (int b = 0; b < 4; b++) w[o + b] = (uint8_t)(pl >> (8 * b));
        o += 4; for (uint32_t z = 0; z < pl; z++) w[o++] = WV->paths[I.path_off + z];
        for (int b = 0; b < 4; b++) w[o + b] = (uint8_t)(dl >> (8 * b));
        const uint8_t *wd = sbx_vfs_data(WV, (int)i);
        o += 4; for (uint32_t z = 0; z < dl; z++) w[o++] = wd[z];
        nf++;
    }
    for (int b = 0; b < 4; b++) w[nfo + b] = (uint8_t)(nf >> (8 * b));
    q->task_id = S->task_id; q->agent = (uint32_t)k; q->call = (uint32_t)g->next_call; q->tool = (uint32_t)cl.tool;
    q->place = (uint32_t)g->last_place[g->next_call] | (S->ask_allow == 1 ? 0x100u : 0u);   // 0x100: approved by the user
    S->ask_allow = 0;
    q->cmd_len = cn; q->ws_len = o - cn;
    VU32(S->state) = AS_WAIT_JAIL;
    __threadfence();
    __threadfence_system();
    vstore64((volatile uint64_t *)&q->seq, tail + 1);
    __threadfence_system();
    vstore64((volatile uint64_t *)&c->jq_tail, tail + 1);
    agd_unlock(&D->lock_jq);
    agd_event(D, S->task_id, EV_CALL, g->turns, (uint32_t)g->next_call, q->place, V_ALLOW, -1, cmd, cn);
}

// Set up a subagent for the parent's current task call, or answer the call with an error (*child_k = -1).
__device__ __noinline__ void agd_spawn_setup(Agd *D, AgdSlot *S, int ja, const uint8_t **seg_p, int *seg_n, int *seg_special,
                                             int *nseg, int *child_k, int *at0) {
    SbxAgent *pg = S->ag;
    (*child_k) = -1; (*nseg) = 0; (*at0) = 0;
    const SbxCall &cl = pg->calls[pg->next_call];
    const SbxParam *pp = sbx_param(cl, "prompt");
    const SbxParam *dp = sbx_param(cl, "description");
    if (S->prefix_len && pp)
        for (int k = 0; k < (int)D->max_agents; k++) {
            if (k == ja || VU32(D->slot[k].state) != AS_FREE || VU32(D->slot[k].want)) continue;
            if (atomicCAS(&D->slot[k].state, (uint32_t)AS_FREE, (uint32_t)AS_INIT) == AS_FREE) { (*child_k) = k; break; }
        }
    if ((*child_k) < 0) {
        pg->out.n = 0;
        sb_s(&pg->out, S->prefix_len && pp ? "Error: no free agent slot for a subagent right now; do the work directly."
                                           : "Error: subagents are not available for this task.");
        agd_record(pg, pg->out.p, pg->out.n, 1);
        return;
    }
    __threadfence();
    AgdSlot *Cs = &D->slot[(*child_k)];
    Cs->pol = pg->P;
    SbxAgent *cg0 = Cs->ag;
    SbxAgentSizes z{cg0->V.ino_cap, cg0->V.data_cap, cg0->A.cap, cg0->out.cap, (uint64_t)cg0->text_cap, cg0->res_cap};
    Cs->ag = sbx_agent_init((uint8_t *)cg0, z, Cs->pol);
    Cs->ag->depth = 1;
    Cs->ag->C.V = pg->C.V;                         // shared workspace (the parent waits meanwhile)
    Cs->task_id = (1ull << 63) | ((S->task_id & 0x7FFFFFFFFFFFFFull) << 8) | (S->nchild++ & 0xFF);
    Cs->gen++;
    Cs->rid = (1ull << 63) | ((uint64_t)(Cs->gen & 0x7FFFFFFFu) << 32) | (uint32_t)(*child_k);
    Cs->max_new = S->max_new; Cs->think = S->think; VU32(Cs->ntok) = 0; Cs->turn_limit = S->turn_limit;
    Cs->parent = ja; Cs->child = -1; Cs->nchild = 0; Cs->prefix_len = 0; VU32(Cs->cancel_req) = VU32(S->cancel_req);
    Cs->ask_allow = 0;
    S->child = (*child_k);
    VU32(S->state) = AS_WAIT_CHILD;
    for (uint32_t q2 = 0; q2 < S->prefix_len; q2++) Cs->resume[q2] = S->prefix[q2];
    (*at0) = (int)S->prefix_len;
    // segments: <|im_start|> "user\n{prompt}" <|im_end|> "\n" <|im_start|> "assistant\n" <think> [</think>]
    int ns = 0; uint8_t *sb = Cs->seg; uint32_t so = 0;
    auto special = [&](int id) { seg_p[ns] = 0; seg_n[ns] = 0; seg_special[ns] = id; ns++; };
    auto text = [&](const uint8_t *p, uint32_t n) {
        uint8_t *raw = sb + so + 3 * n + 64;
        for (uint32_t q = 0; q < n; q++) raw[q] = p[q];
        int m = sbx_utf8_sanitize(raw, (int)n, sb + so);
        seg_p[ns] = sb + so; seg_n[ns] = m; seg_special[ns] = -1; ns++; so += (uint32_t)m; };
    special(Q4_IM_START);
    uint32_t un = 5 + pp->nv;
    uint8_t *ub = sb + 4 * (pp->nv + 64) + 4096;     // scratch for "user\n" + prompt
    ub[0] = 'u'; ub[1] = 's'; ub[2] = 'e'; ub[3] = 'r'; ub[4] = '\n';
    for (uint32_t q = 0; q < pp->nv; q++) ub[5 + q] = pp->val[q];
    text(ub, un);
    special(Q4_IM_END);
    const uint8_t nl = '\n'; text(&nl, 1);
    special(Q4_IM_START);
    text((const uint8_t *)"assistant\n", 10);
    special(Q4_THINK);
    if (!S->think) special(Q4_THINK_END);
#ifdef GCPU_QWEN3
    if (!S->think) { const uint8_t q3nl[2] = {'\n', '\n'}; text(q3nl, 2); }   // Qwen3 no-think suffix
#endif
    (*nseg) = ns;
    __threadfence();
    VU32(Cs->state) = AS_GEN;                      // before its SUBMIT: its tokens can come back at once
    const uint8_t *ev = dp ? dp->val : pp->val; uint32_t evn = dp ? dp->nv : (pp->nv < 200 ? pp->nv : 200);
    agd_event(D, S->task_id, EV_CALL, pg->turns, (uint32_t)pg->next_call, PL_GPU, V_ALLOW, -2, ev, evn);
}

// Events for the turn's calls and the RESUME segments (texts and special ids).
__device__ __noinline__ void agd_resume_setup(Agd *D, AgdSlot *S, const uint8_t **seg_p, int *seg_n, int *seg_special, int *nseg) {
    SbxAgent *g = S->ag;
    for (int k = 0; k < g->ncalls; k++)
        agd_event(D, S->task_id, EV_RESULT, g->turns, (uint32_t)k, (uint32_t)g->last_place[k], (uint32_t)g->last_verdict[k],
                  g->last_exit[k], g->res + g->res_off[k], g->res_off[k + 1] - g->res_off[k]);
    // segments: "\n" | (IM_START, "tool\n{res}\n", IM_END, "\n")* | IM_START, "assistant\n", THINK [THINK_END]
    int ns = 0; uint8_t *sb = S->seg; uint32_t so = 0;
    auto text = [&](const uint8_t *p, uint32_t n) { seg_p[ns] = sb + so; seg_n[ns] = (int)n; seg_special[ns] = -1;
                                                     for (uint32_t z = 0; z < n; z++) sb[so++] = p[z]; ns++; };
    auto special = [&](int id) { seg_p[ns] = 0; seg_n[ns] = 0; seg_special[ns] = id; ns++; };
    const uint8_t nl = '\n';
    text(&nl, 1);
    for (int k = 0; k < g->ncalls; k++) {
        special(Q4_IM_START);
        uint32_t a = g->res_off[k], b = g->res_off[k + 1];
        // "tool\n" + result + "\n", sanitized to valid UTF-8 into the segment buffer
        uint8_t *raw = sb + so + 3 * (b - a + 8) + 64;
        uint32_t rn = 0;
#ifdef GCPU_QWEN3
        raw[rn++] = 'u'; raw[rn++] = 's'; raw[rn++] = 'e'; raw[rn++] = 'r'; raw[rn++] = '\n';  // Qwen3: no 'tool' role
#else
        raw[rn++] = 't'; raw[rn++] = 'o'; raw[rn++] = 'o'; raw[rn++] = 'l'; raw[rn++] = '\n';
#endif
        for (uint32_t z = a; z < b; z++) raw[rn++] = g->res[z];
        raw[rn++] = '\n';
        int m = sbx_utf8_sanitize(raw, (int)rn, sb + so);
        seg_p[ns] = sb + so; seg_n[ns] = m; seg_special[ns] = -1; ns++; so += (uint32_t)m;
        special(Q4_IM_END);
        text(&nl, 1);
    }
    special(Q4_IM_START);
    text((const uint8_t *)"assistant\n", 10);
    special(Q4_THINK);
    if (!S->think) special(Q4_THINK_END);
#ifdef GCPU_QWEN3
    if (!S->think) { const uint8_t q3nl[2] = {'\n', '\n'}; text(q3nl, 2); }   // Qwen3 no-think suffix
#endif
    (*nseg) = ns;
}

// A task (or subagent) ends: export, totals, and the parent's pending call gets the subagent's answer.
__device__ __noinline__ void agd_finish_t0(Agd *D, int k, const char *err) {
    AgdSlot *S = &D->slot[k];
    SbxAgent *g = S->ag;
    if (S->parent < 0) agd_export(D, S);
    agd_task_stats(D, S->task_id, g);
    if (S->parent >= 0) {
        AgdSlot *Pp = &D->slot[S->parent];
        SbxAgent *pg = Pp->ag;
        pg->out.n = 0; pg->out.trunc = 0;
        if (err) {
            sb_s(&pg->out, err);
            agd_record(pg, pg->out.p, pg->out.n, 1);
        } else {
            // its final answer (after any reasoning) is the parent's task result
            int a0 = 0;
            for (int q2 = 0; q2 + 8 <= g->text_len; q2++)
                if (sbx_find(g->text, q2, q2 + 8, "</think>") == q2) a0 = q2 + 8;
            while (a0 < g->text_len && (g->text[a0] == '\n' || g->text[a0] == ' ')) a0++;
            sbx_task_result(&pg->out, S->task_id, g->text + a0, (uint32_t)(g->text_len - a0));
            agd_record(pg, pg->out.p, pg->out.n, 0);
        }
        Pp->child = -1;
        VU32(Pp->state) = AS_BUSY;
        agd_post(D, S->parent, W_STEP);
    } else agd_stat(D, ST_DONE, 1);
}

// W_INIT: a new task in slot k. Returns the prompt length; *ids points at the prompt in the task ring slot.
__device__ __noinline__ int agd_init_t0(Agd *D, int k, const int32_t **ids) {
    AgdCtrl *c = D->ctl;
    AgdSlot *S = &D->slot[k];
    uint8_t *slot = D->task + (S->task_seq % c->ntask) * (size_t)c->task_bytes;
    const AgdTask *tk = (const AgdTask *)slot;
    S->sample = tk->sample;
    SbxPolicy &P = S->pol; memset(&P, 0, sizeof(P));
    P.gpu = tk->flags[0]; P.jail = tk->flags[1]; P.net = tk->flags[2]; P.hostfs = tk->flags[3];
    P.device = tk->flags[4]; P.attended = tk->flags[5]; P.max_calls = tk->flags[6]; P.max_jail = tk->flags[7];
    P.max_net = tk->flags[8]; P.max_turns = tk->flags[9];
    for (uint32_t s = 0; s < tk->allow_len && P.nallow < 32;) {
        uint32_t e = s; while (e < tk->allow_len && tk->allow[e] != ',') e++;
        uint32_t L = e - s < 63 ? e - s : 63;
        for (uint32_t q = 0; q < L; q++) P.allow[P.nallow][q] = (uint8_t)tk->allow[s + q];
        P.allow_len[P.nallow++] = L; s = e + 1;
    }
    // GPU-only system: nothing may leave the GPU (no jail, no network, no host paths, nobody to ask)
    if (D->gpu_only) { P.jail = 0; P.net = 0; P.hostfs = 0; P.device = 0; P.attended = 0; P.max_jail = 0; P.max_net = 0; }
    P.gpu_only = D->gpu_only || (!P.jail && !P.net && !P.attended);
    // re-initialise the agent in place (its memory was carved at start)
    SbxAgent *g = S->ag;
    SbxAgentSizes z{g->V.ino_cap, g->V.data_cap, g->A.cap, g->out.cap, (uint64_t)g->text_cap, g->res_cap};
    S->ag = sbx_agent_init((uint8_t *)g, z, P);
    // workspace image
    const uint8_t *img = slot + sizeof(AgdTask) + 4ull * tk->n_prompt;
    uint32_t nf; memcpy(&nf, img, 4); const uint8_t *q = img + 4;
    uint8_t *rel = S->ag->text;
    for (uint32_t f = 0; f < nf; f++) {
        uint32_t pl, dl; memcpy(&pl, q, 4); q += 4; const uint8_t *pp = q; q += pl; memcpy(&dl, q, 4); q += 4;
        int r = sbx_path_norm((const uint8_t *)"", 0, pp, pl, rel);
        if (r > 0) sbx_vfs_write(&S->ag->V, rel, (uint32_t)r, q, dl);
        q += dl;
    }
    sbx_sys_populate(&S->ag->V);             // /usr/bin: the programs the GPU provides (sbx_sysns.h)
    S->ag->V.sealed = 1;                     // /skills and /usr are read-only from here on
    S->clock0 = S->ag->V.clock; S->nino0 = S->ag->V.n_ino;
    const int32_t *pids = (const int32_t *)(slot + sizeof(AgdTask));
    S->prefix_len = tk->prefix_len <= S->prefix_cap && tk->prefix_len <= tk->n_prompt ? tk->prefix_len : 0;
    for (uint32_t q2 = 0; q2 < S->prefix_len; q2++) S->prefix[q2] = pids[q2];
    S->parent = -1; S->child = -1; S->nchild = 0; VU32(S->cancel_req) = 0; S->ask_allow = 0;
    S->task_id = tk->task_id; S->max_new = tk->max_new; S->think = c->think; VU32(S->ntok) = 0;
    S->turn_limit = P.max_turns ? P.max_turns : 50;
    S->gen++;
    S->rid = ((uint64_t)(S->gen & 0x7FFFFFFFu) << 32) | (uint32_t)k;
    __threadfence();
    VU32(S->state) = AS_GEN;                 // before its SUBMIT: its tokens can come back at once
    *ids = pids;
    return (int)tk->n_prompt;
}

__device__ __noinline__ int agd_step_t0(Agd *D, int k) {
    long long t0 = clock64();
    int st = sbx_agent_step(D->slot[k].ag);
    agd_stat(D, ST_TOOL_CYC, (unsigned long long)(clock64() - t0));
    return st;
}

// W_TURN: the turn's tokens are in. Returns -1 if the task ended (cancel its request), else the step status.
__device__ __noinline__ int agd_turn_t0(Agd *D, int k) {
    AgdSlot *S = &D->slot[k];
    SbxAgent *g = S->ag;
    int nc = sbx_agent_begin(g, D->T, S->turn, (int)VU32(S->ntok));
    agd_event(D, S->task_id, nc ? EV_TURN : EV_FINAL, g->turns, 0, 0, 0, 0, g->text, (uint32_t)g->text_len);
    VU32(S->ntok) = 0;
    if (nc == 0 || g->turns > S->turn_limit) { agd_finish_t0(D, k, nullptr); return -1; }
    return agd_step_t0(D, k);
}

// W_JAIL: the host jail answered the agent's escalated call: apply its workspace changes and output, continue.
__device__ __noinline__ int agd_jail_t0(Agd *D, int k) {
    AgdCtrl *c = D->ctl;
    AgdSlot *S = &D->slot[k];
    SbxAgent *g = S->ag;
    uint8_t *slot = D->jr + (S->jr_seq % c->njail) * (size_t)c->jail_bytes;
    const AgdJailRes *jr = (const AgdJailRes *)slot;
    const uint8_t *out = slot + sizeof(AgdJailRes);
    sbx_agent_gc(g);                              // room for the changed files (no VFS mark is live here)
    // apply workspace changes, then deletions
    const uint8_t *q = out + jr->out_len;
    uint32_t nf; memcpy(&nf, q, 4); q += 4;
    uint8_t *rel = g->text;
    for (uint32_t f = 0; f < nf; f++) {
        uint32_t pl, dl; memcpy(&pl, q, 4); q += 4; const uint8_t *pp = q; q += pl; memcpy(&dl, q, 4); q += 4;
        int r = sbx_path_norm((const uint8_t *)"", 0, pp, pl, rel);
        if (r > 0) sbx_vfs_write(g->C.V, rel, (uint32_t)r, q, dl);
        q += dl;
    }
    uint32_t nd; memcpy(&nd, q, 4); q += 4;
    for (uint32_t f = 0; f < nd; f++) {
        uint32_t pl; memcpy(&pl, q, 4); q += 4;
        int r = sbx_path_norm((const uint8_t *)"", 0, q, pl, rel);
        int i = r > 0 ? sbx_vfs_lookup(g->C.V, rel, (uint32_t)r) : -1;
        if (i >= 0) sbx_vfs_unlink(g->C.V, i);
        q += pl;
    }
    agd_record(g, out, jr->out_len, jr->exit);
    __threadfence_system();
    vstore64((volatile uint64_t *)&c->jr_head, S->jr_seq + 1);     // the response slot is free again
    st_rel(&D->jr_busy, 0);
    return agd_step_t0(D, k);
}

// W_REJECT: the engine refused the agent's next record (e.g. its context is full): end the task visibly.
__device__ __noinline__ void agd_reject_t0(Agd *D, int k) {
    AgdSlot *S = &D->slot[k];
    const char *msg = "Error: the engine rejected the next turn (the context is full); the task was stopped.";
    agd_event(D, S->task_id, EV_ERROR, S->ag->turns, 0, 0, 0, S->rej_code, (const uint8_t *)msg, sbx_strlen(msg));
    agd_finish_t0(D, k, "Error: the subagent stopped (its context is full).");
}

// AG_ASK: tell the client what the agent wants to run and why the policy stops it; wait for Client.approve.
__device__ __noinline__ void agd_ask_t0(Agd *D, AgdSlot *S) {
    SbxAgent *g = S->ag;
    const SbxCall &cl = g->calls[g->next_call];
    const SbxParam *p = sbx_param(cl, cl.tool == TOOL_WEBFETCH ? "url" : "command");
    uint8_t *b = S->seg; uint32_t n = 0;
    for (uint32_t k = 0; k < g->out.n && n < 4096; k++) b[n++] = g->out.p[k];
    b[n++] = 0;
    if (p) for (uint32_t k = 0; k < p->nv && n < 60000; k++) b[n++] = p->val[k];
    VU32(S->state) = AS_WAIT_ASK;
    __threadfence();
    agd_event(D, S->task_id, EV_ASK, g->turns, (uint32_t)g->next_call, (uint32_t)g->last_place[g->next_call], V_ASK, 0, b, n);
}
__device__ __noinline__ int agd_asked_t0(Agd *D, int k) {
    AgdSlot *S = &D->slot[k];
    long long t0 = clock64();
    int st = sbx_agent_asked(S->ag, S->ask_allow == 1);
    if (S->ask_allow != 1) S->ask_allow = 0;
    agd_stat(D, ST_TOOL_CYC, (unsigned long long)(clock64() - t0));
    return st;
}

// The client cancelled the task (or its parent's): end it visibly at this job, with its export.
__device__ __noinline__ void agd_cancel_t0(Agd *D, int k) {
    AgdSlot *S = &D->slot[k];
    const char *msg = "Error: the task was cancelled by the client.";
    agd_event(D, S->task_id, EV_ERROR, S->ag->turns, 0, 0, 0, -1, (const uint8_t *)msg, sbx_strlen(msg));
    agd_finish_t0(D, k, "Error: the subagent was cancelled.");
}

// W_JAIL for a cancelled agent: free the response slot without applying it.
__device__ __noinline__ void agd_jail_drop_t0(Agd *D, int k) {
    __threadfence_system();
    vstore64((volatile uint64_t *)&D->ctl->jr_head, D->slot[k].jr_seq + 1);
    st_rel(&D->jr_busy, 0);
}

// Thread 0 of a worker: claim one posted job. Returns the slot or -1.
__device__ __noinline__ int agd_claim(Agd *D, int *job, uint32_t *scan) {
    const uint32_t nw = (D->max_agents + 31) / 32;
    for (uint32_t i = 0; i < nw; i++) {
        const uint32_t w = (*scan + i) % nw;
        uint32_t m = VU32(D->work_mask[w]);
        while (m) {
            const int b = __ffs((int)m) - 1; m &= m - 1;
            const int k = (int)(w * 32 + b);
            AgdSlot *S = &D->slot[k];
            if (VU32(S->claim) || cas_acq(&S->claim, 0, 1) != 0) continue;
            const uint32_t j = ld_acq(&S->work);
            if (!j) { st_rel(&S->claim, 0); continue; }
            atomicAnd(&D->work_mask[w], ~(1u << b));
            *job = (int)j; *scan = w + 1;
            return k;
        }
    }
    return -1;
}

__device__ __forceinline__ void agd_release(Agd *D, int k, int free_slot) {
    AgdSlot *S = &D->slot[k];
    st_rel(&S->work, 0);
    if (free_slot) st_rel(&S->state, AS_FREE);
    st_rel(&S->claim, 0);
}

// ------------------------------------------------------------------ the dispatcher (block 0, thread 0)
__device__ __noinline__ void agd_dispatch(Agd *D) {
    AgdCtrl *c = D->ctl;
    uint64_t hb = 0;
    const uint32_t nw = (D->max_agents + 31) / 32;
    for (uint32_t it = 1;; it++) {
        bool busy = false;
        vstore64((volatile uint64_t *)&c->heartbeat, ++hb);
        if (VU32(c->stop) || VU32(D->ectl->stop)) break;       // agentd's own stop, or the engine's
        // 1. a new task (one at a time: its ring slot must stay valid until the worker has written its SUBMIT)
        if (!ld_acq(&D->init_busy)) {
            const uint64_t head = vload64((volatile uint64_t *)&c->task_head);
            if (vload64((volatile uint64_t *)&c->task_tail) > head) {
                const AgdTask *tk = (const AgdTask *)(D->task + (head % c->ntask) * (size_t)c->task_bytes);
                if (vload64((volatile const uint64_t *)&tk->seq) == head + 1)
                    for (int k = 0; k < (int)D->max_agents; k++) {
                        AgdSlot *S = &D->slot[k];
                        if (VU32(S->state) != AS_FREE || VU32(S->want)) continue;
                        if (atomicCAS(&S->state, (uint32_t)AS_FREE, (uint32_t)AS_INIT) != AS_FREE) continue;
                        S->task_seq = head;
                        VU32(D->init_busy) = 1;
                        agd_post(D, k, W_INIT);
                        busy = true;
                        break;
                    }
            }
        }
        // 2. tokens from the engine: route each to its agent (the request id holds the slot index)
        {
            const volatile uint64_t *tt = (const volatile uint64_t *)((uint8_t *)D->ectl + offsetof(GcpuCtrl, lane_out) + 16 * D->lane + 8);
            const uint64_t tail = *tt;
            const uint64_t head0 = D->tok_head;
            while (D->tok_head < tail) {
                volatile GcpuTok *r = (volatile GcpuTok *)&D->etok[D->tok_head % D->tok_cap];
                uint64_t seq = r->seq, rid = r->req_id; uint32_t idx = r->index, tokv = r->token, fl = r->flags, ck = r->check;
                uint32_t want = fmix32(term((uint32_t)seq, 0) + term((uint32_t)rid, 1) + term(idx, 2) + term(tokv, 3) + term(fl, 4));
                if (seq != D->tok_head || ck != want) break;          // not complete yet: next iteration
                D->tok_head++;
                const uint32_t k = (uint32_t)rid;
                if (k >= D->max_agents) continue;
                AgdSlot *S = &D->slot[k];
                if (VU64(S->rid) != rid || VU32(S->state) != AS_GEN) continue;
                if (!(fl & (GCPU_TOK_CANCELLED | GCPU_TOK_REJECTED))) {
                    const uint32_t n = VU32(S->ntok);
                    if (n < S->tok_cap) { S->turn[n] = (int32_t)tokv; VU32(S->ntok) = n + 1; }
                }
                if (fl & GCPU_TOK_CANCELLED) VU32(S->state) = AS_FREE;
                else if (fl & GCPU_TOK_REJECTED) { S->rej_code = (int32_t)tokv; VU32(S->state) = AS_BUSY; agd_post(D, (int)k, W_REJECT); }
                else if (fl & GCPU_TOK_FINAL) { VU32(S->state) = AS_BUSY; agd_post(D, (int)k, W_TURN); }
            }
            if (D->tok_head != head0) {
                volatile uint64_t *th = (volatile uint64_t *)((uint8_t *)D->ectl + offsetof(GcpuCtrl, lane_in) + 16 * D->lane + 8);
                *th = D->tok_head;
                busy = true;
            }
        }
        // 2b. cancellations from the client: the task and its subagents end at their next job (a generating agent
        //     at once: its request is cancelled now)
        {
            const uint64_t head = vload64((volatile uint64_t *)&c->cancel_head);
            if (vload64((volatile uint64_t *)&c->cancel_tail) > head) {
                const uint64_t id = vload64((volatile uint64_t *)&c->cancel_ids[head % 32]);
                for (int k = 0; k < (int)D->max_agents; k++) {
                    AgdSlot *S = &D->slot[k];
                    const uint32_t st = VU32(S->state);
                    if (st == AS_FREE || st == AS_INIT || VU64(S->task_id) != id || S->parent >= 0) continue;
                    for (int q = k, depth = 0; q >= 0 && depth < 8; q = D->slot[q].child, depth++) {
                        AgdSlot *Q = &D->slot[q];
                        VU32(Q->cancel_req) = 1;
                        __threadfence();
                        const uint32_t qs = VU32(Q->state);
                        if (qs == AS_GEN || qs == AS_WAIT_ASK) { VU32(Q->state) = AS_BUSY; agd_post(D, q, W_CANCEL); }
                    }
                    break;
                }
                vstore64((volatile uint64_t *)&c->cancel_head, head + 1);
                busy = true;
            }
        }
        // 2c. the user's answers to EV_ASK (task id as in the event: a subagent's own id)
        {
            const uint64_t head = vload64((volatile uint64_t *)&c->approve_head);
            if (vload64((volatile uint64_t *)&c->approve_tail) > head) {
                const uint64_t id = vload64((volatile uint64_t *)&c->approve[head % 32].task_id);
                const uint32_t call = VU32(c->approve[head % 32].call), allow = VU32(c->approve[head % 32].allow);
                for (int k = 0; k < (int)D->max_agents; k++) {
                    AgdSlot *S = &D->slot[k];
                    if (VU32(S->state) != AS_WAIT_ASK || VU64(S->task_id) != id || (uint32_t)S->ag->next_call != call) continue;
                    S->ask_allow = allow ? 1u : 2u;
                    VU32(S->state) = AS_BUSY;
                    agd_post(D, k, W_ASKED);
                    break;
                }
                vstore64((volatile uint64_t *)&c->approve_head, head + 1);
                busy = true;
            }
        }
        // 3. a jail answer (one at a time: its ring slot must stay valid until the worker has applied it)
        if (!ld_acq(&D->jr_busy)) {
            const uint64_t head = vload64((volatile uint64_t *)&c->jr_head);
            if (vload64((volatile uint64_t *)&c->jr_tail) > head) {
                const AgdJailRes *jr = (const AgdJailRes *)(D->jr + (head % c->njail) * (size_t)c->jail_bytes);
                if (vload64((volatile const uint64_t *)&jr->seq) == head + 1) {
                    const uint32_t k = VU32(*(uint32_t *)&jr->agent);
                    AgdSlot *S = k < D->max_agents ? &D->slot[k] : nullptr;
                    if (S && VU32(S->state) == AS_WAIT_JAIL && VU64(S->task_id) == VU64(*(uint64_t *)&jr->task_id)) {
                        S->jr_seq = head;
                        VU32(D->jr_busy) = 1;
                        VU32(S->state) = AS_BUSY;
                        agd_post(D, (int)k, W_JAIL);
                    } else vstore64((volatile uint64_t *)&c->jr_head, head + 1);   // stale: drop it
                    busy = true;
                }
            }
        }
        // 4. hand posted jobs to the workers (a slot runs one job at a time)
        for (uint32_t w = 0; w < nw; w++) {
            if (!VU32(D->want_mask[w])) continue;
            uint32_t m = atomicExch(&D->want_mask[w], 0u);
            __threadfence();
            while (m) {
                const int b = __ffs((int)m) - 1; m &= m - 1;
                AgdSlot *S = &D->slot[w * 32 + b];
                if (ld_acq(&S->work) != 0) { atomicOr(&D->want_mask[w], 1u << b); continue; }   // still running
                const uint32_t j = atomicExch(&S->want, 0u);
                if (!j) continue;
                st_rel(&S->work, j);
                atomicOr(&D->work_mask[w], 1u << b);
                busy = true;
            }
        }
        // 5. counters for the host
        if ((it & 31) == 0 && g_py) {
            D->stat[ST_PY_CALLS] = VU64(g_py->calls); D->stat[ST_PY_INSTR] = VU64(g_py->instr); D->stat[ST_PY_NS] = VU64(g_py->run_ns);
        }
        if ((it & 31) == 0)
            for (int i = 0; i < AGD_STATS; i++) vstore64((volatile uint64_t *)&c->stat[i], (uint64_t)VU64(D->stat[i]));
        if (!busy) __nanosleep(2000);
    }
    VU32(D->stop) = 1;
    __threadfence();
    for (int i = 0; i < AGD_STATS; i++) vstore64((volatile uint64_t *)&c->stat[i], (uint64_t)VU64(D->stat[i]));
}

// ------------------------------------------------------------------ a worker (blocks 1..W)
__device__ __noinline__ void agd_worker(Agd *D) {
    __shared__ int sh[3 * 256 + 8];
    __shared__ int k_s, job_s, st_s, n_s, stop_s, free_s, child_k, at0, nseg;
    __shared__ const int32_t *ids_s;
    __shared__ const uint8_t *seg_p[4 * SBX_MAXCALLS + 8];
    __shared__ int seg_n[4 * SBX_MAXCALLS + 8], seg_special[4 * SBX_MAXCALLS + 8];
    const int t = threadIdx.x;
    uint32_t scan = blockIdx.x;
    for (;;) {
        if (t == 0) { stop_s = VU32(D->stop); k_s = stop_s ? -1 : agd_claim(D, &job_s, &scan);
                      if (k_s >= 0) { if (g_agd_ctl && blockIdx.x <= AGD_MAX_WORKERS) *(volatile uint32_t *)&g_agd_ctl->wmon[blockIdx.x - 1].agent = (uint32_t)k_s;
                                      agd_wmon(AGW_JOB, (uint32_t)job_s, true); } }
        __syncthreads();
        if (stop_s) break;
        if (k_s < 0) { if (t == 0) __nanosleep(5000); __syncthreads(); continue; }
        const int k = k_s;
        AgdSlot *S = &D->slot[k];
        long long tj = clock64();
        if (t == 0) { free_s = 0; st_s = -2; }        // st_s: the agent's step status (-2: nothing more this job)
        __syncthreads();
        if (job_s == W_INIT) {
            if (t == 0) n_s = agd_init_t0(D, k, &ids_s);
            __syncthreads();
            agd_submit(D, GCPU_REQ_SUBMIT, S->rid, ids_s, (uint32_t)n_s, S->max_new, true, S->prefix_len, S->sample);
            if (t == 0) { vstore64((volatile uint64_t *)&D->ctl->task_head, S->task_seq + 1); st_rel(&D->init_busy, 0); }
        } else if (job_s == W_REJECT) {
            if (t == 0) agd_reject_t0(D, k);
            __syncthreads();
            agd_submit(D, GCPU_REQ_CANCEL, S->rid, 0, 0, 0, false);
            if (t == 0) free_s = 1;
        } else if (job_s == W_CANCEL || VU32(S->cancel_req)) {
            if (t == 0) { if (job_s == W_JAIL) agd_jail_drop_t0(D, k); agd_cancel_t0(D, k); }
            __syncthreads();
            agd_submit(D, GCPU_REQ_CANCEL, S->rid, 0, 0, 0, false);
            if (t == 0) free_s = 1;
        } else {
            if (t == 0) st_s = job_s == W_TURN ? agd_turn_t0(D, k) : job_s == W_JAIL ? agd_jail_t0(D, k) :
                               job_s == W_ASKED ? agd_asked_t0(D, k) : agd_step_t0(D, k);
            __syncthreads();
            if (st_s == -1) {                          // the task ended: cancel its request (frees its KV)
                agd_submit(D, GCPU_REQ_CANCEL, S->rid, 0, 0, 0, false);
                if (t == 0) { free_s = 1; st_s = -2; }
            }
        }
        __syncthreads();
        while (st_s >= 0) {
            if (st_s == AG_ESCALATE) {
                if (t == 0) { agd_escalate(D, S, k); st_s = -2; }
            } else if (st_s == AG_ASK) {
                if (t == 0) { agd_ask_t0(D, S); st_s = -2; }
            } else if (st_s == AG_SPAWN) {
                // task tool: a child agent on the same workspace; prompt = parent's system/tools prefix + this user turn
                if (t == 0) agd_spawn_setup(D, S, k, seg_p, seg_n, seg_special, &nseg, &child_k, &at0);
                __syncthreads();
                if (child_k >= 0) {
                    AgdSlot *Cs = &D->slot[child_k];
                    int at = at0;
                    for (int sgi = 0; sgi < nseg; sgi++) {
                        if (seg_special[sgi] >= 0) { if (t == 0) Cs->resume[at] = seg_special[sgi]; at++; continue; }
                        at += agd_encode(D, Cs, seg_p[sgi], seg_n[sgi], Cs->resume + at, (int)Cs->resume_cap - at, sh);
                        __syncthreads();
                    }
                    __syncthreads();
                    if (at > (int)D->max_prompt) at = (int)D->max_prompt;
                    agd_submit(D, GCPU_REQ_SUBMIT, Cs->rid, Cs->resume, (uint32_t)at, Cs->max_new, true, (uint32_t)at0, S->sample);
                    if (t == 0) st_s = -2;
                } else if (t == 0) st_s = agd_step_t0(D, k);   // the call was answered with an error: continue
            } else {
                // all results of the turn are in: events, then the RESUME tokens built with the block encoder
                if (t == 0) agd_resume_setup(D, S, seg_p, seg_n, seg_special, &nseg);
                __syncthreads();
                long long t0 = clock64();
                int at = 0;
                for (int s = 0; s < nseg; s++) {
                    if (seg_special[s] >= 0) { if (t == 0) S->resume[at] = seg_special[s]; at++; continue; }
                    at += agd_encode(D, S, seg_p[s], seg_n[s], S->resume + at, (int)S->resume_cap - at, sh);
                    __syncthreads();
                }
                if (t == 0) { agd_stat(D, ST_ENC_CYC, (unsigned long long)(clock64() - t0)); VU32(S->state) = AS_GEN; __threadfence(); }
                __syncthreads();
                if (at > (int)D->max_prompt) at = (int)D->max_prompt;   // the engine rejects longer records
                agd_submit(D, GCPU_REQ_RESUME, S->rid, S->resume, (uint32_t)at, S->max_new, true, 0, S->sample);
                if (t == 0) { agd_stat(D, ST_TURNS, 1); agd_stat(D, ST_CALLS, (unsigned long long)S->ag->ncalls); st_s = -2; }
            }
            __syncthreads();
        }
        if (t == 0) {
            agd_stat(D, ST_JOBS, 1); agd_stat(D, ST_JOB_CYC, (unsigned long long)(clock64() - tj));
            agd_release(D, k, free_s);
            agd_wmon(AGW_IDLE, 0, false);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) agd_kernel(Agd *D) {
    if (blockIdx.x == 0) { if (threadIdx.x == 0) agd_dispatch(D); }
    else agd_worker(D);
    if (threadIdx.x == 0 && atomicAdd(&D->exited, 1u) == gridDim.x - 1) {   // the last block out
        D->ctl->state = 2;
        __threadfence_system();
    }
}

// Warm-up: a launch right after cudaDeviceSetLimit makes the driver allocate the device-wide local memory now,
// while the GPU is idle. (A later first launch would have to reallocate it, which waits for an idle device: a
// deadlock behind a resident kernel.) The recursion makes the kernel use the full stack limit.
__device__ __noinline__ int agd_warm_rec(volatile int *p, int d) { int x[8]; for (int k = 0; k < 8; k++) x[k] = p[k % 2] + d; return d > 0 ? agd_warm_rec(p, d - 1) + x[d % 8] : x[0]; }
__global__ void agd_warm(int *p) { int v[2] = {0, 1}; int r = agd_warm_rec(v, 2); if (p && r == 12345) *p = r; }

// ------------------------------------------------------------------ host API (called from the boot process)
struct AgdHost { Agd *D; AgdCtrl *ctl; size_t bytes; cudaStream_t s; uint8_t *tokimg; int folded; uint32_t nworkers; };

#define HCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "agentd: %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return -1; } } while (0)

extern "C" size_t agentd_region_bytes(uint32_t ntask, uint32_t task_bytes, uint32_t nev, uint32_t ev_bytes, uint32_t njail, uint32_t jail_bytes) {
    return 4096 + (size_t)ntask * task_bytes + (size_t)nev * ev_bytes + 2 * (size_t)njail * jail_bytes;
}

// Phase 1 (before the engine's resident loop is launched: allocations, copies and the stack limit would wait
// for an idle device afterwards): claim a lane, create the region, load tables, carve the agents.
// shm_name: the agentd region (/dev/shm/<shm_name>); engine_shm: the engine region's host pointer.
// Workers: AGENTD_WORKERS = explicit worker-block count (power-user override), unset/0 = auto: an SM-aware
// cap. Each resident agd block has a register footprint that fills one Ampere SM register file (256 threads x
// ~254 regs ~ 65K of 65,536), so workers+dispatcher must stay a small fraction of multiProcessorCount or the
// inference kernels starve (GA107/A2 with 10 SMs deadlocks at 4 workers; see docs/MULTI_ENGINE_2026-12-13.md).
extern "C" int agentd_prepare(void *engine_shm, const char *shm_name, const char *tok_path, uint32_t max_agents, uint32_t think,
                            uint32_t ino, uint64_t data_bytes, uint64_t arena_bytes, uint32_t max_turn_tokens, void **out) {
    if (max_agents > AGD_MAX_AGENTS) max_agents = AGD_MAX_AGENTS;
    if (max_agents == 0) max_agents = 1;
    const char *wenv = getenv("AGENTD_WORKERS");
    uint32_t nworkers = wenv ? (uint32_t)atoi(wenv) : 0u;   // 0 = auto (SM-aware)
    if (nworkers == 0u) {
        // auto: cap total resident agd blocks (workers + dispatcher) at 20% of the SMs so the engine keeps
        // headroom: A2/GA107 (10 SM) -> 1 worker; A2000 (26) -> 4; 3060 (28) -> 4; 4070 Ti (60) -> 11.
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.multiProcessorCount > 0) {
            uint32_t budget = (uint32_t)prop.multiProcessorCount / 5u;
            if (budget < 2u) budget = 2u;
            nworkers = budget - 1u;
        } else {
            nworkers = 4u;
        }
    }
    if (nworkers < 1) nworkers = 1;
    if (nworkers > AGD_MAX_WORKERS) nworkers = AGD_MAX_WORKERS;
    if (nworkers > max_agents) nworkers = max_agents;
    GcpuCtrl *ec = (GcpuCtrl *)engine_shm;
    // claim a lane (boot time: no client is connected yet)
    int lane = -1;
    for (uint32_t k = 0; k < ec->nlanes; k++)
        if (ec->lane_in[k].tok_head == GCPU_CLIENT_OFF && ec->lane_in[k].req_tail == ec->lane_out[k].req_head) { lane = (int)k; break; }
    if (lane < 0) { fprintf(stderr, "agentd: no free engine lane\n"); return -1; }
    ec->lane_in[lane].tok_head = ec->lane_out[lane].tok_tail;
    // region
    const uint32_t ntask = 16, task_bytes = 8u << 20, nev = 4096, ev_bytes = 64u << 10, njail = 8, jail_bytes = 32u << 20;
    size_t bytes = agentd_region_bytes(ntask, task_bytes, nev, ev_bytes, njail, jail_bytes);
    char path[256]; snprintf(path, sizeof path, "/dev/shm/%s", shm_name);
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0 || ftruncate(fd, (off_t)bytes) != 0) { fprintf(stderr, "agentd: cannot create %s\n", path); return -1; }
    uint8_t *base = (uint8_t *)mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return -1;
    memset(base, 0, 4096);
    HCK(cudaHostRegister(base, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable));
    AgdCtrl *ctl = (AgdCtrl *)base;
    ctl->max_agents = max_agents; ctl->think = think; ctl->ntask = ntask; ctl->task_bytes = task_bytes; ctl->nev = nev;
    ctl->ev_bytes = ev_bytes; ctl->njail = njail; ctl->jail_bytes = jail_bytes; ctl->lane = (uint32_t)lane;
    ctl->nworkers = nworkers;
    // device views
    uint8_t *dbase, *debase;
    HCK(cudaHostGetDevicePointer((void **)&dbase, base, 0));
    if (cudaHostGetDevicePointer((void **)&debase, engine_shm, 0) != cudaSuccess) {   // not registered (test harness)
        cudaGetLastError();
        HCK(cudaHostRegister(engine_shm, ec->tok_off + (size_t)ec->nlanes * ec->tok_cap * sizeof(GcpuTok), cudaHostRegisterMapped | cudaHostRegisterPortable));
        HCK(cudaHostGetDevicePointer((void **)&debase, engine_shm, 0));
    }
    Agd H; memset(&H, 0, sizeof(H));
    H.ctl = (AgdCtrl *)dbase;
    H.task = dbase + 4096; H.ev = H.task + (size_t)ntask * task_bytes; H.jq = H.ev + (size_t)nev * ev_bytes; H.jr = H.jq + (size_t)njail * jail_bytes;
    H.ectl = (GcpuCtrl *)debase;
    H.req_cap = ec->req_cap; H.req_rec_bytes = ec->req_rec_bytes; H.tok_cap = ec->tok_cap; H.max_prompt = ec->max_prompt;
    H.ereq = debase + ec->req_off + (size_t)lane * ec->req_cap * ec->req_rec_bytes;
    H.etok = (GcpuTok *)(debase + ec->tok_off + (size_t)lane * ec->tok_cap * sizeof(GcpuTok));
    H.tok_head = ec->lane_out[lane].tok_tail; H.req_tail = ec->lane_in[lane].req_tail; H.lane = (uint32_t)lane;
    H.nworkers = nworkers; H.max_agents = max_agents;
    { const char *go = getenv("AGENTD_GPU_ONLY"); H.gpu_only = go && atoi(go) ? 1u : 0u; ctl->gpu_only = H.gpu_only; }
    // tokenizer tables in device memory
    FILE *f = fopen(tok_path, "rb"); if (!f) { fprintf(stderr, "agentd: no tokenizer tables %s\n", tok_path); return -1; }
    fseek(f, 0, SEEK_END); long tn = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> img(tn); if (fread(img.data(), 1, tn, f) != (size_t)tn) return -1; fclose(f);
    uint8_t *dimg; HCK(cudaMalloc(&dimg, tn)); HCK(cudaMemcpy(dimg, img.data(), tn, cudaMemcpyHostToDevice));
    if (sbx_tok_load_at(&H.T, img.data(), dimg, tn) != 0) return -1;
    // agents: one allocation each (workspace, arena, buffers) + turn/resume/segment/encoder buffers
    // results are capped at SBX_MAX_RESULT bytes per call (16 calls a turn), so 1 MiB holds a turn and a text
    // segment is at most ~3 x 30 KB after sanitizing: the encoder scratch is sized for 256 Ki bytes
    SbxAgentSizes z{ino, data_bytes, arena_bytes, 4u << 20, 4u << 20, 1u << 20};
    const uint64_t SEGMAX = 256u << 10;
    size_t ab = (sbx_agent_bytes(z) + 255) & ~(size_t)255;
    uint32_t mp = ec->max_prompt;
    {   // all agents up front: fail with the numbers rather than half-way
        const size_t per = ab + 4ull * 16384 + 4ull * max_turn_tokens + 4ull * (mp + 64) + 8ull * (z.res + 65536) +
                           4ull * (SBX_BPE_SCRATCH(SEGMAX) + SEGMAX + 4096);
        size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
        fprintf(stderr, "agentd: %.1f GiB free; %u agents need %.1f GiB (%.0f MiB each)\n", fr / 1073741824.0, max_agents,
                per * (double)max_agents / 1073741824.0, per / 1048576.0);
        if (per * (size_t)max_agents + (512ull << 20) > fr) {
            fprintf(stderr, "agentd: not enough device memory: lower --gpu-mem, the agent count or --agentd-data-mib/--agentd-arena-mib\n");
            return -1;
        }
    }
    std::vector<AgdSlot> hs(max_agents);
    memset(hs.data(), 0, sizeof(AgdSlot) * max_agents);
    for (uint32_t k = 0; k < max_agents; k++) {
        AgdSlot &S = hs[k];
        uint8_t *m; HCK(cudaMalloc(&m, ab)); HCK(cudaMemset(m, 0, sizeof(SbxAgent)));
        S.ag = (SbxAgent *)m;
        // the agent is (re)initialised on the device when a task arrives; set its sizes now
        SbxAgent tmpl; memset(&tmpl, 0, sizeof(tmpl));
        tmpl.V.ino_cap = z.ino; tmpl.V.data_cap = z.data; tmpl.A.cap = z.arena; tmpl.out.cap = (uint32_t)z.out;
        tmpl.text_cap = (int)z.text; tmpl.res_cap = (uint32_t)z.res;
        HCK(cudaMemcpy(m, &tmpl, sizeof(SbxAgent), cudaMemcpyHostToDevice));
        S.tok_cap = max_turn_tokens; S.resume_cap = mp + 64;
        S.prefix_cap = 16384; S.prefix_len = 0; S.parent = S.child = -1;
        HCK(cudaMalloc(&S.prefix, 4ull * S.prefix_cap));
        HCK(cudaMalloc(&S.turn, 4ull * max_turn_tokens));
        HCK(cudaMalloc(&S.resume, 4ull * (mp + 64)));
        HCK(cudaMalloc(&S.seg, 8ull * (z.res + 65536)));
        HCK(cudaMalloc(&S.escr, 4ull * (SBX_BPE_SCRATCH(SEGMAX) + SEGMAX + 4096)));
    }
    HCK(cudaMalloc(&H.slot, sizeof(AgdSlot) * max_agents));
    HCK(cudaMemcpy(H.slot, hs.data(), sizeof(AgdSlot) * max_agents, cudaMemcpyHostToDevice));
    Agd *dD; HCK(cudaMalloc(&dD, sizeof(Agd))); HCK(cudaMemcpy(dD, &H, sizeof(Agd), cudaMemcpyHostToDevice));
    {   // the worker mirror lives in the mapped control page; the per-call wall-clock deadline
        AgdCtrl *dctl = H.ctl;
        HCK(cudaMemcpyToSymbol(g_agd_ctl, &dctl, sizeof(dctl)));
        const char *dl = getenv("AGENTD_CALL_DEADLINE_S");
        uint64_t lim = (dl ? (uint64_t)atoll(dl) : 900ull) * 1000000000ull;
        HCK(cudaMemcpyToSymbol(g_call_limit_ns, &lim, sizeof(lim)));
    }
    {   // python3 on the GPU: AGENTD_PYTHON = zygote snapshot (python.snap); AGENTD_PY_SLOTS calls at once (default:
        // the worker count); AGENTD_PY_BUDGET instructions per call
        const char *ps = getenv("AGENTD_PY_SLOTS"), *pb = getenv("AGENTD_PY_BUDGET");
        uint32_t slots = ps ? (uint32_t)atoi(ps) : nworkers;
        void *py = pyvm_prepare(slots, pb ? (uint64_t)atoll(pb) : 400000000ull);
        HCK(cudaMemcpyToSymbol(g_py, &py, sizeof(py)));
        if (py) pyvm_set_stop(&dD->stop);
    }
    {   // the C toolchain on the GPU (cvm.h): AGENTD_CC_FS = its /usr image (tcc, musl); AGENTD_CC_SLOTS jobs at once
        // (default: the worker count); AGENTD_CC_BUDGET instructions per job. Without cvm.o linked: none.
        const char *cs = getenv("AGENTD_CC_SLOTS"), *cb = getenv("AGENTD_CC_BUDGET");
        void *cc = cvm_prepare ? cvm_prepare(cs ? (uint32_t)atoi(cs) : nworkers, cb ? (uint64_t)atoll(cb) : 1000000000ull) : nullptr;
        HCK(cudaMemcpyToSymbol(g_cvm, &cc, sizeof(cc)));
        if (cc) cvm_set_stop(&dD->stop);
        if (cc && cvm_set_mirror) cvm_set_mirror((uint8_t *)H.ctl + offsetof(AgdCtrl, cmon), (uint32_t)sizeof(H.ctl->cmon[0]), AGD_CMON);   // host-visible slot states
    }
    // per-thread stack: the deepest static tool chain is ~4.8 KB (kernel -> agent step -> shell -> grep) plus the
    // shell language's guarded recursion (SBX_SH_STACK, sbx_tools.h: sized for 7168); 7 KB costs ~1.4 GB of
    // device-wide local memory on an A100
    const char *stk = getenv("AGENTD_STACK");
    HCK(cudaDeviceSetLimit(cudaLimitStackSize, stk ? (size_t)atol(stk) : 7168));
    agd_warm<<<1, 32>>>(nullptr);
    HCK(cudaGetLastError());
    // CUDA 12 loads kernels lazily at their first launch, and that load can wait for an idle device: a first launch
    // behind the engine's resident loop never returns. Load the persistent kernel now, while the device is idle.
    { cudaFuncAttributes fa; HCK(cudaFuncGetAttributes(&fa, agd_kernel));
      fprintf(stderr, "agentd: kernel loaded (%zu B local per thread, %d regs)\n", fa.localSizeBytes, fa.numRegs);
      const size_t lim = stk ? (size_t)atol(stk) : 7168;
      // With -dc separate compilation, nvlink reports localSizeBytes == 0; use the measured 5120 B baseline so the stack guard stays conservative.
      const size_t base_local = fa.localSizeBytes ? fa.localSizeBytes : 5120;
      uint32_t room = lim > base_local + 576 + 1792 ? (uint32_t)(lim - base_local - 576) : 0u;   // 0: SBX_SH_STACK
      HCK(cudaMemcpyToSymbol(g_sh_room, &room, sizeof(room)));
      fprintf(stderr, "agentd: shell stack room %u B\n", room ? room : (uint32_t)SBX_SH_STACK); }
    HCK(cudaDeviceSynchronize());
    { size_t got = 0; cudaDeviceGetLimit(&got, cudaLimitStackSize);
      fprintf(stderr, "agentd: stack limit %zu B per thread\n", got);
      // make's recipes nest GPU shells (sbx_make.h): with a raised AGENTD_STACK they may use it (else make declines them)
      uint32_t mk_room = got > 7168 ? (uint32_t)(got - 4800 - 576) : 0;
      HCK(cudaMemcpyToSymbol(g_mk_stack_room, &mk_room, sizeof(mk_room)));
      HCK(cudaMemcpyToSymbol(g_sbx_sh_room, &mk_room, sizeof(mk_room))); }   // and the shell's own guard (sbx_tools.h)
    cudaStream_t s; HCK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    HCK(cudaDeviceSynchronize());
    AgdHost *h = new AgdHost{dD, ctl, bytes, s, dimg, 0, nworkers};
    *out = h;
    fprintf(stderr, "agentd: lane %d, %u agents x %.0f MiB, %u worker blocks, region /dev/shm/%s (%.0f MiB)%s\n", lane, max_agents,
            ab / 1048576.0, nworkers, shm_name, bytes / 1048576.0, H.gpu_only ? ", GPU-only (no host jail)" : "");
    return lane;
}

// Phase 2 (after the engine is launched): only a kernel launch on a non-blocking stream.
extern "C" int agentd_launch(void *hp) {
    AgdHost *h = (AgdHost *)hp;
    agd_kernel<<<1 + h->nworkers, 256, 0, h->s>>>(h->D);
    HCK(cudaGetLastError());
    if (pyvm_launch(nullptr) != 0) return -1;      // its own stream
    if (cvm_launch && cvm_launch(nullptr) != 0) return -1;   // the C toolchain's kernel: its own stream
    h->ctl->magic = AGD_MAGIC; h->ctl->version = 2; h->ctl->state = 1;
    return 0;
}

// Fold agentd into the engine's resident graph: its persistent kernel becomes an independent root node next to the
// engine's WHILE loop (the engine instantiates the graph again afterwards). Then agentd_mark_running after the launch.
extern "C" int agentd_fold(void *hp, void *graph) {
    AgdHost *h = (AgdHost *)hp;
    if (!graph) { fprintf(stderr, "agentd: no resident graph to fold into\n"); return -1; }
    void *args[] = {&h->D};
    cudaKernelNodeParams kp = {};
    kp.func = (void *)agd_kernel; kp.gridDim = dim3(1 + h->nworkers); kp.blockDim = dim3(256); kp.sharedMemBytes = 0; kp.kernelParams = args;
    cudaGraphNode_t n; HCK(cudaGraphAddKernelNode(&n, (cudaGraph_t)graph, nullptr, 0, &kp));
    if (pyvm_fold(graph) != 0) return -1;          // python3's kernel: another root node
    if (cvm_fold && cvm_fold(graph) != 0) return -1;   // the C toolchain's kernel: another root node
    h->folded = 1;
    return 0;
}
extern "C" int agentd_mark_running(void *hp) {
    AgdHost *h = (AgdHost *)hp;
    h->ctl->magic = AGD_MAGIC; h->ctl->version = 2; h->ctl->state = 1;
    return 0;
}

extern "C" int agentd_start(void *engine_shm, const char *shm_name, const char *tok_path, uint32_t max_agents, uint32_t think,
                            uint32_t ino, uint64_t data_bytes, uint64_t arena_bytes, uint32_t max_turn_tokens, void **out) {
    int lane = agentd_prepare(engine_shm, shm_name, tok_path, max_agents, think, ino, data_bytes, arena_bytes, max_turn_tokens, out);
    if (lane < 0) return lane;
    return agentd_launch(*out) == 0 ? lane : -1;
}

extern "C" int agentd_query(void *hp) {
    AgdHost *h = (AgdHost *)hp;
    if (h->folded) return *(volatile uint32_t *)&h->ctl->state == 2 ? 0 : 600;   // part of the engine's graph
    return (int)cudaStreamQuery(h->s);
}
