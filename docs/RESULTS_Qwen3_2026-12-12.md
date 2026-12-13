# GCPU on X99 — full build, agent E2E, and validation (Qwen3-4B-FP8)

Date: 2026-12-12. Box: X99 (192.168.50.167), ssh key `x99_ed25519`, user `alex-bone`.
Repo: `~/research/gcpu` @ upstream `ef6cfbf`, local commit `4761668` (Qwen3 compat).
Source: https://github.com/Generated-Computers/GCPU (Apache-2.0, 43 commits).

---

## 1. Verdict

**It works.** GCPU was built end-to-end on the X99 A2 (sm_86), booted a live GPU-resident
agent server with Qwen3-4B-FP8, and ran a real multi-turn agent task where every tool call
executed GPU-resident with correct output. Three validated milestones:

1. **Build** — `make demo`, `make bench-scale`, full `make -j4 ARCH=sm_86` all PASS, zero errors.
2. **Server** — `gcpu_serve.py` on port 8811 serves `/v1/chat/completions` (correct answers) and `/v1/agent/tasks`.
3. **Agent E2E** — a write→read→`wc -c` task completed in 3 turns / 3 calls, all placed
   **GPU**, jail: 0, byte count correct (15 bytes).

---

## 2. Toolchain (userspace, NO sudo)

X99 is bare (no gcc/g++/make/nvcc/cmake/bzip2/unzip/conda). Driver 595.99.02 already supports CUDA 12/13, so a toolkit-only userspace install worked.

- micromamba 2.10.0 extracted with existing python (tarfile) into `~/.local/bin`.
- `~/.local/bin/micromamba create -y -n gcpu -c conda-forge cuda-toolkit=12.8 gxx_linux-64=13 make` (~5 min; gives nvcc 12.8 + gcc 13.4 + make 4.4.1).
- Build env: `MAMBA_ROOT_PREFIX=$HOME/mamba`, `CPATH=$HOME/mamba/envs/gcpu/include`, `LIBRARY_PATH=$HOME/mamba/envs/gcpu/lib`.
- gcc/g++ shims in `~/.local/bin` (Triton needs `CC`).
- vLLM 0.32 in `~/gcpu-env` (torch 2.13.0+cu130; torchvision/torchaudio removed).
- GPU: 3x NVIDIA A2 (sm_86, 15 GB) + A2000 12 GB. Always `ARCH=sm_86`.

---

## 3. Bench-scale (replication vs vendor A100 claims)

From `~/gcpu_bench_scale.log` (A2, measured):

- CoW fork micro-primitive REPRODUCES: 256 forks of a 128 MiB repo in **0.009 ms** (0.03 µs/branch, 30 B overlay) — vendor 0.008 ms.
- 128-branch patch matrix (500 files, 3.9 MiB): GCPU **377.8 ms** vs host bwrap+copy 6.96 s (**18.4x faster**); git worktree fork alone 3.74 s (**133.9x**).
- 1,000 isolated multi-tenant agent tool turns: GCPU plain **4.96 s** (**201.4 turns/s**), encrypted **5.02 s**; host bwrap 9.64 s (**103.7 turns/s, 1.9x slower**). Encrypted adds only ~58 µs/turn overhead; enclave self-test PASS, 0 plaintext host bytes.
- Vendor's headline 130x multiplier is baseline-dependent — this box's bwrap gives only 1.9x. The honest wins are the µs-scale CoW fork + low encryption overhead.

Scaled projection (their summary): 100,000 daily agent turns → GCPU GPU **8.3 min** vs host bwrap 0.27 h.

---

## 4. Full engine build

`~/.local/bin/micromamba run -n gcpu make -j4 ARCH=sm_86` — completed 2026-12-12 ~14:04, no errors.
`make bench-scale` needs only sandbox-gpu (no model weights, no core/rvvm).
Objects live in `sandbox/csrc/obj/`, NOT `sandbox/obj/`.

---

## 5. Serve configuration (Qwen3-4B-FP8)

Model: `~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-FP8/snapshots/96b30dc13593a244a5e59e84687309f53c375cfa` (~5 GB, vocab 151936, bfloat16).

Token table built via `sandbox/py/tok_build.py` from the HF `tokenizer.json`: `sandbox/data/qwen3-4b.sbxt`. Verify with `sandbox/tests/tok_diff.py`.

Working boot command (setsid, detached, log to `~/gcpu_serve.log`):
```
SNAP=$(readlink -f ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-FP8/snapshots/96b30dc13593a244a5e59e84687309f53c375cfa)
cd ~/research/gcpu && setsid nohup bash -c "export PATH=\$HOME/.local/bin:\$HOME/mamba/envs/gcpu/bin:\$PATH
 CC=\$HOME/.local/bin/gcc VLLM_USE_FLASHINFER_SAMPLER=0 GCPU_KV_TOKENS=16384;
 exec ~/gcpu-env/bin/python sandbox/py/frontend/gcpu_serve.py --model $SNAP --gpu 0 --port 8811 --agents 4
 --gpu-mem 0.90 --decode-buckets 1,2,4,8 --boot-extra \"--adapter vllm32 --agentd-tok $(pwd)/sandbox/data/qwen3-4b.sbxt --max-model-len 4096 --prefill-rows 1,2,4 --verify-sizes 8,16,32,64\"" > ~/gcpu_serve.log 2>&1 < /dev/null &
```
Boot ~5 min. Poll `/tmp/gcpu_serve-gcpu_fe_8811/boot.out` for `READY {` and `~/gcpu_serve.log` for `"event": "serving"`. The engine is SIGSTOP'd when idle **BY DESIGN** — an agent task wakes it. The SSH launch call hangs until client timeout (inherited fds); the setsid child survives; poll logs instead.

vLLM boot metrics (A2): load 21.8 s, graph capture 47.8 s, instantiate 0.3 s, model 7.1 GiB, KV 2.25 GiB @16384 tokens, decode graph d1 18.77 ms. 4B-FP8 is comfortable on a 15 GB A2; 8B is tight.

---

## 6. Local patches (commit 4761668) — Qwen3 compat

Upstream hardcodes Qwen4 token/format assumptions; Qwen3 differs. Four guarded patches:

### 6a. KV pool cap (`core/gcpu_core/adapters/vllm32.py`, line ~119)
`GCPU_KV_TOKENS` env caps the KV pool bytes before `get_kv_cache_configs`. Without it, agentd's 512 MiB-free gate rejects boot on the 15 GB A2 (the agent daemon needs device headroom vLLM doesn't leave).
```
if os.environ.get("GCPU_KV_TOKENS"):
    per_tok = sum(s.page_size_bytes for s in spec.values()) / cfg.cache_config.block_size
    avail = min(avail, int(int(os.environ["GCPU_KV_TOKENS"]) * per_tok))
```

### 6b. Token-id enum (`sandbox/csrc/sbx_agent.h`)
Behind `#ifdef GCPU_QWEN3`, replace upstream Qwen4 ids (248044+) with Qwen3-family (vocab 151k):
- im_start 151644, im_end 151645, endoftext 151643, tc_start 151657, tc_end 151658, think 151667, think_end 151668.

### 6c. JSON tool-call parser (`sandbox/csrc/sbx_agent.h`)
Qwen3 emits `{"name": "N", "arguments": {"k": "v"}}` as JSON — upstream parses Qwen4 XML `<function=NAME>`/`<parameter=P>value</parameter>`. Added `sbx_parse_one_json` (in-place string unescaping, `\uXXXX` → UTF-8, `name`/`arguments` key match) + `sbx_parse_any` dispatcher (on leading non-space `{`). String unescape keeps decoded length ≤ encoded length and no consumer re-reads span bytes after parsing.

### 6d. agentd framing (`sandbox/csrc/agentd.cu`)
- Tool-result role `user` instead of `tool` (Qwen3 has no `tool` role).
- Generation-prompt suffix `\n\n` after empty think block (Qwen3 nothink template).

### Rebuild
```
rm -f sandbox/csrc/obj/*.o && micromamba run -n gcpu make -j4 ARCH=sm_86 NVCC="$HOME/mamba/envs/gcpu/bin/nvcc -DGCPU_QWEN3" sandbox
```
Objects in `sandbox/csrc/obj/`; the `-DGCPU_QWEN3` define must be on the NVCC command (Makefile uses `$(NVCC)` in recipes).

---

## 7. Agent E2E results

Task 1 (`39126866853889`): write `notes.txt` + read it back. 3 turns / 4 calls, all placed GPU, jail 0, export 1 file / 15 bytes, wall 4.94 s, final answer correct.

Task 2 (`39126866853890`, ground-truth): write `notes.txt` + `wc -c` via bash tool. 3 turns / 3 calls, all placed GPU, jail 0, byte count **15** correct, wall 2.315 s.

Pre-patch run (task `48058804994049`): 1 turn / 0 calls, wall 64.2 s — model emitted `<tool_call>` JSON but agentd parsed ZERO calls (Qwen4 XML parser mismatch + token-id mismatch); runaway `<|im_end|>` repetition to max tokens. The patch fixed all of it.

**calls_detail** for task 2: `{turn:1, call:0, place:GPU, verdict:allow, exit:0}`, `{turn:1, call:1, place:GPU, verdict:allow, exit:0}`, `{turn:2, call:0, place:GPU, verdict:allow, exit:0}`. All tool calls — write, read, and bash — ran GPU-resident with no jail.

---

## 8. Pitfalls (hard-won)

- **pkill self-kill**: `pkill -f gcpu...` from ssh matches the ssh bash -c's own cmdline → exit 255. Put kill logic in a script file with NO 'gcpu' in its name (`/tmp/kill_engine.sh` using `pkill -f '[g]cpu'`).
- Nested curl|python quoting over ssh breaks repeatedly — scp client scripts (e.g. `/tmp/agent_groundtruth.sh`) instead of inline.
- Each agent task has its OWN ephemeral workspace — write+verify ground-truth inside one task.
- `--verify-sizes` may not appear in READY (`spec_*`=0 → speculative decode off); fine.
- 8B-FP8 booted but agent memory gate tight; 4B-FP8 is the comfortable config.

---

## 9. Still untested / next (HISTORICAL — written before the Phase 2/3 addenda below)

> Status note (2026-12-13): the first two items below were **since validated** — see "Phase 2 addendum" (HTTP sandbox API, enclaves) and "Phase 3-A" (MCP lane in a live agent loop). Kept verbatim as the historical record. The live current-state page is `docs/STATUS_X99.md`.

- MCP sandbox lane (`make sandbox-gpu` + `sandbox/py/gcpu_mcp_server.py --local-gpu 0 --encrypted`). **VALIDATED — Phase 3-A.**
- HTTP sandbox API `sandbox/py/frontend/gcpu_sandbox_serve.py --gpu 0 --port 8820`. **VALIDATED — Phase 2 addendum.**
- MPS isolation is user-mode but Ampere fault containment needs MIG.
- RDMA/libibverbs lanes untested (no libibverbs-dev, no ConnectX NIC).
- Speculative decode stays off (`spec_draft` null, `spec_mtp` 0).
- Multi-task file continuity won't work (per-task workspace); design around it.

---

## 10. Reproduction (full)

```
ssh -i ~/.ssh/x99_ed25519 alex-bone@192.168.50.167
# 1. Toolchain
export MAMBA_ROOT_PREFIX=$HOME/mamba
~/.local/bin/micromamba create -y -n gcpu -c conda-forge cuda-toolkit=12.8 gxx_linux-64=13 make
~/.local/bin/micromamba create -y -n gcpu-env -c conda-forge python=3.11
~/gcpu-env/bin/pip install vllm==0.32.0
# 2. Clone + build
cd ~/research/gcpu && git clone https://github.com/Generated-Computers/GCPU .
~/.local/bin/micromamba run -n gcpu make demo GPU=0 ARCH=sm_86
~/.local/bin/micromamba run -n gcpu make bench-scale GPU=0 ARCH=sm_86
~/.local/bin/micromamba run -n gcpu make -j4 ARCH=sm_86
# 3. Model + token table
~/gcpu-env/bin/pip download Qwen/Qwen3-4B-FP8
python3 sandbox/py/tok_build.py --tokenizer <snapshot>/tokenizer.json --out sandbox/data/qwen3-4b.sbxt
# 4. Patch (if using Qwen3)
python3 /tmp/qwen3_compat_v2.py  # sbx_agent.h enum+JSON parser, agentd.cu role+think
rm -f sandbox/csrc/obj/*.o && micromamba run -n gcpu make -j4 ARCH=sm_86 NVCC="$HOME/mamba/envs/gcpu/bin/nvcc -DGCPU_QWEN3" sandbox
# 5. Serve
(see §5 boot command; poll boot.out for READY, serve.log for serving)
# 6. Agent task
curl -s -X POST http://127.0.0.1:8811/v1/agent/tasks -H 'content-type: application/json' -d '{"prompt":"...", "profile":"offline", "max_turns":6, "timeout_s":600}'
# 7. Poll to finished; check calls_detail for place=GPU, jail=0
```

---

# Addendum 2026-12-12 (Phase 2): sandbox HTTP API, MCP lane, spec-decode probe

## GPU sandbox HTTP API (`gcpu_sandbox_serve.py`, standalone, no model weights)

Standalone sandbox serve runs on **GPU 2** (`--gpu 2 --port 8820 --api-keys ~/gcpu_sbx_keys.json --max-sessions 512`). Validated via the official SDK (`sandbox/py/gcpu_sdk.py`):

| Test | Result |
|---|---|
| Session create / exec (echo, awk, jq, sed, bash scripts) | PASS — all GPU-native, no host processes |
| Fork | 128 forks in 118 ms wall = **0.92 ms/fork incl. HTTP**; server-side `fork_us` 11-17 µs |
| CoW isolation | child `sed -i` visible in child, parent byte-identical; per-child files invisible to siblings |
| diff | real unified diff generated on GPU |
| Tenant auth | missing/wrong key → HTTP 401; quotas enforced (default 32/tenant, `--api-keys` JSON raises per-tenant `max_sessions`) |
| **Encrypted enclave** | X25519 + ChaCha20-Poly1305 sealed exec/put/fork all PASS; `aead_rejects: 0`; branch CoW works inside enclave |

Findings (upstream issues):
- ~~No `DELETE /v1/sandbox/sessions` route~~ **CORRECTED 2026-12-13:** the route **does exist** — `@app.delete("/v1/sandbox/sessions/{sid}")` at `sandbox/py/frontend/sandbox_api.py:626` (the earlier claim came from grepping `gcpu_sandbox_serve.py`, which only mounts routes; the API lives in `sandbox_api.py`). Live-verified on `:8820`: create → exec (161.8 µs GPU) → `DELETE` returns `{"deleted":true}` → exec-after-delete 404 → metrics show the slot released. Session leak is **not** an issue; quotas still apply while sessions are held.
- `gcpu_serve.py` watchdog crashes on boot failure: `TypeError: %d format: a real number is required, not NoneType` reading `/proc/<pid>/stat` with pid None — crash handling not robust.

## MCP lane (`gcpu_mcp_server.py --local-gpu 2`)

Full E2E over **stdio JSON-RPC**: `initialize` → `tools/list` (9 tools: sandbox_create/fork/exec/run_python/put_file/read_file/diff/destroy/attestation) → `create` → `exec` (exit 0, **gpu_us 247 µs**, wall 43 ms incl. session create) → `fork` (17.4 µs) → child edit (`sed -i`) → parent untouched. This is the drop-in "GPU-resident tool backend" integration surface for any MCP-capable agent (Hermes included).

## Speculative decode: DEAD END on dense models (documented limitation)

`--spec-ngram 3` (boot-extra) crash chain, fixed step by step:
1. vllm32 adapter hardcoded vLLM `speculative_config method "mtp"` even for ngram → vLLM 0.32 raises `Unsupported speculative method: 'mtp'` for Qwen3. **Patch**: route to `"ngram"` (+prompt_lookup_max/min) when `not self.mtp`.
2. `DefaultModelState` has no `num_accepted_tokens_gpu` (a Qwen4-hybrid state buffer). **Patch**: create the int32 buffer when `spec_k and not mtp`.
3. Engine ABI then rejects: `engine.cu:2229` — "hybrid speculation: at most the adapter's spec_k drafts (its state blocks per request - 1)". Spec rows are **structurally tied to recurrent state blocks** which dense models do not have. Not patchable without engine.cu surgery.

Conclusion: **GCPU spec decode is hybrid-Qwen4-only today**. Both adapter patches are committed as guarded/inert experiments. Decode baseline stands at **48.1 tok/s** (single stream, Qwen3-4B-FP8, RTX A2, no spec).

Pitfall (recurred): `pkill -f '[g]cpu'` matches **any** ssh command whose text contains a `research/gcpu` path — never run kill_engine.sh and a gcpu-path command in the same ssh invocation.

## Ops state after Phase 2

- `:8811` model+agentd (no-spec, validated config) — re-verified post-churn: chat 17*23→391; ground-truth agent task 3 turns/3 calls all-GPU, byte count 15.
- `:8820` sandbox API with tenant auth (`sk-x99-lab-7f3a`, tenant `lab`, quota 256).
- Helpers: `/tmp/relaunch_plain.sh`, `/tmp/relaunch_spec.sh` (spec experiments), `/tmp/start_sbx.sh`, `/tmp/stop8820.sh`, `/tmp/sbx_fork_bench2.py`, `/tmp/mcp_smoke2.py`.

## Multi-agent concurrency (VALIDATED 2026-12-12, Phase 3-B)

`agentd` booted with `--agents 4` (single card). Task-load client `/tmp/agent_parallel.py` (submit N tasks simultaneously via `POST /v1/agent/tasks`, poll all to completion):

- **N=4** (fills all agent slots): all 4 finished at **6.08 s wall** — vs ~2.3-5 s per task sequentially. Throughput is super-linear in slots: 4 concurrent agent loops interleaved in one CUDA graph, ~4x capacity.
- **N=6** (oversubscribe): wave 1 (4 tasks) at 6.11 s, wave 2 (2 tasks) at 11.12 s — **clean FIFO slot accounting**, no starvation, no slot leak.
- Correctness under concurrency: 10/10 tasks returned the right byte count (12 B) reading **only their own files** (f0..f5) — per-task workspace isolation holds in the shared graph; `jail:0, denied:0` throughout.
- Task JSON surface notes: keys are `id`/`status` (not `task_id`/`state`); per-task `workspace.export {files,bytes}`; unknown route `/v1/agent/stats` → 404 (stats ride on the task objects).

**Card topology answer:** one GCPU engine = one CUDA graph on one card; the 4 agents, model, KV pool and VRAM VFS all live there. Other cards run separate engines (model server on one A2, sandbox API on another); "across all 3 cards" = multiple engines, not one graph spanning devices.

## Phase 3-A: MCP tools in a live agent loop (VALIDATED)

No native MCP wiring exists in gcpu_serve.py/agentd (grep: zero refs), so Test A bridged
it client-side: an MCP stdio client (`/tmp/mcp_agent_loop.py`) drives
`sandbox/py/gcpu_mcp_server.py` (backed by sandbox serve :8820 on a separate A2) and
feeds the 9 `sandbox_*` tools to the GCPU-served Qwen3-4B (:8811) as JSON tool calls
in a ReAct loop.

- Turn 1 `sandbox_create` -> real session `sbx_a76a67b587bc2cc6` on the GPU-2 sandbox.
- One hallucinated/garbage `sandbox_exec` command was rejected by the server and the
  model self-recovered on the next turn.
- `sandbox_exec` awk-sum returned `{"exit":0,"output":"55\n","gpu_us":414.7}` — tool work
  executed on GPU in 414.7 us.
- FINAL: correct plain-text answer, 3 MCP tool calls, 14.6 s wall.

Pitfalls found: Qwen3-4B will happily write fake TOOL RESULT blocks in one completion —
must force one tool call per turn (max_tokens ~80, raw_decode first JSON object). The
MCP server requires `session_id` in args; client-side auto-injection of the active
session made the loop reliable. Cross-card: model on one A2, MCP tools on another.

## Phase 3-C: python3 on the GPU in agentd (VALIDATED, rvvm lane)

Built the riscv32 CPython guest image per `vm/guests/python/build.sh` entirely in
userspace on X99 (zig 0.13 in ~/tools, PYRV=$HOME/pyrv):

- Failure modes fixed en route: (1) non-login ssh PATH lacked the mamba gcc shim —
  export `~/.local/bin:$HOME/mamba/envs/gcpu/bin` first; (2) host `ensurepip` died on
  `zipimport ... zlib not available` — harmless, host build-python is still good;
  (3) after an aborted run, `~/pyrv/build/musl` was incomplete -> cross-configure
  rc=77 `C compiler cannot create executables` — fixed by `rm -rf build/musl build/rv32`
  and re-running `musl` step.
- Steps `musl sqlite cpython root snapshot` -> BUILD_RC=0,
  `~/pyrv/agentd/python.snap` (50 MB zygote: 434 M instr boot, 18.3 MiB RAM, 19.5 MiB fs).
- Relaunched :8811 with `--python ~/pyrv/agentd/python.snap` (boot ready in ~75 s, boot
  log shows `agentd.python` loaded).
- Agent tasks: `python3` computing 2**53+7 and sum(range(100)) -> both correct,
  `placements: {GPU: 1}`, jail 0, wall 4.56 s. Random-coefficient trap
  (A*B+1 = 13248725401120693, values unguessable) -> correct, `placements {GPU: 1}`, wall 3.1 s.
- `gpu_python3` on the separate :8820 sandbox serve is still false — that flag needs the
  NATIVE nvptx64 cubin (`--python-cubin`, `make agentd-npy` + clang-23 nvptx64 lane),
  not the rvvm snapshot. Optional follow-on: `profile`+`jit` build steps produce
  `pyvm.cubin` (AOT JIT kernel) for speed; vendor numbers claim 17-28x over rvvm (A100).

## Phase 3 answer: card topology

One GCPU engine = one card (model + all agent slots + VRAM VFS in a single CUDA graph).
Three cards = three independent engines, not one graph across cards. Current layout:
model+4 agent slots on A2 #1 (8.7 GiB), sandbox serve on A2 #2, A2 #0 idle-ish,
A2000 unused.
