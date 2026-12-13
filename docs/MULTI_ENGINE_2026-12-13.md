# Multi-engine / multi-GPU study on X99 — 2026-12-13

Question: once GCPU serves well on one card, should we (a) shard one model across
the three cards, (b) run swarms, or (c) give every card its own engine instance?
We tested (c) live on the X99 (A2000 12G + 2x A2 16G + a third slot that boots
GPU2 as sandbox-only). All numbers below are from real runs on this host, not modeled.

## What works today

**Two full model engines coexist on one host.** We launched a second full
Qwen3-4B-FP8 engine (`sandbox/py/frontend/gcpu_serve.py`, same flags as `:8811`)
on the A2000 while `:8820` (rvvm sandbox engine) stayed up:

- boot: `load_s: 23.4, capture_s: 82.4`, `gpu_mem_gib: 7.1`, KV 2.25 GiB / 256 blocks
- `/health` -> `{"ok":true}`, chat completions -> correct ("211")
- **4 concurrent agent tasks posted at once**: all finished in **9.0 s wall total**
  (2 turns / 1 tool call each), answers bit-exact (`94931877133`, `125250`, `143`,
  `9007199254740991`), every tool call `placements: {"GPU":1}`.

That is the swarm answer at small scale: one engine, `--agents 4`, four agents
multiplexed through the same CUDA graphs. Marginal cost of the 2nd–4th agent is
near zero; they share prefill/decode batching rather than re-loading the model.

## The A2 blocker (reproducible, 2/2 attempts)

We tried a third engine on an idle A2 (16G) two ways:

1. `--gpu 1` (relies on `gcpu_serve` re-exporting `CUDA_VISIBLE_DEVICES` for the boot child — it does; verified in `/proc/<pid>/environ`)
2. `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 --gpu 0` (make the A2 CUDA dev 0 so the boot sees it "first", exactly like the working A2000 configs)

Both reached a *healthy-looking* READY:

```
load_s: 23.4, capture_s: 82.4, instantiate_s: 0.2, gpu_mem_gib: 7.1,
agentd: {"shm": "gcpu_fe_XXXX-agentd", "agents": 4, "lane": 0}
```

weights on the A2 (8.7 GiB resident), decode buckets captured, shm segments
created, `/health` answering. But the **engine lane never pumps a single
request**: chat completions hang past 60 s forever, agent tasks sit at
`turns=0`, `time_to_first_turn_s=null`. The task's `engine_request_id` decodes
to `(lane<<32)|seq` and the request simply never gets picked up. The engine
spins the GPU at 100% util doing nothing.

Note the warmup warning `CUDA Graph is empty ... captured on wrong device or
stream` appears on **every** boot including healthy A2000 ones — it is
cosmetic, do not chase it. The A2 failure is device-side but *after* capture.

**Hypothesis for upstream:** the native lane pump / primary-context attach in
`gcpu_core` assumes properties of the CUDA device enumeration that hold on the
A2000 but not on the A2 (both are Ampere `sm_86`, same driver; A2 is the PCI-first
device on this host). Both orderings fail identically, so it is not the ordering
we expose — something in the engine binds to a concrete device handle. Worth an
upstream issue with this repro.

## Operator gotchas found this pass

- `gcpu_serve.py --gpu N` sets `CUDA_VISIBLE_DEVICES=N` **in the boot child env**
  — an outer `CUDA_VISIBLE_DEVICES` export is overridden. To steer the engine,
  use `--gpu N` (with `CUDA_DEVICE_ORDER` set in the parent, which *is* inherited).
- The FE watchdog crashes with `TypeError: %d format: a real number is required,
  not NoneType` when boot fails — a known bug (see STATUS) — and meanwhile the
  dead FE still holds the port, so a fast relaunch on the same port dies on
  "address in use" with that same confusing traceback.
- `pgrep -f "gcpu.*8831"` over ssh matches the ssh command itself; use the
  `[g]cpu` bracket trick or explicit PIDs when killing an engine.

## Sizing answer: replicate, don't shard

Qwen3-4B-FP8 weights + graphs = **7.1 GiB**. Every one of this host's cards
(12G, 16G, 16G) holds a full engine with KV headroom. Tensor-parallel across
cards would only make sense for a model that doesn't fit one card (e.g. a 30B+
FP8 on three 16G cards); for this model class, cross-card TP adds a sync hop
per token and buys nothing.

Recommended shape for X99 once the A2 lane bug is fixed:

- **one engine instance per populated card** (`:8811`-style), each with
  `--agents 4..8` — that is 3 independent agent pools, zero shared state,
  trivial blast radius (kill one engine, the others keep serving).
- **swarm = many agents per engine**, which we measured: 4 agents, 9 s total
  wall, GPU placement kept in-graph.
- The idle A2s are worth ~8.7 GiB resident each doing real agent work — but
  **today only the A2000-class lane path works**, so on this host the honest
  configuration is 1 model engine (A2000) + 1 sandbox engine (GPU2) + A2 idle,
  until upstream fixes the non-first-device lane pump.

Repro artifacts: `:8841` relaunch script `/tmp/relaunch_py4.sh` (A2000, healthy),
`/tmp/relaunch_py2.sh` (A2 PCI-order, boots but lane-dead), agent test client
`/tmp/swarm4.py` (4-poster, verifies the four answers above).
