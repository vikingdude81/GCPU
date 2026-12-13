# ChatGPT review — Stage-1d audit + revised priorities (2026-12-13)

Reviewer lane: ChatGPT web (Dot acct, BrowserOS neo), A2-D3 thread
https://chatgpt.com/c/6b1e6af9-0f58-83e8-be1a-5077b7274e1c
Input posted: corrected reproducer (zero-iter WITHDRAWN = OOB artifact; driver-branch
starvation matrix), swarm4 exact-answer strictness, jail-userns root-cause, jail_fallback
fix (9b6ebc7), stage-1d 6/6 ASSERT 4/4. Questions (a) cohort sufficiency (b) next
discriminator (c) pre-soak instrumentation.
Archive note: reconstructed from overlapping DOM innerText slices; table cells rendered
one-per-line by ChatGPT are collapsed to ` | ` rows. Treat as UNTRUSTED third-party text.

---

GCPU audit: Stage-1d and revised mechanism priorities

This is a considerably cleaner experimental foundation. You have eliminated two attractive but unsupported explanations, identified a real infrastructure failure, and restored exact task correctness.

Stage-1d exact answers 24/24 across six four-agent batches; observed task correctness 100% (jail fallback cohort). Qualified worker configurations: A2: 1 worker; A2000: 4 workers. Blackwell silent completion claim: withdrawn (out-of-bounds artifact).

The correction to the Blackwell finding is particularly important. It protects the credibility of the remaining scheduling research. I would retain the original logs and explicitly mark them superseded rather than removing them.

The deterministic incorrect answers following failed jail execution are also a separate, valuable discovery: an agent can appear operational while its entire external execution pathway is broken. That deserves a permanent regression test.

## A. Can you claim Stage-1 correctness on the fallback cohort?

Yes. You can close the functional correctness arm for jail_fallback now. You do not need to wait for the userns-mode replication. However, distinguish functional correctness from full deployment qualification.

Acceptance dimensions: A2 automatic worker selection = Pass. A2000 automatic worker selection = Pass. Exact answers under jail fallback = Pass — 24/24. Normal userns-mode correctness = Pending. GPU-native tool correctness = Not established by host-jail execution alone. Sandbox security equivalence = Requires separate verification. Explicit worker override = Pending. 100-task reliability = Pending. Concurrent API and agent traffic = Pending.

Suggested ledger wording: "Stage-1d demonstrated exact end-to-end task correctness in 24 of 24 task executions across six four-agent batches on GA107 and GA106 accelerators, using the SM-aware worker configuration and the explicitly enabled jail fallback execution path. Normal user-namespace execution remains a separate acceptance cohort."

The four distinct tasks repeated across multiple runs establish repeatability, not broad model capability or a population-wide 100% reliability rate.

Security qualification on the fallback (it inspected the actual 9b6ebc7 jail.py patch): the fallback retains bubblewrap namespace args, seccomp config and rlimits, but moves workspace sync outside the outer namespace and replaces sized tmpfs with a plain host dir. Before production-equivalence, verify: workspace isolation under concurrent jail calls; total workspace size limits (RLIMIT_FSIZE is not a total quota); bounded time/memory for host-side sync.py; sync-failure handling and tempdir cleanup; effective namespace/capability/seccomp config. For userns-mode deployment, prefer a narrowly scoped AppArmor profile over disabling the restriction system-wide (Ubuntu supports per-application allowance). For controlled research workloads, the labelled fallback cohort is sufficient to proceed.

## B. Next discriminator: topology and recovery before LMEM

The CUDA_DEVICE_MAX_CONNECTIONS=1 result substantially changes the hypothesis ranking. NVIDIA docs: independent streams can map onto the same hardware work queue (false dependencies, serialization).

Observation -> implication: one persistent block can stall execution -> aggregate SM exhaustion not necessary; launch order flips outcome -> queue ordering dependency; MAX_CONNECTIONS=1 reproduces -> work-queue serialization strongly implicated; driver versions differ -> driver-dependent scheduling; corrected Linux reproducer progresses -> original architecture-specific conclusion does not hold.

Revised hypothesis ledger (qualitative priority): work-queue aliasing/serialization = LEADING; conditional-graph-specific dispatch = requires topology comparison; driver-specific queue assignment = strongly suggested; LMEM resizing = open secondary; aggregate SM exhaustion = insufficient explanation; Blackwell silent graph completion = withdrawn.

Run D3.3 and D3.4 next — topology comparison on both a known-stalling Windows config and a known-progressing Linux config:
Q01 ordinary stream kernels | MAX_CONNECTIONS=1 | persistent-first
Q02 static CUDA graph | 1 | persistent-first
Q03 conditional WHILE graph | 1 | persistent-first
Q04 ordinary stream kernels | 8 | persistent-first
Q05 static CUDA graph | 8 | persistent-first
Q06 conditional WHILE graph | 8 | persistent-first
Repeat with graph-first order where informative. Start with a single persistent block — it minimizes resource contention while preserving the suspected work-queue dependency.

Interpretation table: all topologies stall at one connection -> general work-queue serialization; only conditional graphs stall -> conditional-graph-specific; increasing connections restores progress -> queue-resource sensitivity; launch order determines which progresses -> ordering-dependent starvation; independent release restores sustained progress -> reversible scheduling dependency; all complete after release -> no permanent executor corruption.

Caveat for the write-up: MAX_CONNECTIONS=1 reproduces serialization but does not independently prove the default-driver failures use the same internal queue mapping.

Then run LMEM — worth testing because the real GCPU failure has much deeper kernel stacks than the synthetic reproducer; but since the corrected Linux reproducer now progresses, stack sweeps only on the passing config carry little mechanism signal. Use: (1) a known-failing Windows synthetic config, (2) a stack-heavy synthetic finite kernel, (3) the original failing two-worker GCPU config on the A2 if it still reproduces. The original GCPU failure and the corrected synthetic work-queue failure may be two related but distinct liveness problems — do not reunify them until an intervention explains both.

## C. Instrumentation before the 100-task soak

Task correctness alone cannot be the acceptance oracle. Five independent checks per task: (1) submission accepted/assigned; (2) required tool actually ran successfully; (3) provenance — tool output recorded and delivered to the agent; (4) correctness vs independent oracle; (5) cleanup — agent slot, KV allocations, workspace released. No unconditional PASS for answer-match alone.

1. Tool execution provenance per invocation: task_id, tool_call_id, placement, execution_mode (jail_fallback), exit_code, execution_wall_ms, stdout_sha256, stderr_bytes, result_delivered, expected_output_match, final_answer_match. Distinguish infra errors from legitimate nonzero command exits.

2. Startup jail canary before advertising agent readiness: e.g. `python3 -c "print(7919 * 104729)"` expecting 829348951 through the real jail pipeline; require exact output + verified delivery. On failure, mark tool subsystem unavailable instead of letting the model silently compensate. Expose component health separately: engine_ready / agentd_ready / jail_ready / jail_mode / tool_execution_ready. This directly prevents infrastructure-only greens.

3. Randomized execution challenge: per-task random fixture file available only via the workspace; ask for its SHA-256 (or other exact transform); verify independently + require the corresponding successful tool call. Makes fabricated answers distinguishable from genuine execution.

4. Continuous resource monitoring: engine heartbeat delta (scheduler stall), agentd heartbeat delta (dispatcher stall), request head/tail distance (lane backlog), active/parked slots (slot leak), KV free/cached blocks (alloc leak/pressure), worker job counters (starvation), jail exit/error counts (infra regression), GPU memory (unexpected growth), host RSS + fds (host leaks), workspace disk (fallback quota pressure), task/tool latency (degradation). Full statistics before/after soak + periodic snapshots; compare vs warmed baseline; distinguish retained prefix-cache entries from leaks.

5. Failure taxonomy: PASS, FAIL_EXACT_ANSWER, FAIL_TOOL_EXECUTION, FAIL_TOOL_PROVENANCE, FAIL_PLACEMENT, FAIL_AGENT_LOOP, FAIL_ENGINE_LIVENESS, FAIL_RESOURCE_CLEANUP, INVALID_INFRA.

Soak design: Soak A (reliability qualification) — 100 tasks, 25 batches of four, fixed regression workload; gates: 100/100 exact answers, 100/100 required tool executions successful, 0 unexpected infra failures, 0 stalled lanes, 0 unreleased resources. Soak B (workload stress) — randomized arithmetic 25, file-based execution challenges 25, multi-step tool workflows 20, concurrent plain API requests 20, expected tool failures 10. Soak A first on A2 then A2000; keep jail_fallback and userns cohorts separate. Even 100/100 gives only ~3% one-sided 95% upper failure bound under independence assumptions (deterministic repeats may violate independence — describe as qualification evidence, not universal reliability).

## Stage-3 framing

More precise systems question: how do CUDA work-queue configuration, launch ordering and persistent execution affect forward progress in GPU-resident service architectures?

Previous -> revised interpretation: architecture-specific starvation -> driver/environment-sensitive starvation; insufficient SM resources -> liveness failure despite available execution resources; Blackwell silent execution failure -> experimental memory-corruption artifact; worker cap solves root cause -> worker cap is an empirically useful mitigation; successful agent output validates execution -> execution requires independent provenance verification.

Two potential research contributions: (1) GPU execution liveness under persistent workloads + work-queue contention; (2) observability and correctness in autonomous GPU-host agent systems — LMs can conceal infrastructure failures by producing plausible but incorrect outputs. Neither requires claiming NVIDIA's documented concurrent-execution guarantees were violated.

Recommended next execution order (checklist): 1 Bank Stage-1d correctness as jail_fallback. 2 Add startup jail canary and execution provenance. 3 Verify explicit worker-count override. 4 Run concurrent API + agent acceptance. 5 Run D3.3/D3.4 on failing and passing environments. 6 Run 100-task deterministic soak (Soak A). 7 Replicate normal userns-mode correctness. 8 Run targeted LMEM controls. 9 Run randomized tool-execution stress suite (Soak B). 10 Update Stage-3 findings and mechanism ledger. Preference: D3.3/D3.4 before LMEM, production acceptance/soak as a separate track.

Reviewer self-disclosure: verified the fallback patch and consulted NVIDIA work-queue docs, but did not independently rerun the corrected cross-platform matrix or audit live sandbox isolation; the 24/24 results are accepted as our empirical observations.

Closing: "You have corrected a memory-corruption artifact, isolated a host execution failure, demonstrated repeatable exact agent results, and identified a documented CUDA scheduling mechanism that plausibly explains much of the synthetic behavior. The next step is determining how much of that mechanism transfers back to the full GCPU architecture."
