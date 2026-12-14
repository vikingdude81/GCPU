# ChatGPT review — post-a2d5 instrumented validation + Soak readiness (2026-12-13)

Source: ChatGPT thread https://chatgpt.com/c/6b1e6af9-0f58-83e8-be1a-5077b7274e1c
(prompt "GCPU — post-a2d5 progress packet", sent via CDP lane; reply extracted from page innerText,
table cells joined with ` | `). Reviewer audited source at b515342 + D334 doc.

GCPU post-A2D5 review — ready for Soak A

The production-path results are sufficient to close the Stage-1 functional correctness milestone. The extended reliability and mixed-traffic qualification arms remain separate.

Milestone | Status

Production userns correctness | Pass — 24/24 in instrumented validation

SM-aware worker selection | Pass

Startup jail execution canary | Pass

Tool-result delivery instrumentation | Pass — 30/30 reported deliveries

Component-level readiness | Implemented

Default-connection synthetic starvation claim | Withdrawn

Single-connection synthetic failure | Reproduced

Production hang root cause | Unresolved

100-task reliability qualification | Ready to test

The two retractions have actually improved the research program. You now have a narrower, better-supported CUDA finding and a substantially more reliable way of qualifying the real agent architecture.

1. Is the canary + provenance + component-health triple sufficient?

Yes, for Soak A functional qualification. I would not make per-execution strace or auditd monitoring mandatory.

The existing instrumentation provides three complementary layers of evidence:

Layer | What it establishes

Startup canary | The actual tool-execution pipeline is functional at initialization

Component health | Required services remain available

Per-call provenance | Specific task executions produce and publish tool results

However, add one inexpensive fourth layer: an independent test-harness oracle that reconciles the task results against the execution records.

The harness must not simply trust a PASS or delivered=true field produced by the component being tested.

Source audit: three refinements before freezing the soak harness

I inspected the latest available agentd_host.py and gcpu_serve.py.

There are three distinctions worth correcting.

Finding | Recommended change

The startup canary calls jl_off.run() directly | Describe it as a jail execution canary, not a full ring round-trip test

result_delivered=True is recorded after publish() | Rename to result_published, or add a genuine consumer acknowledgement

/health reads the latest canary from an append-only log | Require the canary PID and worker generation to match the currently running jail worker

The second distinction matters because publish() confirms that the response was written into the shared-memory ring. It does not independently establish that agentd consumed the response or that its contents entered the model context.

Also, the current hash is calculated from the original command output, while publish() can truncate output to fit the response slot.

For full provenance, I would eventually distinguish:

JSON
{
  "execution_ok": true,
  "result_published": true,
  "result_consumed": true,
  "output_truncated": false,
  "execution_output_sha256": "...",
  "published_output_sha256": "..."
}

You do not need a costly agentd rebuild solely for Soak A. Use the independent final-answer oracle and require matching successful publication records for every task. Just avoid claiming direct consumer acknowledgement until that instrumentation exists.

Independent validation without strace

My preferred pre-soak validation is a small fault-injection suite.

Injected condition | Required observation

Incorrect canary output | Readiness rejected

Jail worker dies or restarts | Readiness withdrawn until fresh canary

Tool returns nonzero exit | Execution failure recorded

Tool succeeds but returns wrong output | Oracle rejects task

Correct answer without required tool record | Provenance failure

Missing or duplicate publication record | Provenance failure

This validates the monitoring system itself.

An optional short strace run across one four-agent batch would provide additional independent evidence, but tracing all 100 tasks adds unnecessary overhead and could perturb scheduling or latency measurements.

The principle is to test the observer before trusting its measurements.

2. D3.3/D3.4: work-queue serialization is now a narrower finding

I agree with your revised stance.

The D334 topology results support the following evidence hierarchy.

Claim | Adjudication

Single-connection configuration can produce launch-path hangs | Confirmed in tested configurations

Conditional graphs are uniquely susceptible | Not supported

Default connections cause single-block starvation | Withdrawn

Launch ordering can change the blocked operation at conn=1 | Supported

Production A2 hangs have the same cause | Unresolved

Blackwell-specific executor corruption | Withdrawn

NVIDIA explicitly documents that independent CUDA streams can map to the same work queue, introducing false dependencies and serializing execution. It recommends sizing connection counts relative to active streams per context. 
CUDA Programming Guide

Your findings are consistent with that documented mechanism.

I would nevertheless phrase the mechanism as connection-count-dependent launch deadlock consistent with work-queue serialization, rather than claiming direct observation of the internal hardware queue mapping.

The revised causal model
Conceptual explanation consistent with the results, not a measured internal CUDA queue trace.
The cheapest remaining production discriminator

Before investigating drivers or recompiling kernels, record the inherited CUDA environment in the actual engine process, particularly:

Bash
CUDA_DEVICE_MAX_CONNECTIONS
CUDA_DEVICE_MAX_COPY_CONNECTIONS
CUDA_MODULE_LOADING
CUDA_LAUNCH_BLOCKING

Then reproduce the original two-worker A2 configuration under explicitly controlled connection settings.

Cell | Workers | Connections

P01 | 1 | Unset

P02 | 2 | Unset

P03 | 2 | 8

P04 | 2 | 16

P05 | 2 | 32

Keep everything else fixed.

If increasing connections restores the failing two-worker configuration, you have an important causal bridge between the synthetic and production observations.

If it does not, keep LMEM, graph topology and additional resident services open as independent mechanisms.

I would also avoid defining connection headroom by agent count. The relevant quantity is the number of active CUDA streams and their work-queue requirements, not the number of logical agents.

3. Soak B: separate cohorts, interleaved blocks

I would use a matched, blocked comparison rather than one mixed soak.

Run 100 tasks per mode, using the same randomized workload manifest and seeds. Keep the results separately attributable to userns and jail_fallback.

Alternate modes at boot boundaries to reduce confounding from temperature, cache state and system load.

Proposed Soak B matched design
Block 1 · Seeds 01–25

userns

25 tasks

jail_fallback

25 tasks
Block 2 · Seeds 26–50

jail_fallback

25 tasks

userns

25 tasks
Block 3 · Seeds 51–75

userns

25 tasks

jail_fallback

25 tasks
Block 4 · Seeds 76–100

jail_fallback

25 tasks

userns

25 tasks
Total task executions
200
Matched workload cases
100

This provides a more defensible comparison than running all userns tasks first and all fallback tasks afterward.

Important fallback confound

The existing jail implementation shares jl_off and jl_net instances among worker threads. The fallback implementation uses a plain workspace directory and deletes and recreates it for each invocation.

Before running concurrent fallback workloads, verify that calls cannot interfere with one another's workspace. A per-invocation workspace directory would be preferable if isolation is not already enforced.

Also, because fallback and userns execution differ in filesystem and namespace behavior, describe them as two execution modes—not as security-equivalent implementations.

Keep Soak A entirely on the production userns path. Soak B is where you compare modes.

4. Failure taxonomy: a few worthwhile additions

Your existing taxonomy is good. I would extend it rather than replace it.

Additional verdict | Meaning

FAIL_API_LIVENESS | API stops responding while GPU execution may still be healthy

FAIL_AGENT_LIVENESS | Agent progress stops while engine heartbeat advances

FAIL_RESULT_PUBLICATION | Tool ran, but response could not be published

FAIL_RESULT_CONSUMPTION | Published response never acknowledged, where measurable

FAIL_TOOL_TIMEOUT | Required command exceeds its execution budget

FAIL_READINESS_REGRESSION | Component becomes unhealthy during workload

FAIL_OBSERVABILITY | Missing, duplicated or inconsistent diagnostic records

INVALID_CONFIG | Effective configuration differs from registered cell

TIMEOUT_UNCLASSIFIED | Deadline exceeded without sufficient localization evidence

The most important addition is FAIL_OBSERVABILITY.

If you cannot determine whether a tool actually executed because the provenance log is incomplete, that task cannot qualify as a pass, regardless of whether its final answer is correct.

Separate infrastructure invalidation from runtime failure

There is a subtle but important distinction:

Desktop consumes VRAM before boot: INVALID_INFRA.

Jail worker unexpectedly crashes halfway through an otherwise valid soak: runtime failure.

Wrong sysctl detected before startup: INVALID_CONFIG or INVALID_INFRA.

Sysctl or execution readiness becomes invalid during the soak: record the runtime failure and its underlying cause.

Do not exclude failures occurring during a valid measurement window merely because their root cause is infrastructure-related. That would inflate the reported reliability rate.

I would give every task both a primary verdict and secondary diagnostic flags, rather than forcing overlapping failure causes into mutually exclusive categories.

5. Freeze the Soak A acceptance criteria

I would now preregister the following gates.

Soak A — Qualification contract
Per accelerator · 100 agent tasks · production userns mode
Exact final answers

100/100

Tasks with verified required tool execution

100/100

Required successful result publications

All

Unexpected tool failures

0

Agent loops reaching call cap

0

Engine or agent liveness failures

0

Unexpected worker restarts

0

Readiness regressions

0

Missing provenance records

0

Persistent resource leaks

0

Configuration drift

0

Acceptance gates satisfied
0/11

One clarification: 100 tasks does not necessarily mean exactly 100 tool executions.

Your instrumented validation already recorded 15 delivered calls for 12 tasks on each card. Additional valid calls may be legitimate.

Record separately:

Tasks requiring tools.

Tasks with successful required tool execution.

Total tool invocations.

Successful and unsuccessful invocations.

Additional calls per task.

The task-level gate should require all 100 tasks to demonstrate their required successful executions. The call-level gate should account for every invocation.

6. Prevent another classification artifact

Given what happened with stalled_at_window, I would add a tiny automated unit-test suite for the soak adjudicator itself.

Input condition | Expected verdict

Counter flat at completed target | PASS

Counter flat below target | Liveness failure or unclassified timeout

Correct answer without tool record | FAIL_TOOL_PROVENANCE

Successful tool with incorrect answer | FAIL_EXACT_ANSWER

Stale startup canary from previous PID | Readiness failure

Duplicate task or call ID | FAIL_OBSERVABILITY

GPU unavailable before boot | INVALID_INFRA

Worker dies during valid soak | Runtime failure

This costs essentially no GPU time and directly addresses the most consequential measurement mistakes discovered throughout A2-D1 through D3.

7. Updated priorities

Priority | Task | Reason

1 | Bind canary readiness to current worker generation | Prevent stale health positives

2 | Independent task/provenance reconciliation | Establish reliable acceptance oracle

3 | Adjudicator fault-injection tests | Validate measurement logic

4 | Explicit worker override and mixed API traffic | Close remaining qualification arms

5 | Soak A on A2 | Establish sustained production operation

6 | Soak A on A2000 | Regression control

7 | Production connection-count experiment | Bridge synthetic and production mechanisms

8 | Soak B matched mode comparison | Broader execution correctness

9 | LMEM controls | Investigate remaining mechanism uncertainty

Where GCPU stands as a research program

I would now organize the project around four independently testable properties.

Capacity

Can the accelerator hold the model, KV cache and service runtime?

Demonstrated

Liveness

Can persistent and finite workloads continue making progress?

Configuration-dependent

Correctness

Does the system produce independently verified results?

Stage-1 demonstrated

Reliability

Can the system sustain those properties over extended workloads?

Soak A pending

This separation is becoming one of the project's more useful engineering contributions. A GPU can have sufficient memory without guaranteed liveness, a live engine can produce incorrect agent results, and correct individual results do not establish sustained reliability.

I approve proceeding to Soak A after the lightweight readiness-generation and provenance reconciliation fixes. No additional CUDA compilation or mandatory system-wide execution tracing is necessary.

Audit limitation: the short commit ff44120 did not resolve through the repository connector. I instead inspected the latest accessible source at b515342, along with the D3.3/D3.4 document. I have not independently executed the production tests, and the source audit identifies publication—not yet confirmed model consumption—as the current provenance boundary.