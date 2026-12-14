# MiMo local harness design

## Scope

This component completes MiMo as an individual local development AI before any Lord role, Rule, Skill, or Work Graph integration. The production Gate and existing safety boundaries remain the owners of model admission and protected effects.

## Reused public implementation

- `mimoagent` `c3df8469f250b15e7906487a6d52be4c1827a509`: native MiMo-Code loop, MiMo tool catalogue, model-decided compaction, trajectory/state lifecycle.
- Its LocalEnvironment runs inside the dedicated harness container; no external agent or hosted model is used.

## AI Core-only additions

- Authenticated read-only `/v1/chat/completions/input_tokens` preflight, measured by the existing Gate lease and native llama.cpp tokenizer/template path.
- Harness rejects a request when the requested output budget does not fit; it does not silently shorten the task.
- Receipt persistence strips reasoning fields while retaining execution status, tool messages, token usage, and preflight evidence.
- The MiMo initial sampling profile is explicit (`temperature=1.0`, bounded `max_tokens`, non-streaming) and is recorded in each receipt so measured runs cannot be confused with the legacy greedy profile.
- The optional public `compact` tool is enabled. When native preflight rejects a normal turn for insufficient context, the adapter invokes the pinned agent's existing `_do_compact()` once and re-admits the compacted history; it does not add a second agent loop or silently reduce a normal task budget.
- Source materialization uses metadata-preserving copies so executable bits remain part of the candidate diff.
- The Harness image includes the Node.js runtime required by repository tests; Node remains container-only and is not installed on the host.

## Measured context decision

The MiMo GGUF declares a 262,144-token context length, while the prior backend was explicitly started at 8,192. With the complete public tool catalogue, the 8,192 backend admitted the first two turns but rejected the next turn after the tool definitions and history filled the window. Enabling the public compaction path alone was insufficient when the post-compaction system prompt and tool catalogue still exceeded that window.

A controlled 16,384-context candidate used the same GGUF, llama.cpp image, Gate, socket, 3 CPU limit, and 9 GiB memory limit. It loaded with `n_ctx_slot=16384`, peaked at approximately 6.9 GiB, and removed the preflight context failures for the practical coding task. It produced the requested two-file candidate; independent Node verification in a Docker component passed all three tests. The run reached the eight-step limit before the model returned normally, so this is a measured candidate improvement, not full MiMo qualification. Keep 16,384 as the current qualification candidate; do not claim the model's declared 262,144 as available runtime capacity without a separate resource and quality benchmark.

## Acceptance

A MiMo task is not qualified by a short chat or mock. Qualification requires a real dedicated Docker harness with only the target repository mounted at `/workspace`, tool use, an actual test, at least one continuation or compaction boundary, a saved receipt, and measured input/output/wall-time evidence. Lord integration is a later phase.

The next clean-source run kept the same 16K configuration and the bounded eight-step budget. It generated a two-file candidate but stopped at `LimitsExceeded`; independent execution exposed a path/export contract failure. The saved candidate was then supplied to the public MiMo loop for local repair only: the repair reached `Idle` in five steps, used 38,884 input and 668 output tokens, and changed only the two candidate files. A separate read-only Node 22 Docker test passed 3/3. This establishes the intended completion path as generate -> independent test -> bounded local repair -> independent retest; increasing the step cap or regenerating the whole candidate is not the acceptance mechanism.

The root-correct follow-up kept the same 16K backend and used a six-step bounded run. Generation reached `LimitsExceeded` after producing the correct repository paths; the independent test isolated one `.cjs` import defect. Reusing that candidate, the public loop reached `Idle` in five steps with 38,681 input and 304 output tokens, changed only the test import, and the independent Node 22 Docker test passed 3/3. The candidate is now a valid practical artifact under the real repository root; the model run is still not claimed as full large-task qualification.

## Practical multi-file qualification evidence

On 2026-12-14, the harness ran the protected real-debug corpus case `L3-01` (Tax pipeline) from a clean disposable repository whose visible fixture contained three source files, a README contract, and only the public reproduction test. The holdout checks and reference oracle were not mounted into the model workspace. The target execution image was the existing Node 24.20.0 Docker component.

The MiMo run used the same Q4_K_M model, 16,384-token backend, pinned `mimoagent` revision, temperature `0.6`, `max_tokens=768`, and a 12-step bound. It reached `Idle` in 9 steps and 9 model calls with no compaction, 75,017 input tokens, 1,320 output tokens, and 701.878 seconds wall time. The model identified the basis-point conversion defect across the multi-file repository and produced a one-line candidate change in `src/core.cjs`; the source fixture and tests were not modified.

Independent Node 24 execution of the saved candidate passed the existing public `npm test` and all withheld `L3-01` holdout checks. The change scope was exactly one source file. This is the first practical multi-file correction evidence for MiMo, not final individual qualification: broader corpus coverage, autonomous continuation/recovery, independent review, and Lord integration remain open.

The live MiMo container also had an image-default TCP healthcheck inconsistent with its UDS command. A targeted, idle-container-only Compose override changed only the healthcheck to the existing `/run/ai-core-backend/mimo9b.sock` endpoint; the 16K command, model image, weights, resource limits, shared volume, Gate, and other model containers were preserved. The resulting MiMo and single Gate healthchecks were healthy with no OOM. The source of the active 16K overlay still needs to be made the durable runtime authority before treating this correction as a production/runtime qualification.

The next distinct protected case, `L3-02` (Cache key scope), used the same fixed runtime and visible/public fixture boundary. MiMo reached `Idle` in 8 steps and 8 calls with no compaction, 64,400 input tokens, 756 output tokens, and 205.818 seconds wall time. It identified the tenant omission in the cache key and produced a one-line `src/core.cjs` candidate. Independent Node 24 execution passed the public `npm test` and all withheld `L3-02` checks, with exactly one changed source file. These two cases are practical evidence, not final individual qualification; recovery, broader corpus coverage, independent review, and Lord integration remain open.

The higher-complexity protected case, `L4-03` (Graph traversal), used the same fixed runtime and public fixture boundary. MiMo reached `Idle` in 8 steps and 8 calls with no compaction, 68,580 input tokens, 1,675 output tokens, and 464.072 seconds wall time. It found the duplicate-enqueue defect in breadth-first traversal and produced a one-file `src/core.cjs` candidate using a visited set. Independent Node 24 execution passed the public `npm test` and all withheld `L4-03` checks. This confirms multi-file reasoning beyond the L3 cases, while autonomous recovery, independent reviewer judgment, and Lord integration remain open.

## Capability profile and context alignment (2026-12-14)

The MiMo harness now treats the public development capability path as an explicit measured configuration rather than an implicit prompt convention. The pinned `mimoagent` tool catalogue and its native `compact` tool remain the only agent/tool owner; the existing model-decided compaction and trajectory lifecycle are reused. The harness receipt records the exact public tool names, compaction window/buffer/threshold, native token preflight, pinned asset revision, container workspace, and the fact that Node execution is container-only. No Lord Role, Skill, Work Graph, or second orchestrator is added to AI Core.

The harness `MIMO_CONTEXT_WINDOW` setting defaults to the current 16,384-token qualification candidate and is exposed by the optional Compose component. The public agent's compaction context, buffer, and threshold are derived from that value instead of retaining the previous 8,192-token internal ceiling. Before every model call, the existing authenticated native token preflight must report the same context size; a stale 8K Gate or mismatched overlay fails closed as `MIMO_CONTEXT_WINDOW_MISMATCH` before inference. The requested output budget is still never silently reduced.

This is an additive AI Core measurement/configuration correction, not a production model or Lord integration claim. It is implemented in `runtime/mimo_harness.py`, `compose.mimo-harness.yml`, and `tests/test_mimo_harness.py`. Docker verification passed the focused MiMo suite (9/9), the existing Gate suite (107/107), `docker compose config`, and `git diff --check`. The measured improvement expected from this change is removal of the artificial 8K compaction ceiling when the admitted Gate is 16K; model quality, latency, memory pressure, and runtime deployment remain UNKNOWN until a fixed-source real run is performed under a matching 16K Gate. Rollback is limited to reverting these three source changes; no live container or existing Run was changed.

## Failure-driven local correction evidence (2026-12-14)

The first bounded percentage smoke task was executed against the fixed 16K candidate with the public `mimoagent` loop, temperature `0.6`, `max_tokens=768`, and an eight-step bound. It ended as `LimitsExceeded` after 8 calls, with 63,678 input tokens, 673 output tokens, no compaction, and 187.061 seconds wall time. Every native preflight reported the configured 16,384-token context. Its one-file candidate changed the ratio conversion from `Math.round(value * 100) / 10` to `/ 100`; an independent Docker Node test therefore failed both the public assertion (`0.42` instead of `42`) and the holdout (`0.01` instead of `1`). Receipt SHA-256 is `567294ba5ea222d3bdfd0e70fff474cb1e62f8024026d15d2a733b3f44ccff4c`; the failed candidate patch SHA-256 is `cb701c0b95edd1995ca0477b5d1a5f683269efa26f1c3cde1d11535e244823c8`.

The failed candidate was preserved at source revision `a76ba479c52ef38772af249051a0d0d557408495` and supplied to a second bounded MiMo correction run together with the independent failure observations. The loop again ended at its six-step bound (`LimitsExceeded`, 46,982 input tokens, 726 output tokens, no compaction, 176.002 seconds wall time), so it is not claimed to have self-terminated successfully. It nevertheless produced the smallest local correction: `/ 100` became no denominator, with no project regeneration or unrelated file change. The repair receipt SHA-256 is `e00a58f66df0df233494422f7b0aac5a4320169c6e1417caa77c7b7f7aa3b2b3`; the repair patch SHA-256 is `733283fa803925ea3b1054d5319fada16c0cdfab592868115be1628b4320aa31`.

The repair candidate was independently executed inside the existing MiMo Harness Docker component using its container-only Node runtime. The public test passed (1/1) and independent holdout checks passed (`percentage(0.005) == 1`, `percentage(0.42) == 42`). This validates the failure-evidence -> local correction -> independent retest path without regenerating the successful parts. It is correction-path evidence only: the smoke case is not a P1 practical qualification, because both model runs hit their bounded step limits and the run did not yet demonstrate autonomous continuation, broader repository work, capability retrieval, or independent review.

The next P1 work therefore targets real capability use rather than another percentage smoke repeat: expose the existing approved development knowledge/skill and repository-analysis capabilities through the pinned MiMo harness, retain the native tool/compaction/receipt ownership, and measure actual use on a fresh multi-file debugging case with quality and wall-time evidence. Lord role/Skill/Work Graph integration remains P5/P6 ownership.
