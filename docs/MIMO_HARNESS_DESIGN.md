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

## On-demand capability retrieval and real use evidence (2026-12-14)

The harness now exposes a bounded, on-demand capability catalogue that reuses the fixed MiMoCode implementation revision `044040f973cdcfbc0dc56ca89e68e1930e305ddc`. The catalogue supports exact/alias/token-relevant search and bounded loading from the workspace; it does not preload full skill text into every prompt. The built-in development guidance covers repository debugging, root-cause analysis, test/verification, and context recovery. Workspace-local `.mimocode/skills`, `.agents/skills`, and `skills` material are discoverable without adding a second loop or state store.

The native MiMo tool registry now contains `skill_search` and `skill_load` alongside the pinned agent tools and native `compact`. The receipt records the capability revision, selection rule, on-demand load mode, and available capability names. Docker registry verification confirmed both tools were registered and that a root-cause query selected and loaded the bounded `root-cause-analysis` capability. The implementation is in `runtime/mimo_capabilities.py` and the existing `runtime/mimo_harness.py` registration path; Lord role/Skill/Work Graph integration remains a later phase.

For real-use evidence, a clean fixture at source revision `297779a713ec527a04ba9d7a482f36032ee8795b` contained a multi-file tenant cache with a visible same-tenant test and a withheld cross-tenant isolation check. The task explicitly required `skill_search` for root-cause debugging, `skill_load`, source-only correction, and the repository test. MiMo used the fixed Q4_K_M model, 16,384-token backend, pinned `mimoagent`, temperature `0.6`, `max_tokens=768`, and a 12-step bound. The run reached `Idle` in 10 calls with no compaction, 81,585 input tokens, 773 output tokens, and 606.371 seconds wall time. The receipt SHA-256 is `ee1533365e5b3fcc0e5d16e9777f9d7edac4bed5bf081bc6119a8fa21ad29755`.

The receipt shows the model searched for and loaded `root-cause-analysis` before inspecting the repository. It identified the tenant omission and changed only `src/cache.cjs`, from a resource-only key to `tenant:${tenantId}:resource:${resourceId}`. The generated candidate patch SHA-256 is `560252a68fad1aaaf7ede085b08dda88eff2e853a3e6cc52d55e5283149b37fc`. The real run used an equivalent direct Node test because the first image did not contain npm; the fixed Harness image now includes container-only npm. Re-running the declared `npm test` in Docker passed 1/1, and the independent holdout passed for tenant A, tenant B, and an absent tenant. A prior holdout command failure was a verifier working-directory/API mistake, not a candidate failure; it was corrected without changing the candidate.

This is measured capability-use and real local-correction evidence, not final MiMo individual qualification. Remaining P1 work is selective repository analysis (LSP/AST/dependency/RepoMap where useful), autonomous continuation/recovery, prefill/decode/TTFT and wall-time optimization, broader practical corpus coverage, independent review, and quality-versus-cost comparison. The next implementation unit must address one of those gaps without repeating the completed capability run or moving Lord integration into AI Core.

## RepoMap dependency and impact capability (2026-12-14)

The bounded `repo_map` capability now reports the fixed Git revision, manifests, local import edges, matched files, and dependent-file impact candidates under the existing character budget. It is read-only and workspace-contained; it does not install dependencies, write the repository, create an index database, or add an agent loop.

The implementation reuses the pinned MiMoCode LSP design as the source-selection boundary and the pinned Aider RepoMap principles (definition/reference selection, ranking, and token-budgeted rendering) without importing either runtime. The bounded `repo_map` remains static and does not claim semantic LSP truth; the separate `lsp_lookup` tool reuses a workspace-owned TypeScript LSP adapter only when its adapter and pinned dependency are present. Missing LSP assets remain explicit UNKNOWN, not inferred facts. The model may select `repo_map`, `lsp_lookup`, native read/grep, or a combination from the task.

The current source is `runtime/mimo_repository.py` and the existing registry in `runtime/mimo_harness.py`. Docker-only verification passed RepoMap/Harness/capability tests 15/15, the AI Core Gate suite 107/107, and a deterministic dependency/impact check resolving `src/access.cjs -> src/roles.cjs` with `src/access.cjs` as a dependent. The updated image was built from the isolated worktree; the live checkout and model containers were not changed.

The preserved real RepoMap run was not restarted. Its receipt is `/tmp/mimo-repomap-candidate-20261214/receipt.json` (SHA-256 `2bbd812c6b45f84c759c06df79db380c10afad0f4f93fe520028d721f080829b`), with source revision `f20c24d1999e3b2c9fe5e7de39a652b583a2bbbc`, 7 model calls, 63,613 input tokens, 2,241 output tokens, 53,801 cached-read tokens, 0 compactions, and 1,057.31 seconds wall time. It ended with `LOCAL_CHAT_TOKEN_BUDGET_UNAVAILABLE` from the existing AI Core preflight HTTP 503; no candidate patch was produced. The empty candidate patch and status both have SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`. This is an infrastructure termination, not a RepoMap quality result, and no same-condition model retry is authorized by this evidence.

The fixed fixture's declared `npm test` was also run in Docker independently and failed before candidate execution because Node does not resolve a directory containing only `index.cjs` from `require("../src")`. This is recorded as a fixture-baseline failure, not as model or RepoMap evidence; a future practical case must use a valid package entrypoint while preserving the original task contract.

This remains P1 capability evidence, not individual MiMo qualification. Autonomous continuation/recovery, real-repository practical coverage, independent review, prefill/decode/TTFT and wall-time comparison remain open. No P2-P6 or Lord integration claim is made.

## Performance receipt instrumentation (2026-12-14)

The harness receipt now records UTC run start/end timestamps and per-request wall time, preflight input-token count, requested output budget, effective output budget, phase, and non-secret error codes. Successful and failed native model calls use the same record; a preflight HTTP 503 is therefore preserved as a failure reason rather than being mistaken for a model-quality result.

TTFT, prefill, and decode durations remain explicitly `null` with an `unknown_reason` because the current local AI Core Gate/client contract does not expose provider phase timings. The harness does not infer those values from total wall time. This keeps the performance comparison honest and identifies the next measurement boundary: expose phase timings in the existing Gate metrics contract or leave them unknown.

Docker verification after this change passed the MiMo Harness/Capability/RepoMap suite (15/15) and the existing AI Core Gate suite (107/107). No live model container, existing Run, source checkout, or Lord integration was changed.

## Natural tool-choice practical case (2026-12-14)

A fresh URL-boundary defect fixture was run after the previous RepoMap failure; the fixed source revision was `8142bec12ae1b085148112da43ceaa33e47bc09a`, the Harness image was `sha256:bb51c1f8fd1679e127325a7064993f23314b6387799e2d3137b03bcf7dff2952`, and the Q4_K_M model used the 16,384-token Gate. The task did not force `repo_map` or Skill retrieval. MiMo selected native `read` and `bash` for the small repository, inspected the dependency path, reproduced `api///users`, and used the existing edit tool to change only `src/url.cjs`.

The run reached `Idle` in 7 steps and 7 model calls with no compaction: 60,989 input tokens, 1,105 output tokens, and 705.615 seconds wall time. The saved receipt SHA-256 is `d16ce57de2d37ab8e13a849ac9fdbfe25609c7ddf2f73b0b31bac56d217b8e32`; the candidate patch SHA-256 is `8ae685aca934511b1bfdccadcbcf9ec14679af6c2eb8800629d6679881baf7bd`. Per-request wall and budget evidence is recorded; TTFT/prefill/decode remain UNKNOWN by the contract stated above.

The candidate was applied to a separate verification copy. Docker Node execution passed the declared public test (1/1) and four independent boundary holdouts (4/4), including protocol preservation, empty route, and repeated boundary slashes. The source fixture remained unchanged. This demonstrates model-decided native-tool selection and a completed local code correction; independent reviewer judgment, autonomous recovery, broader corpus qualification, and Lord integration remain open.

## Automatic context recovery evidence (2026-12-14)

The first real DebugAI impact-analysis run reached the public agent's context footer after a large repository listing and source read, then failed before the next model turn with `LOCAL_CHAT_CONTEXT_INSUFFICIENT` (HTTP 422). The saved failed receipt is `267175347351f9dfccb597c1a1777137e55da29102292fb1f131d35a3b95ddeb`. The root cause was a contract gap: the harness recovered only its own `MIMO_CONTEXT_BUDGET_EXCEEDED`, while the live Gate emitted its distinct context-insufficient code. The fix adds that Gate code to the existing pinned agent `_do_compact()` recovery path; it does not add another loop, silently lower output, or rewrite tool results.

The changed Harness was rebuilt as image `sha256:00a6eb4fc76686de9325c0d026150d0c649e63e8d4fb581d5ed6adecdfd39b9b` and the same fixed DebugAI source was re-run once. The Run performed two compactions (`~11752` and `~12727` estimated tokens), reached `tool_turn_after_compaction` twice, and preserved the fixed 16K context. Its receipt SHA-256 is `6924afc3d4209878d0e9732778556589acff7670dc3d91547879f06e7bf09ccb`; it ended after 7 steps/9 model calls with `LOCAL_CHAT_CONTEXT_INSUFFICIENT` because compaction continuation encountered upstream 503s and the compaction model failed to produce a final summary. This is proof that the missing recovery edge now fires, not proof of completed large-repository qualification.

Docker regression after the fix passed the MiMo Harness/Capability/RepoMap suite (16/16) and the AI Core Gate suite (107/107 on the confirming run). Remaining P1 work is to reduce large-repository tool/context cost and make continuation resilient to upstream unavailability; semantic LSP is workspace-dependent through the optional existing-repository adapter, and no P2-P6 or Lord integration claim is made.

## Native tool-output budget (2026-12-14)

The Harness now reuses the pinned MiMoCode per-tool configuration for `read` and `bash`: observations are bounded to 16,384 bytes, `read` views to 1,200 lines, and `bash` output to 800 lines. This is a context-cost control around the existing MiMoCode tool protocol, not a second tool loop or a semantic result truncation claim; the model can still choose native `read`, `bash`, `repo_map`, `lsp_lookup`, or Skill retrieval for the task. The bounded RepoMap remains an approximate static index; exact semantic LSP is only workspace-dependent through the optional adapter.

The change was verified in Docker with the focused Harness/Capability/RepoMap suite (17/17) and the existing AI Core Gate suite (107/107). The resulting image digest is `sha256:e6549e404551fa779ed0b28e81a50ec3ca7c08247dd5ada15e8e3007f82340c6`. This is a measured reduction of observation capacity before the next large-repository run, not a claim that the large-repository practical case has passed; the preserved RepoMap and DebugAI receipts remain the source of truth for the unresolved 503/continuation boundary.

## RepoMap query and impact correction (2026-12-14)

The authenticated fixed-source DebugAI validation used the new output budgets and let MiMo choose the investigation method. MiMo selected `repo_map` first, then native `read` and `bash`. The saved receipt is `/tmp/mimo-debug-ai-impact-budget-auth-20261214/receipt.json`; it reached four successful model calls and then ended at the next preflight with `LOCAL_CHAT_TOKEN_BUDGET_UNAVAILABLE` (HTTP 503), after 43,593 input tokens, 591 output tokens, and 961.196 seconds. No source candidate was produced. The trajectory exposed a RepoMap defect: a query matched when any path token occurred, so common `server`/`control` tokens returned a broad catalogue and hid the requested target. A malformed native bash call was also preserved as a tool error, not treated as source evidence.

The query predicate now requires all query tokens, and a matched file returns both its resolved direct local dependencies and reverse dependents in the bounded `impact` contract. The fixture regression verifies `src/access.cjs` together with its `src/roles.cjs` dependency and no reverse dependent. Docker verification after this correction passed the focused Harness/Capability/RepoMap suite (18/18) and the unchanged Gate suite (107/107). A post-fix authenticated real-repository Run is preserved at `/tmp/mimo-debug-ai-impact-repomap-fix-20261214/receipt.json`: MiMo chose native `bash` and `read` for this task, performed one native compaction, and ended at the deliberate six-step bound with `LimitsExceeded` after 68,392 input tokens, 927 output tokens, and 1,503.838 seconds; no candidate was produced. This proves the correction does not guarantee practical completion by itself; the remaining P1 boundary is adaptive bounded completion and validation of the workspace-dependent LSP path, not a basis for a P2-P6 or Lord integration claim.



## Optional existing-repository LSP bridge (2026-12-14)

The Harness now exposes lsp_lookup through the same pinned MiMoCode registry. It reuses the mounted repository's existing server/adapters/typescript-lsp.js and node_modules/.bin/tsc only when both are present; it does not install a server, create a second loop, or infer missing locations. Definitions, references, and document symbols are normalized to workspace-relative paths, bounded to 100 results and an 8,000-byte response, and external paths are discarded.

The fixed clean DebugAI source correctly returns LSP_TYPESCRIPT_DEPENDENCY_UNAVAILABLE because its clean clone has no node_modules. A read-only live-checkout validation with the existing dependency returned documentSymbols successfully (19 compact results, 4,345 encoded bytes). Docker verification after the final byte-budget correction passed 21/21 focused tests and the unchanged Gate suite 107/107; the final image digest is sha256:7315a5c85b1f8df5d1b985cde720da9af215dce2c9e660af5be56274469e4c47. This is a reusable semantic lookup capability, not individual MiMo practical qualification or Lord integration.
A deterministic Docker check against the same fixed DebugAI source now returns the exact target plus two resolved direct dependencies (`orchestrator/durable-contracts.js`, `server/command-module/work-graph.js`) and three reverse dependents (`server/control/run-observation-provider.js`, `server/tests/work-graph-execution.test.cjs`, `server/workflow.js`). The result is compacted because the repository-wide edge set is bounded at 178 entries, but the `impact` fields remain explicit. No model was started for this check.

## Failure-stage evidence and no-implicit-retry correction (2026-12-15)

The Harness now records whether a failure occurred during native token preflight, context-budget recovery, or inference transport, with a non-secret correlation ID, endpoint, HTTP status, error code, failure class, elapsed time, and explicit retry authorization. A preflight 503 is therefore not silently treated as a transient model failure, and an authorized native compaction remains the existing single recovery path rather than a second agent loop. Terminal failures retain a receipt with `status=FAILED` and the failure evidence; successful receipts keep their prior schema and candidate evidence. The updated image is `ai-core-mimo-harness:failure-evidence` with digest `sha256:0392825e51e0334d7d4ef426d858e0984b388cf550521f0c2b5491ddbeccff36`. Docker verification passed 129 focused Harness/Gate/RepoMap/LSP/capability tests, and an image-source readback passed. This separates failure stages for the next new R2 practical run; it does not claim that the upstream 503 or R2/E01/E03/E07 practical completion is solved.

## Gate-side preflight failure diagnostics (2026-12-15)

AI Core Gate preflight failures now retain the specific backend operation (`/props`, native input-token count, or fallback template/tokenize), upstream HTTP status when available, a bounded failure kind, and the Harness correlation ID. The response never includes backend body text or request content. This preserves the existing error codes and authorization boundary while allowing the Harness receipt to distinguish Gate token-preflight failure from inference transport failure before any new model run is attempted.

## R2 practical correction evidence (2026-12-15)

A new R2 small-repository task used source revision `8142bec12ae1b085148112da43ceaa33e47bc09a`, the fixed `ai-core-mimo-harness:failure-evidence` image (`sha256:0392825e51e0334d7d4ef426d858e0984b388cf550521f0c2b5491ddbeccff36`), the live healthy MiMo Gate, and a 16,384-token context. The first run reached `Idle` in 7 calls, used 60,087 input and 1,050 output tokens, and took 712.554 seconds; receipt SHA-256 is `5796366ddbc48b662091ef5fef67527002589e0e16160c5ae30aa7f7e1545055`, candidate patch SHA-256 is `ae59e8ba2fa5be85b18286c775ec7b80ee1998d359cec8c0fdc9c212d3630c73`. Public `npm test` passed 1/1, but independent empty-path and repeated-slash holdouts exposed a candidate defect, so the first candidate is not accepted.

The saved correction run used the failing candidate at revision `e360563eae4e586ebc4633b3335f118c2ee5eb4d`, not the original source, and supplied only the holdout evidence. It ended at the bounded 6-step limit after 48,280 input and 633 output tokens in 145.219 seconds, but produced a local correction patch (SHA-256 `4966f3dfeac6405c51a9235b41c2f573c47f55445caac4f24a060364c0a0f6ed`) that was independently applied and verified in Docker: public test 1/1 plus 6/6 boundary holdouts passed. Correction receipt SHA-256 is `c1f810bdbda312c4ba3cf750b1b964bf2ad17d2f9ed72c87a742ba1b24adaba5`. This is a completed local candidate correction, not yet independent Reviewer/API delivery or formal Lord acceptance.

## Execution identity binding (2026-12-15)

New receipts add the fixed source revision, Harness and Gate image identifiers/digests, model weight digest, chat-template revision, execution profile, weight binding, context window, capability-profile schema, and private base URL. Values not supplied by the container orchestration remain `UNKNOWN`; no digest or template identity is inferred. This makes Source/image/model/template mismatches auditable without adding another state owner or changing the existing agent loop.

The optional Compose component now supplies image names and the corresponding identity fields through explicit environment variables. A digest must be supplied by the fixed build/launch procedure; the Harness never derives it from a mutable tag. The active distilled-model Compose used by the existing Host is a separate runtime source and currently has a false-negative default healthcheck (`curl localhost:8080/health`) while the backends bind their private Unix sockets; no restart or runtime replacement was performed in this work.

## Progress-gated adaptive step budget (2026-12-15)

The fixed step value supplied to the public MiMo loop is now treated as an initial effort budget when adaptive mode is enabled, not as an unconditional completion ceiling. The existing pinned loop remains the sole owner of parsing, tool execution, compaction, trajectory state, and termination.

After a non-idle step, the adapter extends the existing agent limit only when the boundary was reached and the preceding turn had no tool-call format error. Extensions are bounded by max_step_limit (default 32) and grow in small increments. Idle completion, format correction, preflight failure, and inference failure do not buy another model call. The exact extensions are recorded in the existing receipt capability profile.

This adopts the useful part of adaptive-effort execution without adding a judge, second loop, hidden reasoning, or unconditional token/step increase. It addresses the preserved six-step R2 termination as a common execution concern; it does not claim that more steps alone solve context, transport, model-quality, or independent-acceptance failures.

Docker-only focused regression passed after the change. A real MiMo rerun and formal Lord acceptance remain required before this is treated as individual-AI qualification.

## Public retry boundary (2026-12-15)

The pinned mimoagent OpenAI-compatible model decorates its private query method with a five-attempt retry policy. The Harness now calls the decorator's underlying implementation once after its existing native preflight, while retaining the client's max_retries=0 setting. A 503 or timeout therefore becomes one inference-stage receipt observation instead of an unbounded or hidden public-loop retry.

This is not a blanket ban on the existing authorized context compaction recovery: context preflight still uses the pinned native compact path once. Transport failures remain failures and are not converted into model-quality results.

The behavior is covered by a Docker-only deterministic test of the unwrapped call boundary and the related 132-test AI Core regression. A live inference retry comparison remains UNKNOWN until a new fixed-identity model run is authorized and completed.

## Successful-tool progress gate (2026-12-15)

Adaptive step extension now observes the pinned public loop's actual tool outcomes through a thin adapter wrapper. A turn containing a tool exception or an explicit `success: false` result cannot purchase additional steps, even when the public loop reports no format error. Successful outcomes are counted in the existing adaptive-step receipt event. This preserves the public loop and native recovery path while preventing failed diagnostics or failed tests from being misclassified as productive progress.

The change is a common execution policy, not an E01/L3-specific rule and not a completion claim. Deterministic Harness tests cover exception, failed-output, successful-output, and legacy dictionary outcomes. A fixed-identity real-model comparison remains required before measuring practical quality or wall-time impact.

## Symbol call candidates for complex repository analysis (2026-12-15)

The bounded RepoMap now includes static call-site candidates for symbols defined by matched files, with source path, line, target file, and target definition line. It expands the existing symbol scan to a bounded 64 definitions per file and caps references at 320. This supplies concrete caller candidates for complex design/debug work without claiming semantic LSP truth; exact meaning still requires targeted source inspection or the optional LSP adapter.

The result remains read-only, workspace-bounded, and token-budgeted. It is intended to reduce caller omission and unsupported impact claims such as the preserved R2 review finding; it does not certify correctness, replace independent review, or change Lord integration status.

## Integrated MiMo recovery, capability, and semantic-analysis path (2026-12-16)

The existing isolated MiMo implementation work was fast-forwarded into the qualification branch without replaying a model run. It combines the already-pinned native streaming/terminal guard, reversible observation paging before compaction, exact candidate-resume binding, source-role-aware LSP references, bounded RepoMap call candidates, and versioned on-demand workspace skill loading. Workspace skill metadata is cached by file identity, name collisions are rejected, and content is loaded in hash-bound pages; no capability search result grants permission or creates a second loop.

Docker verification of the integrated source passed the focused Harness/Capability/RepoMap/LSP suite (59/59) and the existing model-gate module (107/107). The rebuilt component is `ai-core-mimo-harness:local`; embedded runtime hashes matched the checked-out source (`mimo_harness.py` `2f1f6b7e2b844ab31a0b21ce682634e10aac3e612a1f5f712bf84f9520265363`, `mimo_capabilities.py` `94d8db9bb9df552cb96663496948031da8c1bc75dedebfa4919a80ff9f10b058`). The broad AI Core suite is not a qualification gate for this change in the slim Harness image: it still includes unrelated training/transformer/torch fixtures and optional dependency failures; those failures were not converted to PASS.

This is an implementation and deterministic regression milestone, not MiMo individual completion. The saved R2/E07 model runs were not restarted, and real semantic acceptance, independent review, and the remaining P1 practical evidence remain open.

## Compaction transport boundary (2026-12-16)

The saved R2 receipts showed a repeatable boundary failure after native context admission: normal turns were admitted at 13,990 input tokens with a 2,048-token output request, then the existing compaction query was sent through the stream collector and ended as `MIMO_STREAM_LENGTH_EXHAUSTED` after 906.546 seconds. The residual run had the same failure after 1,025.438 seconds. A separate saved run reached the inference endpoint and returned HTTP 503 after 600.147 seconds; that transport failure is independent and remains unresolved.

The adapter now selects the pinned public client's non-stream request only for the native plain-text compaction query. Normal tool turns retain streaming and strict terminal/tool-call validation. Admission still uses the exact wire `stream` and output budget, and no retry, lower budget, or model rerun is introduced. Docker verification passed the focused MiMo suite (60/60), the unchanged model-gate suite (107/107), and source/image parity for `ai-core-mimo-harness:compaction-fix`. This is a deterministic recovery correction; saved R2 and E07 runs were not restarted, and individual MiMo acceptance remains open.

## Truncated read projection boundary (2026-12-16)

The fixed-source R2 rerun reached native compaction without the prior stream-length failure, but the saved receipt still ended at 600.142 seconds with `UPSTREAM_UNAVAILABLE`. The llama-server log shows the compaction request was still pre-filling a 9,875-token prompt when the Gate's 600-second upstream socket timeout cancelled it. The model-visible read observations used the pinned MiMoCode truncation prefix (`...output truncated...` before the `<path>` marker), so the prior reversible paging predicate did not recognize them.

The paging predicate now locates and validates the bounded `<path>` marker anywhere in a read observation, while archiving the exact original bytes and retaining the existing verified range-retrieval contract. Docker verification passed the focused MiMo suite (61/61). The new receipt and native observations are preserved under the existing R2 evidence directory; no retry or model rerun was started after this correction, and the remaining Gate/llama timeout is still an open P1 infrastructure boundary.

## Historical bash projection boundary (2026-12-16)

The changed-condition R2 receipt confirmed that large native bash results, not read results, were the remaining context source for this task: `paged_read_observations` was empty and the compaction request still reached 8,467 backend prompt tokens before a 600.153-second `UPSTREAM_UNAVAILABLE`. The pinned wrapper's actual prefix contains an operation id (`[native bash observation <id>; ...]`), so the prior exact prefix check also missed those results.

Large completed historical bash observations are now archived through the same reversible projection path without relying on the wrapper prefix; explicit `exit=1` failure observations remain visible and are not paged. Docker verification passed the focused MiMo suite (62/62), including the exact saved-R2 output shape. The changed-condition receipt remains preserved; a new model run is not authorized until this correction is built and its offline contract checks remain green.

## R2 changed-condition completion after bash projection (2026-12-16)

The fixed-source R2 read-only impact-analysis run was executed once after the historical-bash projection correction with source `12fc1bb6e76f359a0ac750f0569174caa85fe662`, image `ai-core-mimo-harness:compaction-fix-v3` (`sha256:068d46654fb71b15f8563251b8a1207e89f578cc2d4306c7902225939e1f3320`), and a 16,384-token context. It reached `Idle` in 6 model calls and 439.671 seconds, with 60,902 input and 1,482 output tokens, no compaction, no transport failure, and no patch candidate because the task was read-only. The receipt is preserved at the existing R2 evidence path under `candidate-harness-40c8ceb28/bash-fix-20261215/` (SHA-256 `3be84f9d64c28c9ebe674d02599d6765a43bf227b69778b59c13e8a798166491`).

The run confirms that the v3 projection correction removed the prior compaction/600-second boundary for this fixed task; it is not, by itself, proof of code-generation, Sandbox, independent Reviewer/API delivery, or full MiMo P1 completion. The model produced a correction/supplement report and the existing candidate remained empty as required by the read-only request. Formal semantic acceptance and the remaining R2/E01/E03/E07 practical evidence remain separate gates.

## Practical candidate holdout corrections (2026-12-16)

The saved E01 MiMo candidate was preserved and reviewed without replaying its 11-call model run. Its original independent checks passed, but an additional Docker holdout exposed that the generated sign CLI treated `-0` and `-00` as negative; the isolated corrected candidate uses an explicit signed-zero predicate and passes 7/7 candidate tests, including the original normal/invalid cases and the new signed-zero cases. The corrected local candidate identity is `fc01ba693397439d817a43c91b9f870c3da275ef` with source hashes recorded in the existing E01 evidence snapshot. It remains candidate-only; no DebugAI source was changed or applied.
The saved E07 correction Run was not replayed because its durable continuation carried an unknown-effect boundary and could not be safely resumed. The persisted failed check showed the model candidate changed only `src/index.cjs` and left the latest-started-wins behavior in `src/core.cjs` unchanged. A deterministic isolated successor based on the saved source added a monotonically increasing start sequence, passed the authoritative race oracle (`DEBUGAI_ORACLE_COMPLETE:9dedf5491702c89a8c9a613a587df9b026be396477550692dbf3f1898cd1cc6d`), and is preserved under the E07 evidence directory at local commit `badcd7e61ca9c57b40e7bec771916bf509c743f0`. This is a safe correction artifact, not proof of a new MiMo model response or formal Lord acceptance.
## RepoMap hard-cap correction (2026-12-16)

The independent reproduction found that the compact RepoMap branch copied the complete `impact` lists after the normal size-reduction attempts. On a 500-file `example` query, a requested 2,000-character result therefore returned 21,510 characters. The correction retains the existing read-only static-analysis contract, records impact counts, and incrementally admits file paths, manifest summaries, impact paths, and symbol references only when the serialized result remains within the effective cap. Long queries are previewed with an explicit `query_truncated` marker; the Tool boundary uses the same compact JSON serialization. A minimal revision/query envelope is the final fail-closed fallback.

Docker verification of the corrected image passed all 63 MiMo Harness/Capability/RepoMap/LSP tests, including 500-file impact fixtures at 2,000 and 12,000 characters and a 10,000-character query. This fixes a common context-budget contract defect without claiming semantic LSP truth or MiMo individual qualification. The existing R2/E01/E07 receipts were not replayed; the next P1 work remains practical MiMo self-directed code generation, correction, and independent holdout evaluation.

## Length-ended complete tool-call compatibility (2026-12-16)

The first new MiMo self-correction attempt reused the unresolved E07 failure evidence and fixed source/image. Three tool turns completed, but the fourth ended with `finish_reason=length` before any edit; increasing the requested output budget from 768 to 1,536 changed the stopping point but did not make that turn complete. The public `mimoagent` model adapter preserves non-empty length-ended payloads, so the Harness now admits a length-ended turn only when it contains structurally complete tool calls (unique IDs, function names, and valid object arguments). Plain text, empty, or incomplete length-ended responses remain fail-closed as `MIMO_STREAM_LENGTH_EXHAUSTED`; no uncertain request is replayed.

The correction is covered by a deterministic complete-tool-call regression alongside the existing incomplete-length rejection. This is a common public-loop compatibility improvement, not an E07-specific acceptance or a claim that the model completed the task. The next fixed-identity practical run must measure whether the admitted complete call enables local correction and independent retest; the prior failed receipts remain preserved.

## MiMo self-correction after stream-contract fix (2026-12-16)

Using the stream-length image `ai-core-mimo-harness:stream-length-v5` (`ai-core-mimo-harness@sha256:0e697e80da85de47963a1ed146d1188307be6e8ea6f8537dd995ea2f49f0c9dc`), MiMo re-ran the unresolved E07 correction once against source `666237e44fb782068c52cc6f6f5f519fac1041a9`. It reached `Idle` in 6 model calls and 256.863 seconds, using 52,049 input and 1,209 output tokens. The saved receipt is under `e07-mimo-self-correction-20261216/candidate-stream-length-v5/` with candidate patch SHA-256 `1fa51de9ad84ab232ad7e095c1efe8e2effc3c34a9328b79dc3c0ce34e44073b`; the candidate changed only `src/core.cjs` and the model reported the public oracle complete.

The exact candidate was materialized without applying it to the owning repository. Independent Docker-only verification passed the original `node reproduce.cjs` oracle and a three-overlap latest-started-wins holdout (`E07_HOLDOUT_COMPLETE`). This is the first new MiMo self-directed correction evidence for the previously unresolved E07 case; independent reviewer/API delivery, broader 14-capability qualification, and Lord integration remain open.

## Multi-file feature candidate and context-completion boundary (2026-12-16)

On a new clean four-file PriorityQueue fixture, MiMo generated `peek`, stable FIFO behavior for equal priorities, and `remove(value)` in `src/priority-queue.cjs`, and updated only its focused test. The fixed 16K/stream-length image produced a 1,615-byte candidate after 18 calls and 1,978.927 seconds (209,102 input, 4,478 output); candidate patch SHA-256 is `f1a73d7551ac42bc5bda9e6b5cbbad71fa5d39eb0b33b620d312df1692c7b505`. The run then failed during context recovery with `UPSTREAM_UNAVAILABLE` after the history reached the 16K boundary; it is not an autonomous normal termination.

The saved candidate was independently materialized and passed the public `npm test` (`PUBLIC_PRIORITY_QUEUE_COMPLETE`) plus a Docker-only holdout for equal-priority FIFO, non-destructive `peek`, missing removal, and duplicate removal (`PRIORITY_QUEUE_HOLDOUT_COMPLETE`). This separates successful multi-file generation and candidate quality from the remaining long-run context/compaction completion problem; the candidate is not applied to DebugAI or AI Core.

## Earlier model-directed compaction warning (2026-12-16)

The PriorityQueue receipt reached 15,552–15,581 admitted input tokens before the model requested compaction; the summary request then reached 11,986 input tokens and the local Gate returned `UPSTREAM_UNAVAILABLE` after the existing timeout. The Harness now reuses the pinned MiMoCode Compact tool and native summary path but moves its context-usage warning from 82% to 68% of the admitted compaction threshold. This gives the model more time to compact without lowering the generation budget or deleting required history.

The warning fraction is recorded in the capability receipt. This is a common timing/configuration correction derived from the real run, not a completion claim; a new fixed-identity practical run is required to measure whether earlier model-directed compaction improves normal termination and total wall time.

## Public overflow check and adaptive context recovery (2026-12-16)

The pinned MiMo Code revision 044040f973cdcfbc0dc56ca89e68e1930e305ddc was inspected at packages/cli/src/session/prompt.ts. Its relevant order is usable-window detection, checkpoint rebuild when available, and automatic compaction only when checkpoint recovery cannot proceed. The Harness reuses that order while keeping pinned mimoagent as the sole loop, tool executor, and native compact owner.

The native token preflight is now the overflow observation for normal turns. At 90% of the configured 16,384-token window, bounded by the existing 1,024-token buffer, the adapter invokes the public agent native compact once, re-admits the rebuilt history, and retains the original output budget. Failed, non-reducing, or rejected compaction restores the exact prior messages and records an event; no output-budget reduction, request replay, or fabricated completion occurs. A history marker and a run-level compact budget prevent repeated no-effect recovery.

The receipt records adaptive mode, public-source basis, threshold, before/after input tokens, compact count, and failure class. Fixed-mode comparison remains available through adaptive_context=false. This is adaptive context recovery, not a claim that step extension alone is adaptive inference; dynamic effort still requires a separate measured comparison of quality, completion, wall time, and token use.
Decision and alternatives: reuse MiMo Code overflow semantics and the existing mimoagent compact implementation; do not import a second MiMo Code session state machine or invent a second checkpoint owner. This preserves the Docker boundary, candidate receipts, and single-loop contract. Rollback is the fixed-mode comparison or reverting this AI Core change. Unknowns: the slim Harness has no MiMo Code checkpoint writer, and a new fixed-identity real run must measure practical wall-time and quality impact.
## Public component-group adoption and adaptive effort (2026-12-16)

The implementation priority is now lowered from Harness-local feature repair to public component reuse. The pinned `mimoagent` release remains the execution kernel, native tool loop, trajectory state, and model adapter. The pinned MiMo Code source remains the reference for overflow detection, checkpoint-first recovery, automatic compaction, and context-budget semantics. `llama.cpp` remains the physical runtime owner; threads, batch, quantization, KV cache, and prefix reuse are measured at the model-runtime boundary rather than reimplemented in this Harness.

The adapter now exposes a public-component-compatible effort policy at the existing `run_task` boundary. `adaptive_effort` chooses an initial step/output budget from observable task shape, records the decision, and then lets native tool progress, a structurally complete length-ended tool call, and MiMo Code-compatible context events adjust effort. `--no-adaptive-effort` is the fixed comparison. This is not a second planner or Agent Loop, and it does not claim that a package named DART, Plan-and-Budget, or Adaptive Fusion has been imported.

Direct adoption status is explicit: `mimoagent` and the MiMo Code compact/context behavior are reused directly; the DART/Plan-and-Budget/Adaptive Fusion ideas are represented only by the bounded adapter until a pinned implementation compatible with the local llama.cpp/OpenAI contract is verified. Importing an incompatible external loop would duplicate state, history, and safety ownership and would increase development time.

Before this change, the initial budget was always the caller's fixed step/token pair and adaptation began only after a boundary. After this change, the receipt records requested versus initial effort, task-shape signals, later extensions, output-budget changes, and context recovery in one execution record. Rollback is `--no-adaptive-effort`; existing model/tool/receipt contracts remain unchanged. Quality, completion rate, total wall time, token use, and physical throughput remain UNKNOWN until a fixed-versus-adaptive real run and a separate llama.cpp runtime comparison are completed.

Traceability: formal design v1.5.1 P1 MiMo individual completion, adaptive inference and performance objectives; ownership remains AI Core for model runtime and inference policy, while DebugAI/Lord owns later orchestration and product integration. Safety and candidate-only boundaries are unchanged.


## Failure-evidence effort reallocation and CPU8 runtime contract (2026-12-16)

When the native loop executes a tool and receives a distinct failure observation with workspace metadata, the next existing model turn may receive one bounded output-budget increase. This reuses the existing output-budget ceiling and progress-gated step extension; it does not retry a request, regenerate a successful candidate, or create a second loop. Repeated failures without a new executed observation, parser-only errors, and empty outputs do not increase effort. The receipt records the reason, previous and next budgets, step, and observed failure count. The pure budget policy is regression-tested in Docker.

The Host resource contract was measured and applied as a reversible runtime candidate: parent cgroup ai.slice/ai-core.slice CPU quota 8, MiMo 9B cpus=5, llama.cpp -t 5, affinity 0-4; each non-MiMo model is cpus=1, -t 1, affinity 5-7, for a formal four-model total of 8 CPU equivalents. The existing six-name transition/lease model set is retained for journal compatibility; old compatibility services use the same one-CPU non-MiMo ceiling. The Gate now compares each running container affinity with the Compose-declared value rather than a hard-coded 0-5, and its parent quota check reads the existing 8-CPU contract. Parent budget, Compose, model command, and Gate health were read back without starting inference.

The runtime change is not a MiMo quality result. The CPU5 image and transition files are operational candidates until a fixed-identity real MiMo run measures prefill, decode, completion, quality, and total wall time. Rollback is the prior recorded Gate image/Compose candidate and the previous 3-CPU model allocation; the existing Lease Journal and candidate receipts are retained. The unresolved external dependency is permanent source ownership/readback of the live AI Core transition files; the temporary image digest and exact runtime files are recorded in the execution handoff.


## Non-mutating candidate checkpoints (2026-12-16)

The first CPU5 practical Run reached Idle but returned a clean final workspace after the model reverted its edits; its receipt therefore had no final patch despite a useful final response. The Harness now snapshots the isolated workspace after each real agent turn using a temporary Git index, so checkpointing does not modify the agent index or source. If the final diff is empty, the latest non-empty checkpoint is copied into the existing candidate receipt as an unaccepted candidate with its original step and hash. Checkpoint evidence is retained separately and is still subject to independent tests, holdout checks, review, and explicit application approval. Empty or parser-only turns create no checkpoint, and this does not add a loop or regenerate a successful candidate.

This change directly reuses the existing candidate/receipt boundary and MiMo Code checkpoint-first principle. It fixes result retention, not model reasoning quality. Rollback is the prior final-only collection path; the new behavior is covered by a Docker regression that verifies the workspace index remains unchanged, plus the existing 69 MiMo and 107 Model Gate tests. The next fixed-source practical Run must confirm that an intermediate candidate is actually retained and independently testable.


## Checkpoint retention and failure-driven local correction (2026-12-16)

The fixed-source CPU5 Checkpoint verification Run used source `e21d2af40530140709833d9a5a1685227825fe4c`, Harness revision `921b247e2`, the `checkpoint-retention-v1` image (`sha256:8591bed2c8f2f4ab9e2f20014de9cfd88e7a220f9051005dbb6d1c0ff32f24b0`), the MiMo Q4_K_M weight, and a 16,384-token context. It made 11 model calls in 995.565 seconds, consumed 104,841 input and 2,444 output tokens (102,696 cached reads), and ended with a context-recovery failure followed by a non-retryable 503 after 600.165 seconds. The provider did not expose TTFT/prefill/decode phase timings; those remain UNKNOWN rather than being inferred from wall time.

Seven non-empty checkpoints were retained at steps 5 through 11. Steps 6–11 had the same 1,652-byte patch. The final workspace was not silently accepted: the receipt projected the last checkpoint as an unaccepted candidate with patch SHA-256 `aba7072d5085bba15529f56a471ce3ad3dcc1caa04c878e5478fd6a3f831cea9`. The two failure-evidence output-budget events were 1,152 -> 2,304 at step 1 and 2,304 -> 4,096 at step 2; no step extension occurred. This separates progress retention from completion and shows that the model had already produced a stable candidate before context recovery failed.

Independent Docker verification of that checkpoint found the pinned fixture baseline and the candidate both lacked `module.exports = PriorityQueue`; the public test therefore failed before exercising the new behavior. The baseline was tested separately, so this was not attributed solely to MiMo. The preserved candidate and this failure evidence were then supplied through the existing hash-bound resume contract, without regenerating the feature. MiMo produced a 1,692-byte local correction adding the missing export and retained the two-file scope. That bounded correction reached its six-step limit in 527.209 seconds with 54,984 input and 1,106 output tokens; it is not an `Idle` completion. Nevertheless, independent Docker verification passed the public test and the priority-queue holdout. This proves the saved-candidate -> independent failure -> local MiMo correction -> independent retest path, while final acceptance remains separate and requires the normal Sandbox/review/application gates.

The result does not qualify MiMo's full 14-capability completion or resolve the remaining context-recovery/503 boundary. It does confirm that intermediate checkpoints are useful recovery inputs and that the existing resume contract prevents unconditional candidate promotion. The next P1 work should measure the compact/recovery boundary and practical completion on a distinct case, reusing this evidence rather than replaying the same PriorityQueue generation.


## Dynamic usable-window compaction trigger (2026-12-16)

The completed Checkpoint Run showed that a fixed 14,745-token warning threshold was too late after failure-driven output growth: with a 4,096-token current output budget, the next 12,332-token input was rejected before normal recovery. Earlier observation paging also could not admit the 4,096-token request, and the native Compact request then ended in a non-retryable 503 after 600 seconds. The failure is therefore separated into admission pressure and upstream Compact transport, not misclassified as a candidate-quality failure.

The adaptive context path now computes its preemptive trigger from `context_window - current_output_budget - compaction_buffer` on each successful turn. At the current 16K/1,024-buffer configuration this is 14,208 tokens for a 1,152-token output budget and 11,264 for a 4,096-token budget. The receipt records the effective trigger and output budget on successful compaction events. This preserves the requested generation budget while giving the pinned MiMoCode/mimoagent compaction path time to operate before the next turn becomes unadmittable; it does not add a loop or silently clamp output.

The isolated image `ai-core-mimo-harness:dynamic-compaction-v1` (`sha256:4acb93f71f9ff4a72eaff786952ba88d8523d0afd376adac352b40d474a5574f`) passed 70 Docker-only MiMo Harness/RepoMap/LSP tests. A new fixed-identity real run is still required to measure whether earlier compaction removes the 503 boundary; no quality or completion improvement is claimed from the offline regression alone.


## Reversible projection for completed non-source tool results (2026-12-16)

The Harness now reuses the pinned MiMo Code `shrinkLargeToolResults` principle for completed historical tool results beyond `read` and `bash`. When a prior `repo_map`, LSP, skill, or other admitted tool result is at least 8,192 UTF-8 bytes, the existing reversible observation archive stores the exact bytes and the model-visible history receives only a hash-bound retrieval marker. The current round and failure observations remain intact, so the projection cannot erase the evidence needed for the next decision and retrieval does not rerun the tool.

This is a common context-cost correction, not a second loop, state owner, semantic truncation, or quality claim. The change is isolated to `runtime/mimo_harness.py` and its regression test; Docker execution passed the focused Harness suite (47/47), while the full AI Core discovery suite remains non-gating because it includes unrelated optional training dependencies. The source change is committed as `8253f87d5` on `codex/main/mimo-harness` and pushed. A fixed-identity real run is still required to measure context reduction, completion, quality, and wall-time impact; rollback is the prior observation projection path.


## Practical MiMo multi-file debugging evidence (2026-12-16)

A clean two-file dependency fixture was used after the single-file slug task; the model had to inspect `src/label.cjs` and `src/constants.cjs`, repair the missing export and shared separator, and run the declared test. The fixed source revision was `df72ad139086553f5c092b606cbfe36ee931ce3a`; the pinned mimoagent and MiMo Code components were unchanged. MiMo produced a 538-byte candidate after 8 model calls in 195.522 seconds, with 68,938 input and 1,067 output tokens. The run reached `LimitsExceeded`, so the candidate is not treated as autonomous normal completion.

The exact candidate was materialized in a separate Docker-only verification copy. The public test and independent holdout both passed (`MULTIFILE_LABEL_HOLDOUT_PASS`). The receipt recorded the fixed Harness source revision and image digest. During this run the existing Compose contract was found to hard-code `ai-core-mimo-harness:local` while recording the requested image through environment variables; `compose.mimo-harness.yml` now resolves `image` from `MIMO_HARNESS_IMAGE`, and `docker compose config --images` plus the 47-test Harness suite pass with the fixed image.

This evidence establishes multi-file dependency tracing, candidate generation, and independent quality, but not full 14-capability qualification, normal autonomous termination, Sandbox/Reviewer/delivery integration, or formal Lord acceptance. The candidate remains un-applied and the fixture remains outside the product repositories.


## Fixed public compaction component adoption (2026-12-16)

The MiMo Harness now directly reuses `mimoagent.compaction.surgery.messages_for_compaction` from the pinned `mimoagent` revision `c3df8469f250b15e7906487a6d52be4c1827a509`. This public function removes history before the latest compact boundary without invoking a model, mutating the caller, or owning RunAuthority. The Harness calls it before its existing admission and reversible archive fallback, while preserving the no-boundary identity path and retaining the existing native compact owner.

This component was selected over a second agent/session loop or a full MiMo Code runtime because it supplies the needed history surgery with the smallest interface and no duplicate state owner. MiMo Code remains the reference for checkpoint-first/context behavior; its full CLI is not imported. The public component is an AI Core concern; DebugAI/Lord still owns later orchestration, approval, evidence, and delivery boundaries.

The integration is fail-closed: an unavailable or invalid public helper is not converted into a successful compact, and existing admission, archive integrity, sensitive-value handling, and native fallback remain authoritative. Rollback is the prior local-only compaction path. Docker tests pass 49/49 for the Harness and 22/22 for repository, LSP, and capability contracts after the change. Real quality, completion, and wall-time impact remain UNKNOWN until a fixed-identity practical run; no model run was repeated for this non-inference component change.

## Standalone local use

The MiMo development AI is runnable without Lord through the existing Docker
Compose harness. From this repository, invoke
`scripts/run-mimo-development.sh /absolute/path/to/repository "task"` with the
existing `AI_CORE_API_KEY` and Gate/model environment already configured. The
repository is mounted read-only at `/source`, cloned into the container-only
`/workspace`, and the candidate patch plus receipt are written to
`MIMO_CANDIDATE_HOST` (default `/tmp/mimo-candidates/<run-id>`). Before Compose expansion the wrapper exports both resolved host paths, so the requested repository is the actual read-only `/source` mount and each default run receives an isolated candidate directory. Extra harness options,
including `--step-limit`, `--max-tokens`, `--context-window`, and
`--no-adaptive-effort`, are passed to the existing `mimo_harness.py` CLI. The
wrapper adds no agent loop, approval authority, or host Node/Python execution;
the existing candidate, receipt, and independent verification boundaries remain
unchanged.


## Public MiMoCode recovery after Compact transport failure (2026-12-16)

The fixed-identity validation Run against source `12fc1bb6e76f359a0ac750f0569174caa85fe662` reached the existing Context admission boundary and then exposed a 503 from the model-generated Compact request after 600 seconds. The receipt recorded 6 successful tool-turn calls, 59,206 input tokens, 818 output tokens, and no candidate patch; the failure is `UPSTREAM_UNAVAILABLE` during Compact, not a source or candidate-quality result.

To reuse a completed public function instead of extending the custom loop, the Harness now calls MiMoCode `build_local_compacted_history` at the existing recovery boundary. The projection preserves leading system instructions and bounded recent user decisions, installs an explicit no-summary marker, retains exact native observations in the existing archive, and re-admits the projected history before any model summarizer is attempted. The same projection is used by the adaptive preemptive-compaction path, so it cannot bypass the recovery change. If the projection itself cannot be admitted, the prior public model-summary fallback remains available and failure remains fail-closed.

The updated Docker regression is 74/74 PASS, including the non-generative recovery test. This is a context-recovery and time-saving improvement, not a claim that MiMo is individually complete; a fixed-image real Run must still verify autonomous continuation, candidate quality, total time, and the remaining 14-capability conditions.


## Fixed-image recovery comparison (2026-12-16)

The legacy fixed-image Run was allowed to terminate without interruption. It used source `12fc1bb6e76f359a0ac750f0569174caa85fe662`, reached `LimitsExceeded` after 16 steps and 17 model calls, consumed 166,250 input and 5,888 output tokens, and ran for 4,119.802 seconds. Its candidate patch was empty. Three model-generated Compact requests failed with `UPSTREAM_UNAVAILABLE` after about 600 seconds each; the receipt also shows three successful non-generative `MiMoCode.build_local_compacted_history` recoveries. This is preserved as the baseline failure, not a completion result.

A single same-task validation then ran with the fixed image containing the local public-component recovery. It also ended at the 16-step limit, but without a Compact 503: 16 model calls, 150,265 input and 1,413 output tokens, two automatic compactions, and 620.985 seconds wall time. The candidate remained empty. This demonstrates that the transport failure boundary was removed for this run and that input/output volume fell, but it does not demonstrate autonomous completion or code-quality improvement. TTFT, prefill, and decode remain UNKNOWN because the local Gate contract exposes no phase timings. The next improvement must address useful-work density and completion/step budgeting, reusing this receipt rather than replaying the same task.


## Fixed public Skill bodies in the MiMo capability catalog (2026-12-16)

The on-demand `skill_search`/`skill_load` path now directly includes five MIT-licensed Superpowers Skill bodies from fixed revision `522986dabe61efd8bee711a6ffe30df679cf6195`: systematic-debugging, test-driven-development, verification-before-completion, writing-plans, and brainstorming. They are vendored as source assets under `runtime/vendor/skills`, copied into the Docker image at `/app/public-skills`, and exposed through the existing catalog without adding a loop, state owner, or always-injected prompt. Public entries override only same-name built-in guidance; workspace skills remain bounded and unchanged.

The catalog keeps the fixed public provenance for search and computes a content hash on load for paging/integrity. Docker regression passed 75/75, and an image-level search/load check confirmed the real public systematic-debugging body is returned. This improves the available reasoning support but is not evidence of MiMo practical completion; use remains on-demand and must be measured in a later fixed-identity run.


## Capability selection contract (2026-12-16)

The fixed Superpowers Skill bodies and the existing `skill_search`/`skill_load`, `repo_map`, and `lsp_lookup` tools remain on-demand capabilities. Before this change they were registered in the pinned MiMoCode tool registry and recorded in the receipt, but the public MiMoCode system template still described only its native tool list. The model therefore had no reliable model-visible contract for selecting the harness-added capabilities, which could leave a practical run at an empty candidate without proving that the available reasoning support had been considered.

The harness now derives a short capability-selection suffix from the pinned MiMoCode system template and the existing catalog metadata, then passes it through the public `MimocodeAgent` configuration hook. Skill bodies are not injected; only names/descriptions are shown, and `skill_load` remains revision-bound and paged. Repository analysis remains read-only and LSP-unavailable remains UNKNOWN. The native MiMoCode loop, RunAuthority boundary, workspace isolation, candidate-only output, and existing compaction/archive behavior are unchanged.

Rejected alternatives: always injecting all Skill bodies (unnecessary context cost), adding a second planner/loop (duplicate state ownership), and replacing the pinned public agent (larger scope and loss of established behavior). Focused Docker evidence after the change is `76/76` MiMo Harness/RepoMap/LSP/Capability tests and `107/107` AI Core Gate tests. This proves contract wiring and regression safety, not MiMo practical completion; a new model run is required only to measure selection/completion effect. Rollback is the prior harness image/commit because the change is isolated to prompt construction.


## Completion fence for a successful terminal tool turn (2026-12-16)

The fixed-identity capability-selection run produced a verified two-file candidate, but the pinned public `mimoagent` loop reached `LimitsExceeded` immediately after the final successful test/syntax-check tool turn. Its next query would have been the normal public loop's final Idle response; no model-quality failure or missing candidate caused the status.

The harness now uses a bounded completion fence inside the existing native loop. When adaptive execution is enabled and the hard adaptive boundary has been reached, it grants exactly one additional model turn only if the latest tool round has successful tools, no failed tools, and the message trajectory ends with a pending assistant tool-call round followed by tool results. The fence is recorded as `completion_fence_pending_tool_turn` and `completion_fence_granted` in the existing capability profile. It does not extend failed turns, idle turns, format errors, transport errors, or arbitrary work, and it does not add a second loop or state owner.

Rejected alternatives: unconditional step-limit expansion, candidate auto-promotion, regenerating the candidate, adding a separate judge/agent loop, or treating `LimitsExceeded` as acceptance. The existing candidate-only receipt, independent Docker verification, approval boundary, and RunAuthority ownership remain unchanged.

Verification: Docker build `ai-core-mimo-harness:completion-fence`; `tests.test_mimo_harness` 52/52 PASS and all `test_mimo*.py` 77/77 PASS. A changed-image real model measurement is required to establish whether the fence converts the observed completed candidate into normal Idle termination; all practical and formal acceptance remains UNKNOWN until that evidence exists. Rollback is the prior AI Core commit/image; no DebugAI product source or live runtime was changed.


## Public MiMoCode wrap-up guidance (2026-12-16)

The Harness now enables the pinned public `MimocodeAgent` wrap-up hint at 90 percent of the configured request budget and passes the fixed 16K context window through its existing `wrap_up_hint_context_window` setting. This is the public agent's own context-pressure guidance; it adds a short user turn only when the last request consumed the configured fraction and does not create a second completion loop, inspect candidate content, or auto-promote a patch.

The setting is recorded as `capability_profile.public_wrap_up`. It is intended to reduce low-value post-verification turns while preserving needed reasoning and native compaction. The existing completion fence, checkpoint, candidate, independent Docker verification, and approval boundaries remain unchanged. Deterministic Docker regression is required; practical quality and wall-time effect remain UNKNOWN until a changed-image run measures them. Rollback is the prior AI Core image/commit.


## Stable-candidate completion guidance (2026-12-16)

The Harness now reuses the existing non-mutating candidate checkpoints to detect a narrow, observable completion signal: two consecutive checkpoints with the same non-empty patch hash, successful tool progress, and no failed tool calls. On the first such signal it adds one bounded user guidance turn asking MiMo to summarize if the requested change and verification are complete, or perform only a necessary correction. The event and patch hash are recorded in the existing adaptive receipt. This does not promote a candidate, skip independent verification, apply a patch, or create a second loop/state owner; the model still decides whether the work is complete.

The condition is intentionally narrower than a generic no-progress detector. It avoids nudging after failed or empty tool turns and is emitted at most once per run. A second loop, unconditional step increase, automatic acceptance, and candidate-content heuristics were rejected because they would duplicate control or risk converting a stable intermediate result into a final result without review. Rollback is the prior image/commit, and the change is protected by the Docker Harness and related regression suites. The changed-image practical effect on Idle completion, quality, wall time, and token use remains UNKNOWN until a distinct fixed-identity run measures it; existing capability and multi-file evidence is not reclassified.

## Direct MiMoCode Skill search and content adoption (2026-12-16)

The capability catalog now reuses the fixed MiMo Code `044040f973cdcfbc0dc56ca89e68e1930e305ddc` search behavior: exact ID/name/alias precedence, the public BM25 constants (`k1=1.5`, length normalization `0.75`, IDF smoothing `0.5`), coverage fusion (`0.55`/`0.35`), four-decimal scores, and a maximum of three results. An alias collision in the local metadata was resolved by assigning `root cause` to `root-cause-analysis`, preserving the public exact-match rule without changing the search algorithm.

`skill_load` remains on-demand, revision-bound, and paged. In addition to the existing raw content and integrity metadata, file-backed skills now expose at most ten resolved related files, matching MiMo Code `skill-content.ts`'s sampled file-list behavior without injecting those files or wrapping/replacing the existing body. The list is workspace/public-root confined and empty for built-in bodies. This is a direct public capability adoption, not a second loop or state owner.

Verification: the fixed Aider image with this change was rebuilt as `ai-core-mimo-harness:public-skill-search-v1`; capability tests passed `7/7` and the complete `test_mimo*.py` Docker suite passed `79/79`. The effect on real-model skill selection, completion, quality, and wall time remains UNKNOWN until a distinct fixed-identity practical run; no practical run was repeated for this deterministic integration. Rollback is the prior AI Core commit/image.

## Direct public development-knowledge adoption (2026-12-17)

The existing on-demand capability catalog now exposes the fixed Superpowers reference `writing-good-tests.md` from revision `522986dabe61efd8bee711a6ffe30df679cf6195`. It is not injected with the parent TDD Skill; after selecting `test-driven-development`, the existing revision-bound `skill_load` result exposes the related absolute file and the authorized native read path can retrieve it.

The catalog also adds a thin connector Skill, `specification-first`, whose related file is the unmodified GitHub Spec Kit template `templates/spec-template.md` at fixed revision `425e9b14`. The connector keeps the template out of the default prompt and makes the full public source available only after selection and read. This reuses public knowledge without adding a second state owner, approval ledger, or agent loop.

Verification: the fixed image `ai-core-mimo-harness:public-knowledge-v2` passed `9/9` capability tests and `81/81` complete `test_mimo*.py` Docker tests. The public Spec Kit template was fetched with blob SHA `ceb28776215a098e977650ac090c785dcbf53651`; its MIT license is preserved as `runtime/vendor/spec-kit-LICENSE` and copied into the image. Real-model selection frequency, completion quality, and wall-time effect remain UNKNOWN; no repeated practical Run was used for this deterministic knowledge integration. Rollback is the prior image/commit.

## Direct MiMoCode budgeted-read component adoption (2026-12-17)

The next context-selection unit reuses the fixed MiMo Code `session/budgeted-read.ts` behavior from `044040f973cdcfbc0dc56ca89e68e1930e305ddc`: the public four-characters-per-token estimate, bounded file read, and section-aware projection that keeps headings and referenced-file index lines before truncating section bodies. It is exposed as `read_budgeted` through the existing pinned `mimoagent` registry, so MiMo can choose a budgeted structural read for large specifications or design documents while native `read` remains available for exact line/range inspection.

The adapter is read-only, workspace-confined, revision-independent for source files, and returns an explicit truncation/total-token envelope. The approximate four-character-per-token bound applies to the projected text including its inline truncation hint, not to the JSON envelope or native tokenizer. If even the structure exceeds this bound, the output is explicitly partial. Every truncated result supplies native `read` arguments with a 1-based LF-delimited line offset (safe overlap for a plain prefix with LF/CRLF, line 1 for noncontiguous section projection or any bare CR). The original source remains unchanged; native read retrieves bounded source ranges subject to its own per-line/byte limits and truncation notices, not necessarily a complete very long line. The tool advertises its existing enforced budget ceiling of 2048, rather than an unsupported 16384. It does not replace native `read`, inject document bodies into every prompt, create a second loop, or alter the existing evidence archive. The public TypeScript implementation is not copied as a service; only its bounded pure projection logic is adapted to the Python Tool contract. MCP deferred-tool search was not adopted here because this AI Core image has no compatible internal MCP catalog/dispatcher, and adding one would duplicate the native registry without a real approved backend.

Verification must include direct helper cases, registered-tool schema/contract cases, and the complete Docker `test_mimo*.py` suite. Real-model selection frequency, wire-token reduction, KV/prefix reuse, completion quality, and wall-time effect remain UNKNOWN until a new fixed-identity practical Run; existing Runs are not replayed for this deterministic connection. Rollback is the prior AI Core commit/image.

## Direct MiMoCode loop-streak recovery component adoption (2026-12-17)

The adaptive path now adopts the useful boundary of MiMo Code `session/prompt/loop-streak.ts` at fixed revision `044040f973cdcfbc0dc56ca89e68e1930e305ddc`. Because the pinned Python agent exposes OpenAI-compatible messages rather than MiMo Code's typed `MessageV2` reasoning parts, the adapter uses only stable assistant tool-call names and arguments. After three identical recent tool-call signatures, it emits at most one existing-loop user hint when the latest turn failed or produced no new observation; it never deletes history, replays a tool, promotes a candidate, or creates another loop.

This is an adaptive failure-avoidance connection, not a completion claim. Successful repeated reads with changed ranges are not a streak, and successful new observations do not trigger the hint. The event is recorded in the existing adaptive receipt for later quality/time comparison. Public full-message crop/persistence was not adopted because it would require MiMo Code's typed session store and would duplicate RunAuthority; exact observations remain under the existing reversible archive/compaction path.

Verification covers signature stability, three-call admission, changed-argument rejection, one-shot behavior, and Docker full regression. Real-model reduction in repeated calls, completion quality, wall time, and KV/prefix reuse remain UNKNOWN until a new fixed-identity practical Run; existing Runs are not replayed for this deterministic connection. Rollback is the prior AI Core commit/image.

## Direct MiMoCode effort-level policy adoption (2026-12-17)

The initial adaptive budget selector now reuses the fixed MiMo Code `provider/transform.ts:effortOptions` level model at revision `044040f973cdcfbc0dc56ca89e68e1930e305ddc`. The local llama.cpp/Gate path does not advertise a provider-specific reasoning field, so the adapter intentionally does not send `reasoning_effort` or invent a hidden thinking parameter. It maps low/medium/high effort only to the controls that are real in this runtime: the pinned native loop's initial step limit and the OpenAI-compatible `max_tokens` request field. Later increases still require observed native progress or a complete length-ended tool turn.

This replaces the duplicated task-shape policy in `mimo_harness.py` with the public-asset adapter in `runtime/mimo_public_inference.py`, records the selected level and the unsupported-field decision in the existing receipt, and keeps the model's task and required thinking intact. Rejected alternatives were sending an unrecognized reasoning field, treating a larger fixed budget as adaptive reasoning, or adding a second judge/planner. Docker regression must cover both the pure policy and the existing harness/Gate contracts. Real-model effort selection, quality, completion, wall-time, and token effects remain UNKNOWN until a distinct fixed-identity practical run; existing runs are not replayed for this deterministic connection. Rollback is the previous AI Core commit/image.

## Direct Superpowers failure-recovery guidance (2026-12-17)

The existing native tool-outcome tracker now connects one new, distinct failed execution per run to the fixed Superpowers `systematic-debugging` Skill at revision `522986dabe61efd8bee711a6ffe30df679cf6195`. The same MiMoCode loop receives one bounded user cue to diagnose the actual failure, select the smallest changed inspection/edit/test action, and preserve UNKNOWN; it may choose the existing on-demand `skill_search`/`skill_load` path when the root cause is unclear. Repeated failures, blocked calls, and duplicate observations do not emit another cue.

This uses the public Skill as reasoning support rather than embedding its body or creating a second agent. It does not retry a tool, auto-edit source, promote a candidate, or extend the step limit by itself; the existing progress gate and independent verification remain authoritative. Docker regression must cover the pure guidance contract and existing native loop contracts. Real-model self-correction, tool-choice, completion, quality, wall-time, and token effects remain UNKNOWN until a distinct fixed-identity practical run.

Verification for this change used the fixed isolated image `ai-core-mimo-harness:failure-guidance-v1` (`sha256:13291e7c2aaf060d6180ffbbe4bc92efaf1bea19ebc1cec215a7a5b890cd2dcc`). The complete MiMo Harness/Capability/RepoMap/LSP suite passed `94/94` with the existing Compose `HOME=/tmp` and XDG writable tmpfs contract, and the unchanged AI Core Model Gate module passed `107/107`. Host and image SHA-256 readback matched for `runtime/mimo_public_inference.py` (`93f485a54cf622147bd4c24c7d58d51f518dde7f6272e484a663154171012f2e`) and `runtime/mimo_harness.py` (`7e2886c18f0c623d51e833d6408dc043b8dcecdaa567a43b7c824345c4c4ab77`). No live container or existing model Run was restarted. The practical effect on MiMo self-correction, quality, completion, wall time, and token use remains UNKNOWN until a new fixed-identity practical run; deterministic regression is not individual-AI acceptance.

## Direct Superpowers verification-before-completion guidance (2026-12-17)

The existing stable-candidate completion nudge now reuses the pinned public `verification-before-completion` Skill at the same Superpowers revision. When the existing checkpoint logic observes the same non-empty candidate across consecutive successful tool checkpoints, the same native loop receives one bounded cue to verify the requested behavior or preserve UNKNOWN; it never regenerates, accepts, applies, or reviews the candidate automatically. This replaces the previous local wording with a public reasoning component without adding a loop or state owner.

Verification used `ai-core-mimo-harness:verification-guidance-v1` (`sha256:45510916d69aeb534b79dd19453465c7f90fb7f43af6c6721b2b365cf848dc44`) and passed `95/95` for the complete MiMo Harness/Capability/RepoMap/LSP suite. Host/image readback matched for `runtime/mimo_public_inference.py` (`ca36f6414257f6421cec2eb9593c801d94e9626c2fdcbc5996950647e4c27d65`) and `runtime/mimo_harness.py` (`d5245fecda79b8ea8f79e3ac90eb71eb77157f5f428c962933c53f07f7645d58`). The AI Core Model Gate remains a separate unchanged contract previously verified at `107/107`; no live container or existing Run was restarted. Practical effects on self-verification, quality, completion, wall time, and token use remain UNKNOWN until a distinct fixed-identity Run.

## Direct Aider RepoMap component adoption (2026-12-16)

The repository-analysis path now directly installs and invokes the pinned Aider source at `5dc9490b`. `runtime/mimo_repository.py` uses Aider `RepoMap.get_tags` (which calls the public `get_tags_raw` Tree-sitter query path) and `get_ranked_tags` for definition extraction and repository prioritization, then adapts those tags into the existing bounded JSON contract and retains the existing local-import/LSP impact evidence. The full Aider application is not started and no second agent loop is introduced.

The image pins the public parser/ranking dependencies (`grep-ast==0.9.0`, `tree-sitter==0.25.2`, `tree-sitter-language-pack==0.13.0`, `networkx==3.4.2`, `scipy==1.17.1`, and `diskcache==5.6.3`). `RepoMap.__new__` plus an in-memory cache prevents Aider's default `.aider.tags.cache.v*` write in the read-only mounted workspace. If the public component is unavailable, the prior bounded parser remains an explicit fallback; the receipt's `aider_basis` reports which path ran.

Rejected alternatives: adding more regular expressions to emulate Aider, importing the full Aider interactive application, or allowing its workspace cache to write. The adapter does not treat Aider ranking as semantic call-graph truth; existing LSP/source verification remains authoritative. Docker evidence after this change is 17/17 RepoMap/LSP tests and 78/78 `test_mimo*.py` tests. The changed-image effect on MiMo task selection, completion rate, and wall time remains UNKNOWN until a fixed-identity practical run; no acceptance or candidate promotion follows from these deterministic tests. Rollback is the prior AI Core image/commit.

## Direct llama.cpp prefix-cache, Thinking, and phase-metrics adoption (2026-12-17)

The MiMo request adapter now uses the existing llama.cpp server contract directly: `cache_prompt=true` enables prefix reuse, `timings_per_token=true` requests provider-reported prompt/decode timings, and the MiMo chat template receives explicit `chat_template_kwargs.enable_thinking=true`. These controls are sent through the existing pinned `mimoagent` OpenAI-compatible client and the existing AI Core Gate; no second inference loop, cache owner, or context state machine is introduced. The Gate already forwards the additive response fields without rewriting them.

The adapter retains llama.cpp's numeric `timings` extension from the final SSE chunk, records `cache_n`, prompt/predicted counts and durations in the existing request receipt, and aggregates only provider-reported prefill/decode values. TTFT remains `UNKNOWN` because b11151 does not expose it in this response contract. Non-streaming public compaction requests are explicitly reset to avoid attributing a previous stream's timing to a compaction request. Hidden reasoning is not persisted.

The fixed live b11151 backend accepted the exact request at `/v1/chat/completions/input_tokens` without generation. A two-request read-only runtime probe then returned `cache_n=0` and `prompt_ms=2511.94` on the cold prefix, followed by `cache_n=10`, `prompt_n=4`, and `prompt_ms=310.447` on the identical warm prefix. This is direct runtime evidence that the controls are active; it is not a quality or full practical-completion claim. The first changed Harness image passed `tests.test_mimo_harness` 56/56 and the existing Model Gate suite passed 107/107. Remaining quality, long-run completion, total wall-time and CPU/quantization comparisons require a distinct fixed-identity practical run and must not be inferred from this short probe. Rollback is the prior Harness image/commit.

Accepted alternative: a thin adapter around the pinned public stream collector that preserves its indexed tool-call and terminal validation while retaining provider timing metadata. Rejected alternatives: a new cache manager, slot-save/restore state owner, inferred phase timing from wall time, or a provider-specific `reasoning_effort` field unsupported by the local Gate contract. Design traceability remains AI Core model-boundary performance/context optimization; DebugAI/Lord orchestration ownership is unchanged.

## Selective initial public tool-schema delivery (2026-12-17)

The Harness now defers the pinned public `mimoagent` `task` tool schema unless the user request explicitly asks for delegation, subagents, or parallel work. The core read/write/edit/search tools, the existing Compact tool, and the five on-demand capability tools remain available in the ordinary development profile; Skill bodies remain load-on-demand. When delegation is requested, the public `task` schema is restored unchanged. This is context allocation, not capability removal, and the native single Agent Loop remains the only state owner.

The change addresses measured initial prompt cost: the pinned core Tool definitions were 17,988 characters and the full capability set 22,484 characters before chat-template tokenization. A fixed short real run recorded 8,242 admitted input tokens and 355.208 seconds provider prefill, so paying for delegation schema on every single-agent request was not justified. The selected tool set and reason are recorded in the existing capability profile. Verification must compare the ordinary and explicit-delegation profiles for prompt tokens, prefill, completion quality, and total wall time; no result is inferred from schema size alone. Rollback is the prior Harness commit/image.

The changed-condition read-only real run used the same fixed MiMo Q4_K_M backend, 16K context, source revision `2955d7280cef416cc3604f9f5e1565a35a813497`, one step, and an output cap of 64. The Gate admitted 6,521 input tokens (1,721 fewer, 20.9% below the full-schema 8,242-token control) and reported 251.722 seconds prefill at 25.91 token/s versus 355.209 seconds at 23.20 token/s for the control. Decode was 7.551 seconds at 8.34 token/s. It ended `LimitsExceeded` at the deliberate one-step/output cap and produced a zero-byte candidate, so it is performance/context evidence only, not a practical-quality or completion result. `cache_n=0` is expected for this first changed prefix; the earlier direct two-request probe established warm-prefix cache reuse separately. No live model container was restarted or mutated.

## Bounded recovery for incomplete length-ended model turns (2026-12-17)

The changed-condition practical fixture exposed a distinct execution gap: after three successful tool turns, the model reached `MIMO_STREAM_LENGTH_EXHAUSTED` at the requested 768-token output budget while no tool call had been dispatched and the candidate remained empty. The existing adaptive budget growth only ran after a structurally complete length-ended tool call, so it could not help an incomplete stream.

The harness now reuses the existing `_next_adaptive_output_budget` policy at this model boundary. For one non-compaction turn only, when the public stream validator reports `MIMO_STREAM_LENGTH_EXHAUSTED`, the Gate first admits the larger budget and the same Native Agent Loop retries the unchanged message without executing a partial tool call. The retry is bounded, correlation-linked, and recorded as an adaptive output-budget event; if admission fails or the second attempt exhausts, the original failure remains fail-closed. No partial tool arguments, candidate, or hidden reasoning are persisted, and no second Agent Loop or automatic retry policy is introduced.

This is an adaptive response to observed generation exhaustion, not a fixed max-token increase or a Skill/Nudge. Focused Docker regression remains 98/98 after the implementation. A new real practical run is required to measure recovery quality and completion; the prior failed run is retained as the triggering evidence and is not rewritten.

The changed-condition practical run used the same preserved PriorityQueue fixture with adaptive effort enabled. It reached the eight-step bound with `LimitsExceeded`, 8 model calls, 69,690 input tokens (67,576 cache reads), 3,102 output tokens, and 477.117 seconds wall time. The native output budgets progressed 1,152 -> 2,304 -> 4,096; provider timings reported 96.070 seconds prefill and 377.441 seconds decode. MiMo produced a 3,917-byte source/test candidate, but it did not reach independent verification or final completion, so this is evidence of deeper reasoning and candidate production, not acceptance. The candidate remains un-applied and its quality is not promoted by the receipt. No `MIMO_STREAM_LENGTH_EXHAUSTED` recovery event occurred in this run; the new path remains covered by the focused contract suite and awaits a naturally length-ended real turn.

## Public investigation-tool runtime dependency (2026-12-17)

The preserved candidate-continuation receipts exposed an execution-environment defect separate from candidate quality: the pinned public `mimoagent` investigation path attempted to use `rg`, found no system `ripgrep`, and rejected its downloaded fallback as non-runnable. The Harness image now installs the mature Debian `ripgrep` executable alongside the existing Git/Node/npm tools. This changes no Native Loop, Tool schema, authorization, workspace, or candidate policy; it makes the already-registered public search capability executable inside the Docker boundary. Verification requires an image-level `rg --version`, the existing 98-test MiMo regression, and a changed-condition candidate continuation; the latter remains UNKNOWN until a new Run. Rollback is the prior Harness image/Dockerfile.

## Direct Aider post-edit test feedback component (2026-12-17)

The Harness now adopts the narrow behavior of the pinned Aider `5dc9490b`
`base_coder.auto_test` and `commands.cmd_test` components. After the native
MiMo loop completes a tool turn containing one or more successful `edit` or
`write` calls, the existing authorized `BashTool` runs one declared repository
test command and attaches a bounded PASS/FAIL observation to the last edit
result. A failing result therefore returns the exit code and bounded test
output to the same pinned `mimoagent` loop for local correction, while a
passing result contributes only a compact receipt marker. The test runs once
per completed edit turn, not once per file operation.

The adapter does not start Aider, add an Agent Loop, execute arbitrary
`package.json` script text, apply a candidate, or weaken independent Sandbox
verification. It selects `npm test` only when the task requests a repository
test and the workspace declares a non-empty `scripts.test`; a focused task
must provide an explicit bounded command (for example ``node --test
test/foo.cjs``) rather than silently expanding to the repository-wide suite.
An explicitly configured command is accepted only from the bounded `npm test`,
`npm run test:<name>` (only when that exact script is declared), `pytest`,
`python -m pytest`, `node --test`, `go test ./...`, or `cargo test` families
with shell composition characters rejected. Task text and environment values
select candidates but do not authorize undeclared npm scripts. Execution
remains inside the existing `/workspace`
LocalEnvironment and the existing observation archive/authorization boundary.
Raw test output is model-visible only on failure; receipts retain status,
return code, duration, digest, and byte count rather than raw output.

When a declared test fails, the model-visible failure projection reuses
MiMoCode's pinned `bound_output` head/tail rule with an 8,192-byte ceiling.
The native Bash observation archive still retains the exact decoded output and
the receipt records both the original digest/size and the projected size. This
prevents a verbose test log from consuming the next reasoning turn while
preserving a deterministic path to the original evidence; it does not rerun,
hide, or convert an incomplete test result into PASS.

This directly addresses the preserved PriorityQueue continuation evidence:
three long correction Runs produced candidates but never returned a native
test observation, so MiMo could not repair the import/export and single-item
heap defects in the same practical turn. The prior candidate remains
unapplied; this change improves the feedback path and does not make that
candidate accepted. Docker verification must cover the bounded command
selection, edit-observation preservation, complete `test_mimo*.py` regression,
and unchanged Model Gate regression. Real completion, quality, wall-time, and
token effects remain UNKNOWN until a new fixed-source Run uses the rebuilt
image.

### Aider source-level reuse boundary

The pinned Aider source was compared directly at `5dc9490b`. `base_coder.py`
implements the reusable sequencing rule: after one edit batch,
`auto_test` calls `commands.cmd_test(test_cmd)` once, and only a failing result
is assigned to `reflected_message`. `commands.py` delegates `cmd_test` to
`cmd_run`, which invokes Aider's `run_cmd` and formats non-zero output.

The full `Commands`/`Coder` objects are not imported into this Harness. The
image installs the pinned Aider source without its optional dependency graph,
and importing the full coder requires Aider-owned model, IO, editor and state
objects. More importantly, calling Aider's `run_cmd` directly would bypass the
existing authorized `BashTool`/`LocalEnvironment` boundary and its observation
archive. That would be a second execution contract, not a time-saving reuse.
Therefore the Harness reuses the Aider behavior at the smallest safe seam: one
test after one successful native edit turn, bounded command selection, and
failure feedback attached to the existing native observation. The Aider
`reflected_message` field is not copied into a second retry/state machine; the
same pinned MiMo loop receives the returned failure observation. This is an
explicit adapter decision, not a claim that the custom code is Aider's direct
 runtime implementation.

## Receipt credential redaction (2026-12-17)

The receipt boundary now recursively redacts the authenticated Gate key from
visible message content and nested tool arguments before persistence. Hidden
reasoning remains excluded, and the existing native observation archive keeps
its own redaction path. This is a safety-preserving persistence correction; it
does not add a trajectory store or a second agent loop.

## Docker verification after stream timing evidence (2026-12-17)

The rebuilt Docker component `ai-core-mimo-harness:ttft-v1` passed 104/104
MiMo Harness tests and 107/107 Model Gate tests, plus Python compilation and
the container Node/Python/ripgrep checks. Its manifest digest is
`sha256:7fbd095f16358f4a38b49b09931fd82d4f0856d9eca1b1d6b482528e5b6be527`.
The first attempt without the Compose temporary `HOME`/`XDG_CONFIG_HOME`
bindings was rejected by the read-only filesystem; the corrected run used the
same Docker-only temporary configuration boundary as Compose. No live model or
container was restarted, and no practical MiMo acceptance is inferred from
these source/container tests.

## Bounded failure projection verification (2026-12-17)

Commit `efd9f388c` connects the failure projection to MiMoCode's pinned
`bound_output` implementation. A deterministic Docker test with a 20,000-byte
failure retained the first and last diagnostic lines, reduced the model-visible
projection to at most 8,192 bytes, and preserved the SHA-256 and original byte
count in the post-edit receipt. The rebuilt image is
`ai-core-mimo-harness:aider-post-edit-v4`
(`sha256:8a080447313d5410c64c576141550005da18c869ac814394ab5991bed1a82aa9`).
Docker-only verification passed 102/102 MiMo tests, 107/107 Model Gate tests,
Python compilation with a writable `/tmp` pycache, and Node 20.19.2, Python
3.12.14, and ripgrep 14.1.1 availability. Compose profile expansion also
passed with a non-secret validation placeholder; no model, container, or live
runtime was restarted. This is a context/feedback improvement, not proof of
MiMo practical completion or candidate acceptance.

## Receipt credential redaction verification (2026-12-17)

The current source change adds recursive masking of the authenticated Gate key from
receipt-visible message content and nested tool arguments while retaining the
existing hidden-reasoning filter. The receipt contract test verifies that the
credential is absent from serialized output. Docker-only verification of the
changed image passed 103/103 MiMo tests, 107/107 Model Gate tests, Python
compilation, and the container Node/Python/ripgrep checks. The image manifest
is `sha256:dc77c4e9bf46294d5e4a86cd702a26ffba61607258d8cf51151d24e5997aefcc`.
No live model or container was restarted; this is a persistence safety result,
not a MiMo capability or practical-completion result.

## Stream TTFT evidence (2026-12-17)

The Harness now records `ttft_ms` for each streaming model request at the
client boundary, from stream creation until the first non-empty content,
thinking, signature, or tool-call delta. Empty role/usage chunks do not count.
llama.cpp `timings_per_token` remains the source for prompt/prefill and decode
measurements; its response does not provide TTFT, so the receipt labels this
field as `harness_first_meaningful_stream_event` rather than inferring it from
wall time. Non-streaming compaction requests remain `UNKNOWN`. This is an
additive measurement only: it does not change the pinned mimoagent loop,
retry policy, cache settings, or candidate acceptance.

## Read-only Docker defaults (2026-12-17)

`Dockerfile.mimo-harness` now sets `HOME=/tmp`, `XDG_CONFIG_HOME=/tmp/config`,
and `XDG_CACHE_HOME=/tmp/cache` in the image. This keeps mimoagent and Aider
configuration writes inside the Compose-provided temporary filesystem even when
the image is invoked directly; the source remains read-only and candidate
output remains on the explicitly mounted candidate volume. With
`ai-core-mimo-harness:ttft-v3` (manifest
`sha256:43c4893351b3fffdb73ec4d21322306f5436284809157153752457e8c222f88a`),
the Docker-only verification passed 104/104 MiMo Harness tests and 107/107
Model Gate tests without caller-provided HOME/XDG overrides, plus Python
compilation and Node 20.19.2, Python 3.12.14, and ripgrep 14.1.1 checks.
This verifies the container boundary only; it does not imply live model
acceptance or candidate promotion.

## Prefix-cache capacity for maximum CPU prefill reuse (2026-12-17)

The live MiMo process already used the measured 16,384 context, 5 threads, and CPUs 0-4. Its llama.cpp prompt cache did not. Ten runtime warnings recorded eviction of entries from 460 MiB to 1,588 MiB because `--cache-ram 2048` cannot retain the previous tool-schema prefix while storing the next one. That forces the cold prefill path the design measured at roughly 250 seconds for a 6,500-token prompt. The resident model was 6.07 GiB inside the 9 GiB container cap, so two cache entries did not fit there. The parent cgroup remained at 15.5 GiB of its 36 GiB maximum.

The Gate admits a backend only when its memory limit matches the declared 9,216 MiB contract, so raising that limit returns `BACKEND_MEMORY_LIMIT_MISMATCH` and is not available. Inside that contract the resident f16 model already used about 6.6 GiB, leaving too little room for two f16 prompt-cache copies. The active command in `/tmp/ai-core-cpu8-runtime/mimo-transition-compose.full6.yml` keeps 16,384 context, 5 threads, CPUs 0-4, `--cache-ram 2048`, and the 9,216 MiB limit, and sets llama.cpp `--cache-type-k q8_0 --cache-type-v q8_0`. Health is checked on the Unix socket. Other models are unchanged. This is not a 262,144-context claim.

Measured on the recreated container after the Gate accepted it: a 5,054-token prompt took 202.1 seconds with `cache_n` 0 (about 25 tokens/second, the same cold-prefill rate already measured). The identical second request reused 5,050 tokens, processed 4 new tokens in 353 ms, and returned in 0.74 seconds. Resident memory was 3.62 GiB of 9 GiB and the container healthcheck was healthy. No new prompt-cache eviction was recorded for that pair. The first request still pays the full CPU prefill; later turns with the same prefix do not.

## Model Gate credential is not a webhook gateway key (2026-12-17)

The MiMo harness authenticates to the existing per-model OpenAI-compatible Model
Gate with `AI_CORE_API_KEY` (Bearer, minimum length 16). That variable is
owned by the ai-core runtime and is distinct from webhook gateway credentials
such as `INTERNAL_EVENT_API_TOKEN`, `ADMIN_TOKEN`, inbound webhook secrets,
`WEBHOOK_GATEWAY_INTERNAL_TOKEN`, and `MANAGED_CONFIG_API_TOKEN`. Sending a
webhook gateway token to the Gate is rejected; it is not a substitute for the
Model Gate key.

When the shell wrapper runs without `AI_CORE_API_KEY` already exported, the
harness resolves the key from the environment, optional `MIMO_ENV_FILE`, or the
existing `/home/admin1/projects/ai-core/.env` source when present. Only
`AI_CORE_API_KEY` is read from those files; webhook env files are not passed
implicitly. This loading path does not restart containers, change Gate
admission, or by itself qualify practical MiMo completion.

## Public Aider reference mapping (2026-12-17)

The pinned Aider RepoMap `get_tags()` reference tags (`kind: ref`) are now
retained as `aider_references` on the bounded `repo_map` result, alongside the
existing definition symbols and ranked paths. This is the public Tree-sitter
identifier reference mapping from the same read-only `RepoMap.__new__` adapter;
the separate typed `symbol_references` call-candidate contract is unchanged.
`grep-ast` already maps `.js` and `.ts`, but not `.cjs` or `.cts`; those files
are parsed by the same public JavaScript/TypeScript parser through that
existing extension map, without a second grammar.
This mapping seam does not, by itself, qualify practical MiMo completion or
candidate acceptance.

## Unchanged-candidate cause and failure selection (2026-12-17)

Receipt file SHA-256
`7e4896f89a79081a3be2a9887723a7f5243b78efa6726b66a1d1d422e11dada7`
finished `LimitsExceeded` after 13 steps, 13 model calls, 2 compactions,
118036 input tokens, 6191 output tokens, and 101926 cache-read tokens.
All 13 checkpoint patch SHA-256 values are
`56d74c0f2159af67d11099af814a76a8a5d970af66e99c0b100c6b15f773c18d`
(4015 bytes). The diff did not change because the surviving tool calls are
two `bash` calls. `edit`, `write`, `skill_search`, `skill_load`, and
`repo_map` were available and were not called. The model read
`/workspace/test/priority.test.cjs` and `/workspace/src/priority-queue.cjs`.
The only archived bash result is return code 1. `post_edit_validation`
stayed disabled, so the repository test was not the executed command.
Output budget moved 1152 → 2304 after a length-ended turn with no dispatched
tool call, then 2304 → 4096 after the failed tool observation. The following
complete turns spent that budget on text, including 1016 and 2352 output
tokens. Prefix reuse worked and is not the cause. Compaction left the
original failure in the user message.

Raising the step or token cap, adding another completion sentence, or adding
another recovery path does not create the missing `edit` call. Failure text
such as "failing assertion" previously ranked
`verification-before-completion` first, because "failing" did not match the
public "failure" term and `AssertionError` was one opaque token. Selection
now stems those failure forms together, splits camel-case identifiers, and
uses the existing `assertion` alias on `root-cause-analysis`. A failure query
returns `root-cause-analysis` first and keeps `systematic-debugging` in the
bounded results. This selection change does not by itself qualify the
unchanged candidate or practical completion.

## Outer timeout and public request headroom (2026-12-17)

The Phase B runner's external wall contract is `timeout --signal=TERM
--kill-after=<grace>`. The harness previously passed its default 3,600-second
public OpenAI-compatible client timeout through even when the runner's wall
budget was 420 seconds. A model request that was still blocked at the wall
deadline could therefore consume the entire 20-second Docker grace period;
the existing SIGTERM checkpoint/receipt path did not get a chance to publish
before the container was killed.

The existing public `mimoagent` client remains the request owner. The runner
now passes its already-selected wall/grace values into the same Docker
component, and the harness derives one request timeout that leaves one second
of headroom after the grace period. With a 420-second wall budget and a
20-second grace, the client timeout is 399 seconds. Direct invocations without
the external wrapper preserve their configured timeout. The receipt records
the effective termination contract so a future run can distinguish a model
timeout from an outer supervisor timeout. No retry, loop, checkpoint store, or
management process was added; the existing checkpoint and SIGTERM handling is
used unchanged.

The next-run receipt also records when Python observed SIGTERM and when receipt
publication began. The existing shell wrapper persists a UTC startup line and
enables GNU timeout's verbose TERM/KILL events; timestamped stderr lines are
also copied into the candidate's `supervision.log`, so external termination
observations survive even when no final receipt survives.
A Docker-only mock HTTP test exercises SIGTERM while a short client request is
blocked and requires checkpoint/receipt publication within the configured
20-second grace. This is diagnostic evidence, not reconstruction of a missing
receipt from the active run.

This is a source-only correction for subsequent controlled runs. It does not
retroactively repair the two missing Phase B receipts or alter the active
fixed image. The next verification must use a new fixed harness image and
compare timeout receipt completeness and practical outcome against the
preserved Phase B evidence.

## Termination classification (2026-12-17)

The stopped supervisor shell exited 137 after 464.022 seconds. That value is
SIGKILL. It does not match a configured timeout: the development script had
no `timeout` wrapper, and the harness wall budget remains 3600 seconds.
The container was already removed by `--rm`, so its cgroup `memory.events`
cannot be read. The kernel journal for that window has no OOM entry, and the
current session cgroup reports `oom_kill 0`. The recorded exit is therefore
`sigkill`, not `timeout` or `oom_suspected`. `oom_suspected` is used only when
a readable cgroup v2 `memory.events` counter is non-zero. GNU `timeout` exit
124 is `timeout`. Exit 143 after the SIGTERM handler runs is `sigterm`.

No receipt remained because the process had no SIGTERM handler and SIGKILL
does not run a finalizer. The four checkpoints were complete 4015-byte files
with one SHA, so the missing update is identical content, not a torn write
and not a missed snapshot interval.

`filelock` 3.32.3 (MIT) now locks checkpoint publication. Each checkpoint is
fsynced and renamed, and `manifest.json` records the generation, byte size,
patch SHA-256, and manifest SHA-256. SIGTERM publishes one checkpoint and an
atomic receipt before exit 143. Docker `init: true` supplies tini for future
runs, and `stop_grace_period: 20s` is the grace before SIGKILL. A wall timeout
is applied only when `MIMO_RUN_TIMEOUT_SECONDS` is set, through GNU `timeout
--signal=TERM --kill-after`. Peak RSS comes from `resource.getrusage`.
`faulthandler` records fatal traces and does not own SIGTERM. This does not
qualify practical completion.

## Identical candidate and rejected stream ledger (2026-12-17)

The 4015-byte checkpoint is the git diff of the resumed candidate, including
the diff header and the `priority-queue.cjs` change. It is not a fixed-size
header. Resume `c94fddb41af7` wrote three checkpoints after three completed
steps, all SHA-256
`56d74c0f2159af67d11099af814a76a8a5d970af66e99c0b100c6b15f773c18d`.
The snapshot function ran. The bytes did not change because the workspace
diff did not change. A git or rename failure is no longer discarded: it is
stored on `checkpoint_write_failures` and is not given a patch SHA.

`token_usage.output_tokens` sums accepted model returns only. The resume
receipt's 145 tokens are 53 + 46 + 46 from the three accepted turns. A later
stream with `finish_reason=length` and no tool call raises
`MIMO_STREAM_LENGTH_EXHAUSTED` before that return, so its completion tokens
never enter the accepted ledger. That is why 145 can sit beside a 1152 or
2304 cap. The cap is the provider's per-stream `max_tokens`, not a running
total of accepted output. Plain-text length exhaustion now keeps a
`rejected_stream` account (this stream's completion tokens, character counts,
tool-call count) and does not double `max_tokens`. A length-ended tool call
can still use the existing one-step budget increase. `ModelQueryError` with
this code classifies as `model_query_error`, separate from process exit 137.
`quality_output_tokens` keeps the accepted ledger. `consumed_output_tokens`
adds rejected completion tokens. The 452 second retry's real completion count
was not stored, so that run remains an unmeasured gap. It is not evidence of
a passed practical task.

## Local next gate before another PriorityQueue run (2026-12-17)

Canonical Current is GitHub Issue #41
(`https://github.com/seigo-gace/debug-ai/issues/41`). This design file is the
harness design record, not that Current. The same gate is copied onto Issue #41.
`EXACT_NEXT_GATE`: do not start another PriorityQueue model run until
`node test/priority.test.cjs` passes on the candidate under test, and do not
treat a passing copy as MiMo acceptance.

The FIFO pop correction is test-logic verification only. The candidate stays
in `docs/candidates/priority-queue-fifo-pop-fix-20261217.patch`. It is not in
the product source, and it is not a MiMo capability result. The fixture commit
stays at `e21d2af40530140709833d9a5a1685227825fe4c` because that commit is the
task baseline MiMo was asked to change; replacing it would hide the task.

Exit 137 remains `sigkill` with sender unidentified. The kernel journal and
`dmesg` for the stop window have no OOM or killed-process line, and `--rm`
removed the container cgroup, so `oom_suspected` is not available.
`psutil` and `pytest-timeout` stay unused for this scope and are re-evaluated
before a P1 production re-run. `filelock==3.32.3` is the exact pin in
`runtime/requirements-mimo.txt` (MIT). There is no second lockfile.
A local SIGTERM receipt plus checkpoint write measured 0.012 seconds, against
`stop_grace_period: 20s`.

Harness image rebuild, after `runtime/mimo_supervision.py` is copied into the
image:

```
docker build -f Dockerfile.mimo-harness -t ai-core-mimo-harness:supervision-account-20261217 .
```

Built manifest list `sha256:6af143dca5fd765aff3b6de6073259c001876550a56aaf5d1baf02dfbcad5251`.
Inside that image, the identical-checkpoint generation test and the rejected-stream
ledger test passed. `model_query_error` is classified separately from exit 137.
Image `filelock` is 3.32.3. The model container was not part of this build.

Then run the small unittest module for rejected-stream accounting, checkpoint
generation, and `model_query_error` inside that image. Do not use the model
container. The original 22 Lord rows stay unrun. Rows touched by this harness
change, when those rows are later re-run, are E07, E08, and E14. R6 and R7
consume the candidate evidence but their Lord tests are not this image.

## Phase A receipt timing (2026-12-17)

Current remains GitHub Issue #41. This file is not that Current.
`performance.ttft_seconds` stays the client first-meaningful-stream measurement
and is not replaced. `performance.ttft_proxy_prompt_ms` is the sum of
provider `prompt_ms` values and is a prefill-time proxy, not TTFT.
`generation.seed` records the requested seed, or null when omitted.
`top_k=40`, `top_p=0.95`, and `repeat_penalty=1.0` are the llama-server help
defaults and are sent explicitly. Thinking token counts go only to
`MIMO_PHASE_A_DEBUG_LOG` when that variable is set, at
`/candidate/phase-a-debug.jsonl` for a harness run. They are not receipt fields.
## Stage 1 difficulty-aware self-check gate (2026-12-20)

The existing bounded two-pass, no-tool accuracy support now reuses
`runtime/mimo_given_input_difficulty.py::extract_given_input_difficulty_features`
when deciding whether its already-authorized self-check may be skipped. Easy
questions can retain the prior fast path after observed thinking; medium/high or
multi-condition questions always enter the existing single self-check pass, even
when deterministic checks found no issue. This is an A-group reasoning decision,
not a new loop, tool, skill, database, or Stage 2 execution path. The receipt
records the selected policy and difficulty tier for independent comparison.

The focused AI Core support suite is 61/61 PASS after this change. Real-model
quality, wall-time, and resource effects remain unverified until the planned
isolated existing-T17e1 comparison; no promotion is claimed from the unit suite.
Combined Stage 1 receipts now preserve both independent `first_pass` and `final`
grades while retaining the existing final-grade field for compatibility. This
prevents a corrected medium-task answer from being reported without its initial
failure evidence.

The saved T17e2 fixed-1024 receipt and one new adaptive-512 receipt are the
matched medium/high-task comparison. Both finish in three calls and both end
with an independently correct final answer; adaptive-512 took 45.042 seconds
versus 43.518 seconds for the saved fixed-1024 run. This single observation
does not promote adaptive budgeting and shows no speed gain. The backend does
not expose thinking-token usage, so `claimed_applied` remains false: this is
request-wiring evidence, not proof of internal budget application.

The independent multiple-choice grader now rejects bare symbolic variables
such as `A cents`; it accepts explicit option markers or the independent
display value. The pre-fix adaptive receipt is preserved as raw evidence and
must be regraded with the strict evaluator; it is not mutated in place.

## Stage 1 bounded critique, verification, and local repair (2026-12-21)

S1-B5-W3 now implements the useful algorithmic portions of three public
reasoning methods in the existing no-tool bounded two-pass path.  Self-Refine's
feedback/refine separation is represented by a concrete `CRITIQUE[n]` record
that names the step or claim, the question-visible reason, and its impact.
CoVe's verification-question phase is bounded to at most three
`VERIFY_Q/VERIFY_A/VERIFY_STATUS` records in the existing self-check call.
Self-Debug's local-repair principle is represented by `LOCAL_REPAIR` and a
single revision prompt that preserves unaffected calculations and repairs only
criticized steps.

These are algorithm adaptations, not framework imports: no new agent loop,
database, tool, skill, or execution owner was added.  The original question is
kept verbatim, unresolved issues are forwarded to the one revision, and the
receipt records whether critique, failed verification, and local repair were
actually emitted.  The strict self-correction evidence predicate additionally
requires independent FAIL→PASS grading, a contradiction issue, a structured
critique, and either a failed verification or a requested local repair.  A
unit-test pass therefore does not claim model capability improvement; an
authorized isolated model run with independent gold remains required.

The associated public-source decisions are: Self-Refine reference
implementation (Apache-2.0), CoVe paper (arXiv:2309.11495), and the public
Self-Debug method pattern are adapted at the prompt/transition level only.
The existing Superpowers verification-before-completion and
systematic-debugging cues remain the local text assets.  Full framework
adoption, multi-iteration chains, and a second orchestration loop are rejected
because they would duplicate the existing bounded owner and confound Stage 1
measurements.

## Stage 1 multi-step constraint checklist refinement (2026-12-21)

The existing no-tool bounded self-check remains the only reasoning-support pass.
Its question-visible constraint extractor now recognizes distance/time/speed
questions (`how far`, `how long`, and `how fast`) and emits one structural
`ordered_state_transitions` checklist item when a question explicitly states
an initial/first, next/then, and remaining/final sequence. It also recognizes
explicit ordinal sequences such as first/second/third/fourth, which occur in
multi-stage word problems without the words "next" or "remaining". The item
asks the model to verify ordering and use of the resulting state; it does not
calculate an answer, add a grading oracle, or add a loop/tool/database. Ordinal
extraction requires a nearby state-transition signal (for example arrival,
departure, timing, remaining, or stage language) so unrelated prose such as
"first name, second name, third name" is not promoted into a reasoning
constraint.

The focused support suite is 31/31 PASS after the ordinal extension. An
isolated public GSM8K test item (test problem 12, John drives) was run before
and after the prior change with the same MiMo Q4_K_M image, temperature 0.4,
seed 1, tools/skills disabled, and six threads on cpuset 0-7. Before that
change the model was correct but the self-check checklist was empty. After it,
the self-check received and marked `how far`, `ordered_state_transitions`, and
`visible_operands` as consistent, while the independent answer remained 45
miles. The public GSM8K train-station item (test-1077) was also initially
correct, but its checklist exposed the missing ordinal extraction; the focused
fix now covers that structure. Neither run produced a first-pass failure or
revision, so these are checklist-coverage improvements, not self-correction
evidence or Stage 1 completion.
## Stage 1 bounded native anchor measurement (2026-12-21)

The saved 32K overflow evidence showed that the pinned public compactor retained
the first user anchor verbatim. In that fixture the anchor also contained the
complete ten saved S1-2 answers, so the anchor remained about 49,068 rough
tokens and the post-compaction input grew from 34,048 to 35,164 tokens. This is
not a summary-quality problem; it is an ownership boundary in the public
`original_user_issue_anchor_message` contract.

The Stage 1 Gold Lock path now uses a bounded reversible anchor for this
checkpoint-shaped input: unresolved questions remain verbatim, while confirmed
answers are represented by item ID, exact-result source reference, byte/character
count, SHA-256, and a short exact prefix. The full answer remains in the
existing S1-2 result directory and in the existing compressible reasoning vault;
no new store, loop, or compaction owner was added. This is intentionally not a
generic rewrite of arbitrary user input. Generic input has no safe archival
source by default, so the production harness continues to preserve it verbatim
unless an existing evidence-bound source reference is present.

Focused regression passed 43/43. The first bounded-anchor live run preserved the
native structural handoff (10 confirmed fingerprints, 6 unresolved verbatim
questions) but used the recheck runner's old 16,384-token receipt contract; it
is retained only as structural evidence. The runner now records
`MIMO_CONTEXT_WINDOW`, and one corrected disposable run used `ctx=65,536`:
3,349 input tokens before compaction, 3,380 after, native handoff PASS, 5/6
independent unresolved Gold grades, and 546.106 seconds total wall. This proves
the corrected receipt/65K execution path and bounded-anchor handoff, but it does
not by itself prove a >32K pre-compaction input was resolved because the bounded
input was already below 32K. Context-overflow resolution, native default
adoption, and generic production applicability remain UNKNOWN/unadopted.

## Stage 1 compound A-group selection (2026-12-21)

The bounded no-tool path now composes the existing A-group supports through a
single deterministic plan receipt rather than treating each support as an
independent model-run milestone. `build_compound_reasoning_support_plan()`
reuses the existing difficulty planner, question-visible deterministic audit,
condition-dependency extraction, bounded Self-Refine/CoVe/Self-Debug transition,
observed-budget follow-up policy, and context-retention contract. The selected
components, difficulty features, budget plan, context fit, and cache/compaction
policy are recorded together so the integrated run can be evaluated as one
configuration.

The plan does not claim backend reasoning-budget application or KV reuse: those
remain measured observations from the existing adapters. Within the observed
context limit it retains the verbatim question and reuses the existing KV path;
when an explicit overflow is observed it marks native compaction as a candidate
after bounded restore, never as an automatic default. The existing one-revision
bound, single owner, no new loop, and no new storage remain unchanged. This is
an A-group composition policy, not a B-group tool/skill implementation.

The pre-integration B5-W2/W3 isolated run was recovered and preserved at
`evidence/stage1_b5w2w3_compound_preintegration_20261221.json`: 3 calls,
144.116 seconds, independent FAIL→PASS, one deterministic empty-answer issue,
one critique and local repair, but zero condition relations and zero structured
verification records for that item. It therefore remains partial evidence and
does not promote self-correction or Stage 1 completion.

The compound plan now also reads the existing checkpoint/continuation policy
contract (`runtime.mimo_stage1_given_input_checkpoint_policy`) instead of
duplicating its rules. It records the existing protected fields, always-persist
checkpoint rule, context reserve formula, and the distinction between
`skip_uncompressed` within the limit and an explicit backend candidate on
overflow. Native compaction remains candidate-only and local compaction remains
diagnostic-only after its quality regression. This is a connection to the
existing continuation owner; it does not claim generic overflow resolution or
add a second state owner.

## Stage 1 generic verification and lifecycle evidence (2026-12-21)

The percentage-chain check is now one case of a generic question-visible
deterministic verifier interface in
`runtime/mimo_stage1_deterministic_verifier.py`, using only the Python standard
library (`Decimal` and regular expressions). The implemented case has no Gold
answer, task ID, or problem-specific handler. The existing support path adapts
its findings into the bounded self-check/local-repair transition; semantic
interpretation remains with MiMo. New numeric, unit, order, or dependency
checks must remain generic verifier cases rather than accumulating
task-specific functions.

CoVe records are now effective evidence: a bounded self-check containing a
complete `VERIFY_Q`/`VERIFY_A`/`VERIFY_STATUS=FAIL` record enters the existing
single revision path even if the model omitted the explicit contradiction
verdict. A run with zero structured verification records is still not CoVe
success. Each selected A-group component also records separate
`selection`, `connection`, `execution`, `effect`, and `adoption` stages;
unisolated or unmeasured effects remain `UNKNOWN` and are not promoted.

Focused non-inference coverage for this unit is 83/83. This is an implementation
and contract checkpoint, not a Stage 1 completion claim. The prior T18e2,
T17e2, KV 2/2 comparisons, and lightweight passing items remain protected from
unmodified repetition; the current supervisory gate explicitly permits one
T18e2 re-evaluation only as the integrated compound-configuration comparison.

## Stage 1 native tokenizer capacity measurement (2026-12-21)

The given-input checkpoint policy now has an explicit adapter,
`native_tokenizer_input_measurement()`, for the existing read-only
`/v1/chat/completions/input_tokens` contract. It builds the same request shape
used by the existing continuation glue and delegates response validation to the
existing disposable-gate reader. The adapter performs no generation and does
not create a second execution owner.

The policy accepts this adapter only as an explicit callback. When supplied,
the returned native `input_tokens` value drives the existing compaction
decision and is recorded as `native_tokenizer_endpoint`. When it is absent, the
policy retains the offline chars/4 estimate but records
`offline_chars_per_four_estimate`; an estimate is never reported as a native
measurement. The receipt additionally records the answer reserve, remaining
context, whether the reserve is satisfied, and whether the value was measured.

This establishes real-tokenizer measurement and capacity/answer-reserve
judgement as a reusable connection, but does not claim generic Context
overflow resolution, compaction adoption, KV reuse, or Stage 1 completion. A
runtime caller must explicitly supply the existing endpoint adapter before a
real run can make those measurements; absent that caller, the policy remains
fail-closed and transparent about its estimate.

## Stage 1 compound A-group effectiveness package (2026-12-21)

The bounded accuracy-support HTTP caller now explicitly connects the existing
llama.cpp `/v1/chat/completions/input_tokens` preflight to the same
`run_bounded_two_pass` path. When enabled for an isolated run, the measured
native count is passed into the compound plan, compared with the configured
answer reserve, and controls the request's existing `cache_prompt` choice. An
overflow is recorded as an existing compaction candidate; no compaction is
claimed or made the default. The existing dynamic planner can also emit its
canonical `reasoning_budget_tokens` field when explicitly enabled, while
`claimed_applied` remains false until COM_TRC/backend evidence is available.

CoVe has a bounded independent phase: an independent answer is generated before
the draft is shown to the critique pass, then the existing critique/revision
path consumes the independent result. The raw independent response is not
persisted. The deterministic verifier now handles literal negated action
constraints generically and returns `UNKNOWN` for conditional/hypothetical
claims instead of applying a task-specific exception. These changes keep the
single bounded owner, no new database, no tool loop, and no hidden reasoning
storage. The package still requires one integrated model comparison before any
effect or adoption claim.

## Stage 1 compound package hardening (2026-12-21)

Independent review found four contract gaps in the first compound package. The
bounded owner is retained and the gaps are fixed as follows:

* The question-visible action verifier is subject-specific and sentence-scoped.
  Conditional premises, collective negation (for example ``none of Summer``),
  unrelated actors' negation, and common contracted negatives are handled as
  UNKNOWN/non-contradiction rather than by a task-specific exception. The
  verifier remains literal-only; semantic interpretation stays with MiMo.
* Independent CoVe output is used in memory for the critique request but is
  redacted from ``messages_trace`` and is represented only by status and length
  in the receipt. This preserves the no-hidden-reasoning persistence boundary.
* Native tokenizer preflight is repeated for every actual generation turn. The
  measured turn-specific value controls that turn's prefix-cache flag and, on
  overflow, disables KV reuse and bounds answer reserve. The path records the
  decision but does not claim that compaction executed.
* Receipt generation count is incremented at the actual callback boundary,
  including an empty independent-CoVe response. Planned pass counts are no
  longer used as execution evidence. A requested reasoning budget is bounded
  against the effective answer headroom before it is sent; backend application
  remains unclaimed until COM_TRC evidence exists.

Focused regression for these fixes is 74/74 PASS. This is a contract and
correctness gate, not a Stage 1 completion claim and not evidence that the
integrated model run improved accuracy.

The independent CoVe phase also extracts only explicit answer signatures
(choice letter, Yes/No, or percentage) from its short answer. A disagreement
with the first-pass signature is a bounded review signal that enters the
existing self-check/local-repair path; it is not treated as a correctness
oracle. Free-form semantic differences remain MiMo's responsibility. The
disagreement signal is covered by the same focused non-inference suite.

## Stage 1 compound package: overflow refusal and bounded reallocation (2026-12-21)

The native input-token callback is fail-closed when the measured input itself
exceeds the configured context window. Disabling ``cache_prompt`` does not
reduce input tokens. The HTTP caller therefore makes one bounded call to an
explicit callback owned by the existing checkpoint/compaction route, remeasures
the returned messages, and posts only when the restored input fits. If no
callback is supplied, or the restored input is still too large, generation is
refused before a completion POST and the observation records the refusal and
``generation_posted=false``. Inputs that fit the window retain the existing
KV/cache decision and answer-reserve bound; this does not make native
compaction the default or claim overflow resolution.

The existing difficulty planner is connected to a bounded, pure reallocation
policy. Each extracted constraint is classified as ``VERIFIED``,
``CONTRADICTION``, ``UNKNOWN``, or ``UNVERIFIED``. Only explicit ``VERIFIED``
evidence can reduce the semantic-reasoning budget; a silent verifier result is
not resolution. The independent CoVe call always uses the initial planned
budget, and any reallocation is applied only to the later bounded self-check
and revision path. There is no fixed 64-token optimum: the reduced value is a
bounded calculation from the verified remainder and answer headroom. The
adapter records the requested reallocation while still making no
backend-application claim until COM_TRC evidence exists. No new loop, database,
or state owner was introduced.

The literal action verifier now requires the question-visible object when the
question specifies one and returns ``UNKNOWN`` for the same subject/action
with a different or missing object. This prevents an object mismatch from
being silently promoted to a contradiction; conditional and unsupported
negation scope remains model-owned.

## Stage 1 budget-state evidence correction (2026-12-21)

The first overflow/reallocation implementation correctly stopped treating a
missing contradiction as proof of resolution, but its state classifier had no
positive evidence path. The correction keeps the safe default and adds a
narrow positive path only for deterministic facts already fully computable
from the visible question and answer: an exact supported percentage-chain
result, an exact quoted last-letter result, a listed-choice selection, or an
unambiguous Yes/No response shape. It does not mark semantic quantities,
ordering, ambiguity, or unsupported numeric forms as ``VERIFIED``. Unknown and
unverified conditions remain budget-protected.

Condition accounting canonicalizes overlapping same-kind extractor spans so a
single finding cannot be spread across ``How many`` and its more specific
``How many ... remain`` span. If a kind-only finding is still ambiguous, the
state is ``UNKNOWN`` rather than a broad contradiction. When every eligible
condition is mechanically verified, the difficulty planner retains its
planned budget and answer reserve instead of starving the bounded revision
pass; verified evidence is not a fixed-token optimum. Focused non-inference
tests cover the positive evidence, unsupported numeric preservation, duplicate
span handling, independent-CoVe budget protection, and overflow boundary.

The persisted T17e1 server observation remains separate from this source
correction: the server completed three requests and exposed timings, but the
collector did not persist its structured response, so quality, CoVe
disagreement, local repair, and backend budget application remain UNKNOWN.

## Stage 1 overflow delegate integration (2026-12-21)

The HTTP caller now supplies the existing pinned
``run_native_do_compact_on_messages`` path as the real disposable-endpoint
overflow delegate when no explicit test delegate is provided. It is invoked
only after native input-token measurement reports overflow or insufficient
completion headroom, and it runs once before remeasurement. The delegate
returns the original messages when native compaction did not apply or did not
reduce content, so the caller still refuses generation rather than silently
posting an over-context request. Injected transports continue to require an
explicit delegate, keeping offline contract tests model-free.

This is a connection to the existing native compaction component, not proof of
semantic information preservation, reversible checkpoint restoration, KV
integrity, or long-context quality. Native remains a candidate backend and is
not enabled for inputs that already fit. The delegate records its source and
native receipt; a real overflow run is still required before any adoption or
performance claim.

## Stage 1 complexity-weighted budget reallocation (2026-12-21)

Count-only reallocation is not sufficient: nine inexpensive surface checks
must not starve one unresolved quantity, dependency, or semantic condition.
The existing planner now accepts the already-produced per-condition states and
uses generic complexity classes for the unresolved remainder. Shape checks
have low weight; quantities, ordered dependencies, and semantic conditions
retain more of the planned budget. If condition evidence is unavailable, the
policy preserves the planner budget rather than guessing weights. This is a
bounded calculation, not a fixed floor or an efficiency claim, and the
independent CoVe pass remains on the initial budget. Focused non-inference
tests cover weighted reallocation and the conservative no-state fallback.

## Stage 1 durable HTTP turn checkpoints (2026-12-21)

The existing Stage 1 HTTP adapter now accepts the canonical ``receipt_path``
and atomically checkpoints each completed generation turn to that same receipt
path before returning control to the bounded runner. First-pass and revision
public answers are retained for independent grading; independent-CoVe and
self-check bodies remain redacted and are represented by message kind, length,
SHA-256, capacity observations, and budget observations. The final receipt
replaces the running checkpoint at the same path. This reuses the existing
receipt/evidence path, adds no store or loop, and prevents a lost client stdout
session from invalidating an otherwise completed turn. The checkpoint writer
is covered by non-inference tests; it does not claim model quality, semantic
compaction preservation, or backend budget efficiency.

## Stage 1 verification evidence classes and budget eligibility (2026-12-21)

Review integration keeps the public ``VERIFIED`` state for audit
compatibility, but separates what was verified from what can safely reduce
semantic reasoning work. Listed-choice selection and a leading Yes/No token
are ``verification_class=format`` and have
``reasoning_reduction_eligible=false``: they prove answer-shape compliance,
not answer correctness. Exact supported two-stage percentage results and
exact quoted last-letter results are
``verification_class=deterministic_solution`` and may be budget-eligible
only when the deterministic proof covers the complete supported structure.

The bounded reallocator counts only budget-eligible deterministic solutions.
Format, UNKNOWN, and UNVERIFIED states remain in the unresolved complexity
weight, so a response cannot receive less reasoning merely because it selected
an existing option or because a verifier failed to find a contradiction.
The percentage verifier conservatively declines chains with more than two
percentages rather than applying the first two as a partial proof. Yes/No
shape detection requires a leading response token, avoiding prose such as
``There is no clear answer``. These are contract-level safety changes, not a
claim of model accuracy, speed, token-efficiency, or backend budget
application; those still require durable real-model evidence and COM_TRC
observation.

The same leading-token rule is used by the bounded independent-CoVe answer
signature parser. A prose occurrence of ``yes`` or ``no`` therefore cannot
create a disagreement signal by itself; the signal remains a comparison hint,
not a correctness oracle.

## Stage 1 durable termination evidence (2026-12-21)

The HTTP receipt path now writes an atomic ``RUNNING`` checkpoint before the
first model-facing operation whenever ``receipt_path`` is explicitly supplied.
Each completed response still replaces that checkpoint with the latest bounded
turn record. If the injected transport or bounded runner raises a timeout or
interrupt, the adapter atomically writes a ``FAILED`` checkpoint containing
only the exception type/message, completed-turn count, context measurement,
capacity decision, and planned budget metadata, then re-raises. This provides
a model-free recovery contract for timeout/forced-interrupt testing without
persisting raw hidden reasoning or inventing a final answer.

When ``receipt_path`` is omitted, the adapter explicitly reports no durable
checkpoint path and does not claim persistence. These checks cover the
collector contract only; an actual model run still requires an explicit path,
readback of the resulting receipt, and separate COM_TRC/backend evidence.

## Stage 1 unresolved-constraint focus (2026-12-21)

The existing bounded self-check now receives the same per-constraint
verification states used by the budget policy. It omits only constraints whose
state is ``VERIFIED`` and ``reasoning_reduction_eligible=true`` from the
repeated checklist; format-only, UNKNOWN, UNVERIFIED, and contradictory states
remain in scope. The verbatim question is always retained, so this is not a
lossy context rewrite and does not let a missing verifier result reduce model
responsibility. This reuses the existing two-pass path and adds no loop, store,
or new verifier rule. The focused contract test proves that a verified
mechanical condition is omitted while an unverified condition remains. It is an
execution-path improvement, not evidence of model accuracy or efficiency until
a later matched real-model evaluation.

## Stage 1 adversarial-review budget protection (2026-12-21)

The bounded reallocator now preserves the initial planner budget whenever a
deterministic contradiction or UNKNOWN state requires adversarial review, and
for the bounded revision when any review issue has been raised. Verified,
reduction-eligible surface constraints remain the only candidates for ordinary
reallocation. This prevents a CoVe/self-check or local-repair turn from being
silently starved by a partial verifier result. It reuses the existing planner
and two-pass path, adds no loop or store, and makes no claim that the backend
applied the budget or that model quality improved; those still require a
matched real-model evaluation.

## Stage 1 overflow anchor preservation (2026-12-21)

The existing native overflow delegate now treats the latest non-empty user
turn as a reversible active-request anchor. After the pinned native summary is
produced, the delegate reuses that exact user content if the summary omitted
it; the caller then performs the existing tokenizer remeasurement and refuses
generation if the anchor leaves insufficient context headroom. This does not
make native compaction the default, does not create a new store or loop, and
does not claim semantic preservation for older history. It closes the narrower
failure mode in which a compaction summary could be shorter while silently
dropping the request that the next inference turn must answer.

## Stage 1 overflow checkpoint boundary (2026-12-21)

The existing durable receipt path now records a bounded
``overflow_precompaction`` checkpoint immediately before the HTTP caller
delegates an over-context or no-headroom request to the pinned native
compaction path. It records only the message kind, measured input/context
values, capacity decision, message count, and current budget observations; it
does not persist message bodies or hidden reasoning. The subsequent tokenizer
remeasurement remains authoritative: compaction must restore both context fit
and at least two completion tokens, otherwise generation is refused. This
closes the checkpoint → delegate → remeasure boundary without adding a loop,
database, or new state owner. It does not claim native compaction quality or
adoption.

## Stage 1 post-compaction native remeasurement (2026-12-21)

The existing checkpoint policy now reuses the supplied native tokenizer
callback after local or native compaction, not only before the compaction
decision. The post-compaction value is recorded separately from the estimate
and the pre-compaction measurement. If the projection still exceeds the
context-plus-answer-reserve limit, the policy fails closed instead of treating
a structural handoff as a capacity proof. When no native callback is supplied,
the post-compaction capacity remains ``UNKNOWN``; no character estimate is
promoted. This completes the existing measure → compact → remeasure boundary
without changing the selected backend, enabling a later matched overflow
evaluation while keeping native compaction unadopted.

## Stage 1 overflow answer-reserve contract (2026-12-21)

The HTTP overflow delegate uses the same configured answer-reserve boundary as
the checkpoint policy after remeasurement: ``measured_input_tokens`` must be
at most ``context_window - continuation_max_tokens - compaction_buffer``.
Fitting below the raw context window is not sufficient. A projection that fits
the context but cannot preserve the configured continuation and compaction
reserve is refused before generation, rather than passing through with KV
disabled and an arbitrarily shortened answer. This aligns both existing
callers without changing the native-compaction candidate status or introducing
another state owner.
