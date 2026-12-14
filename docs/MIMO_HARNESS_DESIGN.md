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

## Acceptance

A MiMo task is not qualified by a short chat or mock. Qualification requires a real dedicated Docker harness with only the target repository mounted at `/workspace`, tool use, an actual test, at least one continuation or compaction boundary, a saved receipt, and measured input/output/wall-time evidence. Lord integration is a later phase.
