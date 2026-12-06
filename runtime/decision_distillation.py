"""CPU decision distillation primitives; called only by the existing admitted training owner.

Reuse train-jev's pinned Apache-2.0 head, verbalizers, prompt and KL/RPS loss.
This module has no API, independent worker, data download or production activation.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

from .qwen_distillation import MODEL, OptimizerCheckpoint, adapter_digest, digest, verify_checkpoint
from .third_party.trainjev.data import prompt, step_batches
from .third_party.trainjev.modeling import (
    DecisionHead, LORA_TARGETS, VERBALIZER_IDS, check_verbalizers, last_hidden,
)
from .third_party.trainjev.losses import pack_targets, kl_rps_batch


def validate_row(row, *, training):
    if not isinstance(row, dict):
        raise ValueError("DECISION_ROW_INVALID")
    kind, state, question, options = (row.get(k) for k in ("kind", "state", "question", "options"))
    if kind not in ("noul", "score", "choice") or not isinstance(state, (str, dict, list)):
        raise ValueError("DECISION_KIND_OR_STATE_INVALID")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("DECISION_QUESTION_INVALID")
    if not isinstance(options, list) or not all(isinstance(x, str) and x.strip() for x in options):
        raise ValueError("DECISION_OPTIONS_INVALID")
    if len(set(options)) != len(options):
        raise ValueError("DECISION_OPTIONS_DUPLICATE")
    if (kind == "noul" and options != ["false", "true"]) or (
        kind == "score" and (not 2 <= len(options) <= 6 or options != list("012345"[:len(options)]))
    ) or (kind == "choice" and not 2 <= len(options) <= 16):
        raise ValueError("DECISION_OPTIONS_INVALID")
    if training:
        target, weight = row.get("target"), row.get("weight", 1.0)
        if not isinstance(target, list) or len(target) != len(options) or not all(
            type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 for x in target
        ):
            raise ValueError("DECISION_TARGET_INVALID")
        # Published Jev rows may contain probabilities rounded to four
        # decimal places (e.g. three copies of 0.3333). Permit only the
        # accumulated half-unit rounding error, not arbitrary weights.
        # Keep the original targets and projection digest unchanged:
        # upstream pack_targets already normalizes for the loss.
        total = math.fsum(target)
        rounded = all(x == round(x, 4) for x in target)
        tolerance = max(1e-5, len(target) * 0.00005 + 1e-12) if rounded else 1e-5
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=tolerance):
            raise ValueError("DECISION_TARGET_INVALID")
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("DECISION_WEIGHT_INVALID")
        return {**row, "weight": weight}
    return row


def prepare_batch(tokenizer, rows, *, max_length, max_batch_tokens, training):
    """Use upstream prompt verbatim; never its optional truncating encoder."""
    if type(max_length) is not int or not 1 <= max_length <= 8192 or (
        type(max_batch_tokens) is not int or max_batch_tokens < 1
    ) or not rows:
        raise ValueError("DECISION_BATCH_INVALID")
    rows = [validate_row(row, training=training) for row in rows]
    # train-jev's encode_many uses the tokenizer's native batched API.
    # Keep its prompt and batching approach, but not its optional truncation:
    # original context must remain unchanged under the existing contract.
    prompts = [prompt(r["kind"], r["state"], r["question"], r["options"]) for r in rows]
    if callable(tokenizer):
        ids = tokenizer(prompts, add_special_tokens=False, truncation=False,
                        padding=False).input_ids
    else:
        ids = [tokenizer.encode(text, add_special_tokens=False) for text in prompts]
    if not isinstance(ids,list) or len(ids)!=len(rows):
        raise ValueError("DECISION_BATCH_INVALID")
    if any(not seq or len(seq) > max_length for seq in ids):
        raise ValueError("DECISION_FULL_CONTEXT_REQUIRED")
    if len(ids) * max(map(len, ids)) > max_batch_tokens:
        raise ValueError("DECISION_BATCH_RESOURCE_LIMIT")
    return rows, ids


def iter_prepared_batches(tokenizer, rows, *, max_length, max_batch_tokens, max_rows=16):
    """Tokenize each admitted row once, preserving the existing padded budget."""
    if type(max_batch_tokens) is not int or max_batch_tokens < 1:
        raise ValueError("DECISION_BATCH_INVALID")
    if max_rows is not None and (type(max_rows) is not int or max_rows < 1):
        raise ValueError("DECISION_BATCH_INVALID")
    current_rows, current_ids, longest = [], [], 0
    for start in range(0, len(rows), 128):
        chunk = rows[start:start+128]
        normalized, ids = prepare_batch(
            tokenizer, chunk, max_length=max_length,
            max_batch_tokens=max_length * len(chunk), training=True)
        for row, seq in zip(normalized, ids):
            size = len(seq)
            if size > max_batch_tokens:
                raise ValueError("DECISION_BATCH_RESOURCE_LIMIT")
            if current_rows and ((max_rows is not None and len(current_rows) >= max_rows) or
                    (len(current_rows) + 1) * max(longest, size) > max_batch_tokens):
                yield current_rows, current_ids
                current_rows, current_ids, longest = [], [], 0
            current_rows.append(row)
            current_ids.append(seq)
            longest = max(longest, size)
    if current_rows:
        yield current_rows, current_ids


def enable_frozen_bf16_cpu_projection(body, *, cpu_capability=None, cache_budget_bytes=0,
                                      native_attention_forward=False, native_attention_only=False):
    """Avoid the measured AVX2 BF16 backward GEMM fallback.

    Keep frozen BF16 parameters, output/gradient dtype, trainable adapters and
    checkpoint identity. By default FP32 casts remain temporary. An explicitly
    budgeted qualification may retain exact FP32 copies of frozen projections;
    the cache is not a model parameter or checkpoint artifact. Optional native
    attention forward is qualification-only and preserves the original BF16
    forward while retaining FP32 backward; the production loader leaves it off.
    Generation qualification can select attention only, leaving all other
    native projections unchanged. Neither option enables production training.
    Do not alter
    native BF16 hardware or trainable/bias parameters.
    """
    import types
    import torch
    from torch.nn import functional as F

    if type(cache_budget_bytes) is not int or cache_budget_bytes < 0:
        raise ValueError("DECISION_PROJECTION_CACHE_BUDGET_INVALID")
    if (type(native_attention_forward) is not bool or type(native_attention_only) is not bool
            or (native_attention_only and not native_attention_forward)):
        raise ValueError("DECISION_NATIVE_ATTENTION_MODE_INVALID")
    cache = {}
    used = 0
    capability = (torch.backends.cpu.get_cpu_capability()
                  if cpu_capability is None else cpu_capability)
    if capability != "AVX2":
        return 0

    class FrozenBF16Linear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, weight, bias, converted, native_forward):
            ctx.save_for_backward(weight, converted)
            with torch.autocast(device_type="cpu", enabled=False):
                if native_forward:
                    return F.linear(value, weight, bias)
                return F.linear(value.float(), weight.float() if converted is None else converted,
                                None if bias is None else bias.float()).to(value.dtype)

        @staticmethod
        def backward(ctx, grad_output):
            weight, converted = ctx.saved_tensors
            with torch.autocast(device_type="cpu", enabled=False):
                grad_input = (grad_output.float() @ (weight.float() if converted is None else converted)).to(grad_output.dtype)
            return grad_input, None, None, None, None

    def accelerated(self, value):
        if (value.device.type == "cpu" and value.dtype == torch.bfloat16
                and self.weight.device.type == "cpu"
                and self.weight.dtype == torch.bfloat16 and not self.weight.requires_grad
                and (self.bias is None or (self.bias.device.type == "cpu"
                     and self.bias.dtype == torch.bfloat16 and not self.bias.requires_grad))):
            entry = cache.get(id(self))
            converted = None
            if entry is not None:
                original, version, pointer, exact = entry
                if original is self.weight and version == self.weight._version and pointer == self.weight.data_ptr():
                    converted = exact
            return FrozenBF16Linear.apply(value, self.weight, self.bias, converted,
                                          id(self) in native_attention_layers)
        return F.linear(value, self.weight, self.bias)

    count = 0
    native_attention_layers = set()
    for name, layer in body.named_modules():
        is_attention = bool({"self_attn", "linear_attn"} & set(name.split(".")))
        if native_attention_only and not is_attention:
            continue
        # Only plain Linear base layers; never override a PEFT wrapper,
        # custom projection, trainable weight or previously installed path.
        if (type(layer) is torch.nn.Linear and layer.weight.device.type == "cpu"
                and layer.weight.dtype == torch.bfloat16 and not layer.weight.requires_grad
                and (layer.bias is None or (layer.bias.device.type == "cpu"
                     and layer.bias.dtype == torch.bfloat16 and not layer.bias.requires_grad))
                and getattr(layer.forward, "__func__", None) is torch.nn.Linear.forward):
            size = layer.weight.numel() * 4
            if cache_budget_bytes - used >= size:
                weight = layer.weight
                # Frozen, exact BF16 -> FP32. Never mutate the owning parameter.
                with torch.no_grad():
                    exact = weight.detach().float()
                cache[id(layer)] = (weight, weight._version, weight.data_ptr(), exact)
                used += size
            if native_attention_forward and is_attention:
                native_attention_layers.add(id(layer))
            layer.forward = types.MethodType(accelerated, layer)
            count += 1
    return count


def configure_decision_cpu_threads(torch, threads):
    """Bound intra-op BLAS and the inter-op pool to the existing 3-core share.
    A worker is a fresh process; an already initialized incompatible pool
    is a configuration error, not a reason to silently oversubscribe.
    """
    if type(threads) is not int or not 1 <= threads <= 3:
        raise ValueError("DECISION_CPU_CONFIG_INVALID")
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads()!=1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError as exc:
            raise ValueError("DECISION_CPU_INTEROP_POOL_ALREADY_INITIALIZED") from exc
    if torch.get_num_threads()!=threads or torch.get_num_interop_threads()!=1:
        raise ValueError("DECISION_CPU_THREAD_CONFIG_NOT_APPLIED")


def load_cpu_candidate(checkpoint_dir, *, revision, checkpoint_sha256,
                       assert_current, cpu_threads=3, dtype="float32", lora_rank=16,
                       base_adapter=None, previous_candidate=None, projection_cache_budget=None):
    """Load a separate, verified local Qwen checkpoint; never mutate a resident model."""
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    from peft import LoraConfig, get_peft_model
    from .decision_artifacts import apply_base_adapter

    if type(cpu_threads) is not int or not 1 <= cpu_threads <= 3 or dtype not in (
        "bfloat16", "float32"
    ) or type(lora_rank) is not int or not 1 <= lora_rank <= 32:
        raise ValueError("DECISION_CPU_CONFIG_INVALID")
    assert_current()
    root = Path(checkpoint_dir)
    verify_checkpoint(root, revision, checkpoint_sha256, model_id=MODEL)
    configure_decision_cpu_threads(torch,cpu_threads)
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    check_verbalizers(tokenizer)
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        root, local_files_only=True, use_safetensors=True, dtype=getattr(torch, dtype),
        output_loading_info=True,
    )
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise ValueError("DECISION_BASE_WEIGHTS_INCOMPLETE")
    model = apply_base_adapter(model, base_adapter, revision=revision, fence=assert_current)
    head = DecisionHead(model.get_output_embeddings().weight[VERBALIZER_IDS])
    body = model.model
    body.config.use_cache = False
    del model
    if previous_candidate is None:
        body = get_peft_model(body, LoraConfig(
            r=lora_rank, lora_alpha=2*lora_rank, lora_dropout=0.05,
            target_modules=LORA_TARGETS, bias="none"))
    else:
        from peft import PeftModel
        from .adapter_evaluation import verify_loaded_adapter
        from .decision_artifacts import load_decision_head
        prior_root,prior_manifest,target=previous_candidate
        if prior_manifest.get("base_manifest_sha256") is None or target.revision!=revision:
            raise ValueError("DECISION_PREDECESSOR_IDENTITY_INVALID")
        # New and resumed LoRA training use the same FP32 adapter dtype even
        # when the frozen backbone is BF16. The digest still fences any mismatch.
        body=PeftModel.from_pretrained(body,prior_root,is_trainable=True,autocast_adapter_dtype=True)
        if verify_loaded_adapter(body,target)!=target.artifact_sha256:
            raise ValueError("DECISION_PREDECESSOR_ARTIFACT_INVALID")
        load_decision_head(head,prior_root,prior_manifest)
        assert_current()
    body.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    body.enable_input_require_grads()
    assert_current()
    body = body.to("cpu")
    budget=0 if projection_cache_budget is None else projection_cache_budget()
    accelerated = enable_frozen_bf16_cpu_projection(body,cache_budget_bytes=budget)
    assert_current()
    if accelerated:
        print({"status": "DECISION_CPU_AVX2_PROJECTIONS", "count": accelerated,
               "cache_budget_bytes":budget}, flush=True)
    return tokenizer, body, head.to("cpu")


def cpu_optimizer(body, head, *, lora_lr=1e-4, head_lr=2e-4):
    import torch

    for lr in (lora_lr, head_lr):
        if type(lr) not in (int, float) or not math.isfinite(lr) or not 0 < lr <= .001:
            raise ValueError("DECISION_LEARNING_RATE_INVALID")
    return torch.optim.AdamW(
        [{"params": [p for p in body.parameters() if p.requires_grad], "lr": lora_lr},
         {"params": list(head.parameters()), "lr": head_lr}],
        betas=(.9, .98), weight_decay=0.0,
    )


def train_cpu_step(body, head, tokenizer, rows, optimizer, *, assert_current,
                   max_length=2048, max_batch_tokens=2048):
    """Actual optimizer update. Caller owns the existing resource and writer lease.

    Deliberately not an independent checkpoint/activation authority.
    """
    import torch

    assert_current()
    rows, ids = prepare_batch(tokenizer, rows, max_length=max_length,
                              max_batch_tokens=max_batch_tokens, training=True)
    return _train_prepared_cpu_step(body, head, tokenizer, rows, ids, optimizer,
                                    assert_current=assert_current)


def _train_prepared_cpu_step(body, head, tokenizer, rows, ids, optimizer, *, assert_current, microbatch_tokens=None):
    """Only internal, validated and checkpoint-bound token batches reach this path."""
    import torch
    assert_current()
    body.train()
    head.train()
    optimizer.zero_grad(set_to_none=True)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    lo, n, target, score, weight = pack_targets(rows)
    denominator = weight.sum()
    if not torch.isfinite(denominator) or denominator <= 0:
        raise ValueError("DECISION_NONFINITE_LOSS")
    # Split execution, not the logical optimizer batch. Preserve every
    # original row, sequence, weight, order and checkpoint step.
    if microbatch_tokens is not None and not callable(microbatch_tokens) and (type(microbatch_tokens) is not int or microbatch_tokens < 1):
        raise ValueError("DECISION_MICROBATCH_LIMIT_INVALID")
    loss_value = 0.0
    start = 0
    while start < len(rows):
        if start:assert_current()
        limit=microbatch_tokens() if callable(microbatch_tokens) else microbatch_tokens
        if limit is not None and (type(limit) is not int or limit<1):
            raise ValueError("DECISION_MICROBATCH_LIMIT_INVALID")
        end = start + 1
        longest = len(ids[start])
        while end < len(rows):
            length = max(longest, len(ids[end]))
            if limit is not None and (end-start+1)*length > limit:
                break
            longest = length
            end += 1
        h = last_hidden(body, ids[start:end], pad, "cpu")
        losses = kl_rps_batch(head.slot_logits(h), lo[start:end], n[start:end],
                              target[start:end], score[start:end], .5)
        loss = (losses * weight[start:end]).sum() / denominator
        if not torch.isfinite(loss):
            raise ValueError("DECISION_NONFINITE_LOSS")
        loss.backward()
        loss_value += float(loss.detach())
        del h, losses, loss
        start = end
    params = [p for group in optimizer.param_groups for p in group["params"]]
    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    assert_current()
    optimizer.step()
    # Checkpoint serialization follows every committed step. Gradients are
    # never inherited by the next step (zero_grad at entry), so release them
    # before the checkpoint copies adapter/optimizer tensors.
    metric={"loss": loss_value, "examples": len(rows), "tokens": sum(map(len, ids))}
    optimizer.zero_grad(set_to_none=True)
    return metric


def predict_cpu(body, head, tokenizer, rows, *, max_length=2048,
                max_batch_tokens=2048, temperatures=None):
    """One forward, no generation; return distributions in the original option order."""
    import torch

    rows, ids = prepare_batch(tokenizer, rows, max_length=max_length,
                              max_batch_tokens=max_batch_tokens, training=False)
    return predict_prepared_cpu(body, head, tokenizer, rows, ids, temperatures=temperatures)


def predict_prepared_cpu(body, head, tokenizer, rows, ids, *, temperatures=None):
    """Internal already validated token batches; no repeat tokenization."""
    import torch
    if not rows or len(rows)!=len(ids):
        raise ValueError("DECISION_BATCH_INVALID")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    temps = temperatures or {}
    for value in temps.values():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("DECISION_TEMPERATURE_INVALID")
    body_was_training, head_was_training = body.training, head.training
    try:
        body.eval()
        head.eval()
        with torch.no_grad():
            h = last_hidden(body, ids, pad, "cpu")
            # Group compatible rows only when batching pays off.
            # Keep original row and option ordering.
            groups = {}
            for i, row in enumerate(rows):
                groups.setdefault((row["kind"], len(row["options"])), []).append(i)
            out = [None] * len(rows)
            for (kind, count), indices in groups.items():
                temperature = temps.get(kind, 1.0)
                # Tiny CPU groups are cheaper on the original vector path.
                # For wider groups avoid advanced-index and tiny parallel
                # softmax dispatch overhead; normalize stably along options.
                if len(indices) < 4:
                    for i in indices:
                        probabilities = (head.logits(h[i], kind, count) /
                                         temperature).softmax(-1)
                        if not torch.isfinite(probabilities).all():
                            raise ValueError("DECISION_NONFINITE_PREDICTION")
                        out[i] = probabilities.tolist()
                    continue
                hidden = torch.stack([h[i] for i in indices])
                logits = head.logits(hidden, kind, count) / temperature
                exp = (logits - logits.amax(-1, keepdim=True)).exp()
                probabilities = exp / exp.sum(-1, keepdim=True)
                if not torch.isfinite(probabilities).all():
                    raise ValueError("DECISION_NONFINITE_PREDICTION")
                for i, values in zip(indices, probabilities.tolist()):
                    out[i] = values
            return out
    finally:
        body.train(body_was_training)
        head.train(head_was_training)


def train_cpu_batches(body, head, tokenizer, batches, *, writer, checkpoint_root,
                      resume=False, max_length=2048, max_batch_tokens=2048,
                      lora_lr=1e-4, head_lr=2e-4, previous_checkpoint=None, step_boundary=None,
                      partition_input=False, microbatch_tokens=None, save_state_every=1, batch_policy="legacy-16"):
    """Reuse existing writer and durable state; caller supplies authorized rows.

    Formal owner may supply flat rows for one-pass tokenization and packing.
    The resulting checkpoint data binding uses the same normalized batches.
    """
    import torch
    from .training_writer import TrainingWriter

    if not isinstance(writer, TrainingWriter) or writer.model != "qwen35":
        raise ValueError("DECISION_TRAINING_WRITER_REQUIRED")
    state = writer.checkpoint_state(checkpoint_root)
    fence = lambda: writer.assert_current(state["writer_id"], state["epoch"])
    if fence() is not True:
        raise ValueError("DECISION_STALE_WRITER")
    if batch_policy not in ("legacy-16", "token-budget"):
        raise ValueError("DECISION_BATCH_POLICY_INVALID")
    stream = batches if isinstance(batches, dict) else None
    if stream is not None:
        # The owning job binds the verified, immutable source descriptor.
        # Only one logical batch plus upstream's one-step prefetch is materialized.
        from types import SimpleNamespace
        import re
        if (set(stream)!={"source_digest","row_count","batch_rows","read_rows"}
                or batch_policy!="token-budget" or partition_input
                or not isinstance(stream["source_digest"],str)
                or not re.fullmatch("[a-f0-9]{64}",stream["source_digest"])
                or type(stream["row_count"]) is not int or stream["row_count"]<1
                or type(stream["batch_rows"]) is not int or stream["batch_rows"]<1
                or not callable(stream["read_rows"])):
            raise ValueError("DECISION_STREAM_INVALID")
        count, logical = stream["row_count"], stream["batch_rows"]
        total = (count + logical - 1) // logical
        data_binding = digest({k:stream[k] for k in ("source_digest","row_count","batch_rows")})
        def rows_at(step):
            offset=step*logical
            size=min(logical,count-offset)
            rows=stream["read_rows"](offset,size)
            if not isinstance(rows,list) or len(rows)!=size:
                raise ValueError("DECISION_STREAM_RANGE_MISMATCH")
            return rows
        def prepare_stream(tok, rows, length):
            # The logical optimizer batch is independent of its physical
            # microbatch; the whole original sequence is still preserved.
            return prepare_batch(tok,rows,max_length=length,
                                 max_batch_tokens=length*len(rows),training=True)
        def iterate(start):
            return step_batches(SimpleNamespace(seed=0,max_len=max_length),tokenizer,
                                rows_at,lambda row,rng:row,0,1,start,total,prepare=prepare_stream)
        physical_limit = max_batch_tokens if microbatch_tokens is None else microbatch_tokens
    else:
        if not isinstance(batches, (list, tuple)) or not batches:
            raise ValueError("DECISION_BATCH_INVALID")
        prepared = (list(iter_prepared_batches(tokenizer, batches, max_length=max_length,
                                               max_batch_tokens=max_batch_tokens,
                                               max_rows=None if batch_policy == "token-budget" else 16))
                    if partition_input else
                    [prepare_batch(tokenizer, rows, max_length=max_length,
                                   max_batch_tokens=max_batch_tokens, training=True)
                     for rows in batches])
        total = len(prepared)
        data_binding = digest(prepared)
        def iterate(start):
            return ((i,*prepared[i]) for i in range(start,total))
        physical_limit = microbatch_tokens
    params = [("body." + n, p) for n, p in body.named_parameters() if p.requires_grad]
    if not params or not all("lora_" in n for n, _ in params):
        raise ValueError("DECISION_LORA_TARGET_INVALID")
    params.extend(("head." + n, p) for n, p in head.named_parameters())
    binding = {
        "kind": "decision-distillation/v1",
        "owner_binding": writer.record["binding_sha256"],
        "run_id": writer.record["run_id"],
        "data": data_binding,
        "initial_weights": adapter_digest(params),
        "parameters": [(n, list(p.shape), str(p.dtype)) for n, p in params],
        "max_length": max_length, "max_batch_tokens": max_batch_tokens,
        "lora_lr": lora_lr, "head_lr": head_lr,
    }
    if type(save_state_every) is not int or save_state_every < 1:
        raise ValueError("DECISION_CHECKPOINT_INTERVAL_INVALID")
    # Keep the legacy binding byte-for-byte for already admitted jobs.
    if save_state_every != 1:
        binding["save_state_every"] = save_state_every
    if batch_policy != "legacy-16":
        binding["batch_policy"] = batch_policy
    if stream is not None:
        binding["stream_source_digest"]=stream["source_digest"]
    cp = OptimizerCheckpoint(binding=binding, allow_step_gaps=save_state_every != 1, **state)
    optimizer = cpu_optimizer(body, head, lora_lr=lora_lr, head_lr=head_lr)
    saved = cp.load(resume=resume)
    start, metrics = 0, []
    if saved is None and previous_checkpoint is not None:
        prior_root, prior = previous_checkpoint
        reference = prior.get("optimizer_checkpoint")
        if (not isinstance(reference, dict) or reference.get("step") != prior.get("steps")
                or type(reference.get("epoch")) is not int
                or type(prior.get("generation")) is not int
                or not 0 < reference["epoch"] <= prior["generation"]
                or prior.get("weights_sha256") != adapter_digest(params)):
            raise ValueError("DECISION_PREDECESSOR_OPTIMIZER_BINDING_INVALID")
        inherited = OptimizerCheckpoint.read_completed(prior_root, reference, fence=fence)
        if (list(inherited["parameters"]) != [n for n, _ in params]
                or inherited["weights_sha256"] != prior["weights_sha256"]
                or any(not isinstance(inherited["parameters"][n], torch.Tensor)
                       or inherited["parameters"][n].shape != p.shape
                       or inherited["parameters"][n].dtype != p.dtype
                       or not torch.equal(inherited["parameters"][n], p.detach().cpu())
                       for n, p in params)):
            raise ValueError("DECISION_PREDECESSOR_OPTIMIZER_BINDING_INVALID")
        optimizer.load_state_dict(inherited["optimizer"])
        torch.set_rng_state(inherited["torch_rng"])
        del inherited
    if saved is not None:
        start, metrics = saved["step"], saved["metrics"]
        if not 0 < start <= total or len(metrics) != start:
            raise ValueError("DECISION_RESUME_CURSOR_INVALID")
        if set(saved["parameters"]) != {n for n, _ in params}:
            raise ValueError("DECISION_RESUME_PARAMETER_MISMATCH")
        with torch.no_grad():
            for name, param in params:
                value = saved["parameters"][name]
                if (not isinstance(value, torch.Tensor) or value.shape != param.shape
                        or value.dtype != param.dtype or not torch.isfinite(value).all()):
                    raise ValueError("DECISION_RESUME_PARAMETER_INVALID")
                param.copy_(value)
        if adapter_digest(params) != saved["weights_sha256"]:
            raise ValueError("DECISION_RESUME_WEIGHT_HASH_MISMATCH")
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        del saved
    last_saved = start
    def save_now():
        nonlocal last_saved
        step = len(metrics)
        if step <= 0:
            return None
        if step != last_saved:
            cp.save({"step": step, "metrics": list(metrics),
                "parameters": {n: p.detach().cpu().clone() for n, p in params},
                "weights_sha256": adapter_digest(params),
                "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state()})
            last_saved = step
        return cp.completed_reference()
    def boundary(step):
        if step_boundary is None:
            return
        ref = cp.completed_reference() if last_saved else None
        if save_state_every == 1:
            step_boundary(ref, step, total)
        else:
            step_boundary(ref, step, total, checkpoint_now=save_now)
    iterator = iterate(start)
    try:
        for i in range(start,total):
            boundary(i)
            step, rows, ids = next(iterator)
            if step != i:
                raise ValueError("DECISION_STREAM_CURSOR_INVALID")
            wall_start,cpu_start=time.perf_counter(),time.process_time()
            metric = _train_prepared_cpu_step(body, head, tokenizer, rows, ids, optimizer,
                                              assert_current=fence, microbatch_tokens=physical_limit)
            compute_wall=time.perf_counter()-wall_start
            compute_cpu=time.process_time()-cpu_start
            metrics.append(metric)
            save_start=time.perf_counter()
            if (i + 1) % save_state_every == 0 or i + 1 == total:
                save_now()
            # Operational evidence stays outside immutable checkpoint metrics.
            # No dataset content or weights enter the log.
            print({"status":("DECISION_CPU_STEP_COMMITTED" if last_saved == i+1 else
                             "DECISION_CPU_STEP_UNSAVED"),"step":i+1,"total":total,
                   "tokens":metric["tokens"],"compute_ms":round(compute_wall*1000,1),
                   "cpu_ms":round(compute_cpu*1000,1),
                   "cpu_cores":round(compute_cpu/max(compute_wall,1e-9),3),
                   "checkpoint_ms":round((time.perf_counter()-save_start)*1000,1),
                   "threads":torch.get_num_threads()},flush=True)
    finally:
        iterator.close()
    boundary(total)
    fence()
    return {"steps": len(metrics), "metrics": metrics,
            "weights_sha256": adapter_digest(params), "optimizer_checkpoint": cp.completed_reference()}
