"""Survey of verification / self-refinement patterns for Stage 1 given-input (no live inference).

Documents local vendored assets and public originals (Self-Refine, Chain-of-Verification).
Reuse decisions favor adapting bounded two-pass support without new agent loops or per-item rules.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from runtime.mimo_public_inference import SUPERPOWERS_REVISION
from runtime.mimo_stage1_given_input_accuracy_support import _MAX_REVISION_PASSES

_SURVEY_SCHEMA = "ai-core.mimo-stage1-verification-method-survey/v1"


@dataclass(frozen=True)
class VerificationMethodAsset:
    name: str
    source: str
    license_spdx: str
    extra_model_calls_typical: str
    cpu_practicality: str
    wraps_two_pass_without_new_loop: bool
    reuse_decision: str
    notes: str
    implementation_status: str = "SURVEY_ONLY"


def two_pass_gating_policy() -> dict[str, Any]:
    """Self-check gating policy (matches ``run_bounded_two_pass``; not confidence-only)."""
    return {
        "schema": f"{_SURVEY_SCHEMA}.two-pass-gating/v4",
        "max_revision_passes": _MAX_REVISION_PASSES,
        "after_first_answer_deterministic_audit": "gold_free_question_visible_constraints_only",
        "skip_self_check_generate_when": [
            "deterministic_constraint_audit issue count is 0 AND",
            "first generate thinking observable: reasoning_content or reasoning present with char length > 0",
        ],
        "self_check_generate_always_after_first_answer": False,
        "first_pass_thinking_not_observable_fail_closed": True,
        "deterministic_issues_merged_with_self_check_issues": True,
        "revision_at_most_once_when": [
            "any merged deterministic or self-check issues remain, or",
            "self_check VERDICT: CONTRADICTION_FOUND, or",
            "self_check_verdict_missing (fail-closed UNKNOWN)",
        ],
        "model_self_reported_confidence_not_sole_gate": True,
        "per_item_audit_rules_not_primary_improvement_path": True,
        "deterministic_sixteen_audit_is_grading_protection_not_capability_proof": True,
        "falsification_evidenced": False,
        "self_correction_evidenced": False,
    }


def survey_verification_reuse_assets() -> dict[str, Any]:
    """Ordered survey: local/host assets first, then public originals."""
    local = [
        VerificationMethodAsset(
            name="Superpowers verification-before-completion (vendored)",
            source=f"/tmp/ai-core-mimo-harness/runtime/vendor/skills/verification-before-completion/SKILL.md @ {SUPERPOWERS_REVISION}",
            license_spdx="MIT",
            extra_model_calls_typical="0 in harness (wording adapted); on-demand skill_load may add reads",
            cpu_practicality="high (text checklist; no extra inference required)",
            wraps_two_pass_without_new_loop=True,
            reuse_decision="ADOPTED",
            notes="Already adapted in given_input_verification_cue and self-check prompts.",
        ),
        VerificationMethodAsset(
            name="Superpowers systematic-debugging (vendored)",
            source=f"/tmp/ai-core-mimo-harness/runtime/vendor/skills/systematic-debugging/SKILL.md @ {SUPERPOWERS_REVISION}",
            license_spdx="MIT",
            extra_model_calls_typical="0 when used as cue only",
            cpu_practicality="high",
            wraps_two_pass_without_new_loop=True,
            reuse_decision="ADOPTED_PARTIAL",
            notes="Contradiction-as-evidence framing; tool-loop failure_recovery_guidance stays separate.",
        ),
        VerificationMethodAsset(
            name="mimo_stage1_given_input_accuracy_support bounded two-pass",
            source="/tmp/ai-core-mimo-harness/runtime/mimo_stage1_given_input_accuracy_support.py",
            license_spdx="project-local",
            extra_model_calls_typical="2 generates if no revision; 3 if revised (first + always self-check + optional revision)",
            cpu_practicality="bounded; cost is inference-bound when wired, not CPU-bound",
            wraps_two_pass_without_new_loop=True,
            reuse_decision="WIRED_INFRASTRUCTURE",
            notes=(
                "Orchestration/infrastructure only—not capability-improvement evidence. "
                "Always runs self-check generate after the first answer; at most one revision pass."
            ),
        ),
        VerificationMethodAsset(
            name="mimo_public_inference completion_verification_guidance",
            source="/tmp/ai-core-mimo-harness/runtime/mimo_public_inference.py",
            license_spdx="project-local (references Superpowers MIT)",
            extra_model_calls_typical="0",
            cpu_practicality="high",
            wraps_two_pass_without_new_loop=True,
            reuse_decision="ADOPTED_PARTIAL",
            notes="Public asset pointer for plain-text adaptation only.",
        ),
    ]

    public = [
        VerificationMethodAsset(
            name="Self-Refine (paper + reference implementation)",
            source="https://github.com/madaan/self-refine | https://selfrefine.info/",
            license_spdx="Apache-2.0",
            extra_model_calls_typical="2+ per iteration (feedback + refine); multi-iteration in reference",
            cpu_practicality="inference-cost linear in iterations; CPU orchestration light",
            wraps_two_pass_without_new_loop=True,
            reuse_decision="ADAPT_IDEA_ONLY",
            notes=(
                "FEEDBACK→REFINE is now a concrete critique plus one local-repair revision in the existing "
                "bounded path; no multi-iteration prompt suite or new training. Not cloned on host."
            ),
            implementation_status="IMPLEMENTED_MINIMAL_ADAPTATION",
        ),
        VerificationMethodAsset(
            name="Chain-of-Verification (CoVe paper)",
            source="https://arxiv.org/abs/2309.11495",
            license_spdx="arXiv nonexclusive-distrib-1.0 (paper text)",
            extra_model_calls_typical="3+ (baseline, plan verifications, answer each independently, final)",
            cpu_practicality="inference-heavy; CPU orchestration light",
            wraps_two_pass_without_new_loop=True,
            reuse_decision="ADAPT_IDEA_ONLY",
            notes=(
                "Up to three question/answer/status checks are emitted inside the existing self-check call; "
                "no independent multi-call verification chain or extra loop is added."
            ),
            implementation_status="IMPLEMENTED_MINIMAL_ADAPTATION",
        ),
        VerificationMethodAsset(
            name="ritun16/chain-of-verification (community LangChain)",
            source="https://github.com/ritun16/chain-of-verification",
            license_spdx="UNKNOWN_NOT_VENDORED",
            extra_model_calls_typical="4+ with search tools in reference",
            cpu_practicality="needs external LLM API; LangChain dependency",
            wraps_two_pass_without_new_loop=False,
            reuse_decision="REJECT_FRAMEWORK",
            notes="LangChain + OpenAI patterns; no Meta official repo; incompatible with no-new-loop constraint.",
        ),
        VerificationMethodAsset(
            name="hwchase17/chain-of-verification (LangChain LCEL port)",
            source="https://github.com/hwchase17/chain-of-verification",
            license_spdx="UNKNOWN_NOT_VENDORED",
            extra_model_calls_typical="same as CoVe reference chains",
            cpu_practicality="needs external LLM",
            wraps_two_pass_without_new_loop=False,
            reuse_decision="REJECT_FRAMEWORK",
            notes="LangChain graph; do not adopt as Stage 1 framework.",
        ),
    ]

    def row(asset: VerificationMethodAsset) -> dict[str, Any]:
        return {
            "name": asset.name,
            "source": asset.source,
            "license": asset.license_spdx,
            "extra_model_calls": asset.extra_model_calls_typical,
            "cpu_practicality": asset.cpu_practicality,
            "wraps_two_pass_no_new_loop": asset.wraps_two_pass_without_new_loop,
            "reuse_decision": asset.reuse_decision,
            "notes": asset.notes,
            "implementation_status": asset.implementation_status,
        }

    return {
        "schema": _SURVEY_SCHEMA,
        "surveyed_at_context": "2026-12-19-no-live-inference",
        "host_clone_self_refine": False,
        "host_clone_cove_repos": False,
        "local_assets": [row(a) for a in local],
        "public_originals": [row(a) for a in public],
        "two_pass_gating": two_pass_gating_policy(),
        "live_inference_connected": False,
        "lead_auth_env_set": False,
    }
