"""Stage 2 development equipment inventory (tools/skills only; not Stage 1 inference).

Records reuse of existing harness registrations and vendored Superpowers skills.
Does not wire new loops, claim Stage 2 completion, or start Agent Loop / Cursor flows.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from runtime.mimo_capabilities import CapabilityCatalog, SUPERPOWERS_REVISION

_EQUIPMENT_CLASS = "STAGE2_DEVELOPMENT_EQUIPMENT"
_RECEIPT_SCHEMA = "ai-core.mimo-stage2-development-equipment-receipt/v1"
_HARNESS_ROOT = Path(__file__).resolve().parents[1]
_VENDOR_SKILLS_ROOT = _HARNESS_ROOT / "runtime" / "vendor" / "skills"

_EXPECTED_HARNESS_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "tool_name": "skill_search",
        "registration": "runtime/mimo_harness.py::_register_capability_tools",
        "implementation_paths": (
            "runtime/mimo_harness.py",
            "runtime/mimo_capabilities.py",
        ),
        "reuse_decision": "REUSE_EXISTING",
        "notes": "On-demand capability search; shares CapabilityCatalog with skill_load.",
    },
    {
        "tool_name": "skill_load",
        "registration": "runtime/mimo_harness.py::_register_capability_tools",
        "implementation_paths": (
            "runtime/mimo_harness.py",
            "runtime/mimo_capabilities.py",
        ),
        "reuse_decision": "REUSE_EXISTING",
        "notes": "Paged load of selected development capability after skill_search.",
    },
    {
        "tool_name": "repo_map",
        "registration": "runtime/mimo_harness.py::_register_capability_tools",
        "implementation_paths": (
            "runtime/mimo_harness.py",
            "runtime/mimo_repository.py",
        ),
        "reuse_decision": "REUSE_EXISTING",
        "notes": "Bounded static repository index; not semantic LSP truth.",
    },
    {
        "tool_name": "read_budgeted",
        "registration": "runtime/mimo_harness.py::_register_capability_tools",
        "implementation_paths": (
            "runtime/mimo_harness.py",
            "runtime/mimo_public_context.py",
        ),
        "reuse_decision": "REUSE_EXISTING",
        "notes": "Section-aware large-file reads under MiMoCode token budget.",
    },
    {
        "tool_name": "lsp_lookup",
        "registration": "runtime/mimo_harness.py::_register_capability_tools",
        "implementation_paths": (
            "runtime/mimo_harness.py",
            "runtime/mimo_lsp.py",
        ),
        "reuse_decision": "REUSE_EXISTING",
        "notes": "Optional workspace TypeScript LSP adapter; UNKNOWN when assets missing.",
    },
)

_EXPECTED_VENDORED_SKILL_SLUGS: tuple[str, ...] = (
    "specification-first",
    "brainstorming",
    "systematic-debugging",
    "test-driven-development",
    "verification-before-completion",
    "writing-plans",
)


def _absent(path: Path) -> bool:
    try:
        path.resolve(strict=True)
        return False
    except (OSError, ValueError):
        return True


def _inventory_harness_tools() -> list[dict[str, Any]]:
    harness_py = _HARNESS_ROOT / "runtime" / "mimo_harness.py"
    harness_source = ""
    if not _absent(harness_py):
        harness_source = harness_py.read_text(encoding="utf-8", errors="replace")

    rows: list[dict[str, Any]] = []
    for spec in _EXPECTED_HARNESS_TOOLS:
        impl_absent: list[str] = []
        impl_present: list[str] = []
        for rel in spec["implementation_paths"]:
            full = _HARNESS_ROOT / rel
            if _absent(full):
                impl_absent.append(str(full))
            else:
                impl_present.append(str(full))

        reg_ok = "_register_capability_tools" in harness_source and spec["tool_name"] in harness_source
        status = "PRESENT" if reg_ok and not impl_absent else "ABSENT"
        reuse = spec["reuse_decision"] if status == "PRESENT" else "ABSENT"

        rows.append(
            {
                "equipment_class": _EQUIPMENT_CLASS,
                "not_stage1_inference_support": True,
                "tool_name": spec["tool_name"],
                "registration": str(_HARNESS_ROOT / spec["registration"].split("::")[0]),
                "registration_symbol": spec["registration"].split("::", 1)[-1],
                "implementation_paths_present": impl_present,
                "implementation_paths_absent": impl_absent,
                "registered_in_harness_source": reg_ok,
                "status": status,
                "reuse_decision": reuse,
                "notes": spec["notes"],
            }
        )
    return rows


def _inventory_vendored_skills() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    catalog = CapabilityCatalog(_HARNESS_ROOT, public_roots=(_VENDOR_SKILLS_ROOT,))
    for slug in _EXPECTED_VENDORED_SKILL_SLUGS:
        skill_dir = _VENDOR_SKILLS_ROOT / slug
        skill_md = skill_dir / "SKILL.md"
        loaded = catalog.load(slug)
        present = loaded is not None and loaded.path == str(skill_md.resolve())
        ancillary: list[str] = []
        if skill_dir.is_dir():
            for path in sorted(skill_dir.rglob("*")):
                if path.is_file() and path.name != "SKILL.md":
                    ancillary.append(str(path.resolve()))
        rows.append(
            {
                "equipment_class": _EQUIPMENT_CLASS,
                "not_stage1_inference_support": True,
                "skill_slug": slug,
                "skill_md_path": str(skill_md.resolve()) if present else str(skill_md),
                "vendor_root": str(_VENDOR_SKILLS_ROOT),
                "public_image_mount_hint": "/app/public-skills",
                "superpowers_revision_pinned": SUPERPOWERS_REVISION if slug != "specification-first" else None,
                "public_source": loaded.source if present else None,
                "content_revision": loaded.revision if present else None,
                "source_bytes_verified": present,
                "ancillary_files": ancillary,
                "status": "PRESENT" if present else "ABSENT",
                "reuse_decision": "REUSE_EXISTING" if present else "ABSENT",
                "notes": (
                    "Pinned public asset/adapter; exact body and manifest references checked by the existing catalog. "
                    "No physical model invocation is claimed."
                ),
            }
        )
    return rows


def inventory_stage2_development_equipment() -> dict[str, Any]:
    """Build equipment receipt; does not mutate runtime or claim Stage 2 done."""
    tools = _inventory_harness_tools()
    skills = _inventory_vendored_skills()
    optional_catalog = CapabilityCatalog(_HARNESS_ROOT, public_roots=(_VENDOR_SKILLS_ROOT,))
    optional_asset = optional_catalog.load("react-component-performance")
    optional_assets = [{
        "skill_slug": "react-component-performance",
        "status": "SOURCE_VERIFIED" if optional_asset is not None else "UNAVAILABLE",
        "source": optional_asset.source if optional_asset is not None else None,
        "content_revision": optional_asset.revision if optional_asset is not None else None,
        "physical_model_invocation": "NOT_VERIFIED",
    }]
    absent: list[str] = []
    for row in tools:
        if row["status"] == "ABSENT":
            absent.append(f"tool:{row['tool_name']}")
            for path in row["implementation_paths_absent"]:
                absent.append(f"missing_path:{path}")
    for row in skills:
        if row["status"] == "ABSENT":
            absent.append(f"skill:{row['skill_slug']}:{row['skill_md_path']}")

    tool_present = sum(1 for row in tools if row["status"] == "PRESENT")
    skill_present = sum(1 for row in skills if row["status"] == "PRESENT")

    return {
        "schema": _RECEIPT_SCHEMA,
        "harness_root": str(_HARNESS_ROOT),
        "equipment_class": _EQUIPMENT_CLASS,
        "stage1_inference_support": False,
        "stage2_development_equipment_only": True,
        "stage2_complete": False,
        "agent_loop_started": False,
        "cursor_practical_completion_started": False,
        "live_9b_inference": False,
        "production_ai_mimo9b_touched": False,
        "reuse_policy": "existing_assets_only_no_new_kb_loop_or_framework",
        "harness_tools": tools,
        "vendored_skills": skills,
        "optional_asset_observations": optional_assets,
        "counts": {
            "harness_tools_expected": len(_EXPECTED_HARNESS_TOOLS),
            "harness_tools_present": tool_present,
            "harness_tools_absent": len(_EXPECTED_HARNESS_TOOLS) - tool_present,
            "vendored_skills_expected": len(_EXPECTED_VENDORED_SKILL_SLUGS),
            "vendored_skills_present": skill_present,
            "vendored_skills_absent": len(_EXPECTED_VENDORED_SKILL_SLUGS) - skill_present,
        },
        "absent_assets": absent,
    }


def main() -> int:
    print(json.dumps(inventory_stage2_development_equipment(), ensure_ascii=False, indent=2))
    receipt = inventory_stage2_development_equipment()
    if receipt["counts"]["harness_tools_absent"] or receipt["counts"]["vendored_skills_absent"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())