"""Stage 2 local connection receipt (catalog + repo_map probes; not MiMo inference).

Exercises existing CapabilityCatalog and build_repo_map against this harness tree.
Does not start live 9B, claim Stage 2 completion, or assert the model invoked tools.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from runtime.mimo_capabilities import CapabilityCatalog
from runtime.mimo_repository import build_repo_map

_EQUIPMENT_CLASS = "STAGE2_DEVELOPMENT_EQUIPMENT"
_RECEIPT_SCHEMA = "ai-core.mimo-stage2-local-connection-receipt/v1"
_HARNESS_ROOT = Path(__file__).resolve().parents[1]
_VENDOR_SKILLS_ROOT = _HARNESS_ROOT / "runtime" / "vendor" / "skills"
_SKILL_SEARCH_QUERY = "systematic debugging"
_EXPECTED_SKILL_HIT = "systematic-debugging"


def _repo_map_file_count(payload: dict[str, Any]) -> int | None:
    if "file_count" in payload:
        return int(payload["file_count"])
    files = payload.get("files")
    if isinstance(files, list):
        return len(files)
    return None


def local_connection_stage2_receipt() -> dict[str, Any]:
    workspace = str(_HARNESS_ROOT)
    public_roots = (str(_VENDOR_SKILLS_ROOT),)

    catalog = CapabilityCatalog(workspace, public_roots=public_roots)
    search_hits = catalog.search(_SKILL_SEARCH_QUERY)
    top_hit_id = search_hits[0]["capability_id"] if search_hits else None

    loaded = catalog.load(_EXPECTED_SKILL_HIT)
    skill_content_total_chars = loaded.total_chars if loaded is not None else None
    skill_content_page_chars = len(loaded.content) if loaded is not None else None

    repo_payload = build_repo_map(workspace)
    file_count = _repo_map_file_count(repo_payload)
    edge_count = repo_payload.get("edge_count")
    if edge_count is None and isinstance(repo_payload.get("edges"), list):
        edge_count = len(repo_payload["edges"])

    connection_ok = (
        top_hit_id == _EXPECTED_SKILL_HIT
        and skill_content_total_chars is not None
        and skill_content_total_chars > 0
        and file_count is not None
        and file_count > 0
    )

    return {
        "schema": _RECEIPT_SCHEMA,
        "harness_root": workspace,
        "equipment_class": _EQUIPMENT_CLASS,
        "local_connection_only": True,
        "mimo_invoked_tools": False,
        "stage1_inference_support": False,
        "stage2_development_equipment_only": True,
        "stage2_complete": False,
        "live_9b_inference": False,
        "production_ai_mimo9b_touched": False,
        "capability_catalog": {
            "workspace": workspace,
            "public_roots": list(public_roots),
            "skill_search_query": _SKILL_SEARCH_QUERY,
            "skill_search_hit_capability_id": top_hit_id,
            "skill_search_hit_count": len(search_hits),
            "skill_load_name": _EXPECTED_SKILL_HIT,
            "skill_load_content_total_chars": skill_content_total_chars,
            "skill_load_content_page_chars": skill_content_page_chars,
        },
        "repo_map": {
            "workspace": workspace,
            "file_count": file_count,
            "edge_count": edge_count,
            "schema": repo_payload.get("schema"),
            "truncated": repo_payload.get("truncated"),
        },
        "connection_ok": connection_ok,
    }


def main() -> int:
    receipt = local_connection_stage2_receipt()
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0 if receipt.get("connection_ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())