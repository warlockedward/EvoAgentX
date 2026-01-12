import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from evoagentx.integrations.fastgpt.node_catalog import build_catalog_from_nodes, FastGPTNodeCatalog
from evoagentx.integrations.fastgpt.workflow_infer import infer_edges_for_workflow


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
    except Exception:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _extract_flow_node_types_and_plugins(obj: Any) -> Tuple[Set[str], Set[str]]:
    flow_types: Set[str] = set()
    plugin_ids: Set[str] = set()
    if not isinstance(obj, dict):
        return flow_types, plugin_ids
    for n in obj.get("nodes") or []:
        if not isinstance(n, dict):
            continue
        t = n.get("flowNodeType")
        if isinstance(t, str) and t.strip():
            flow_types.add(t.strip())
        pid = n.get("pluginId")
        if isinstance(pid, str) and pid.strip():
            plugin_ids.add(pid.strip())
    return flow_types, plugin_ids


def _adapter_supported_flow_node_types() -> List[str]:
    http_type = os.getenv("FASTGPT_HTTP_FLOW_NODE_TYPE") or "httpRequest468"
    catalog = FastGPTNodeCatalog().load()
    templ_keys = sorted(catalog.supported_flow_node_types())
    base = {
        "workflowStart",
        "chatNode",
        "datasetSearchNode",
        "classifyQuestion",
        "tool",
        "httpRequest468",
        http_type,
    }
    return sorted(base | set(k for k in templ_keys if isinstance(k, str) and k.strip()))


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare a FastGPT exported workflow JSON: infer edges, build node catalog, and audit.")
    ap.add_argument("--in", dest="inp", required=True, help="Input FastGPT export JSON (contains nodes[], edges may be empty)")
    ap.add_argument("--out-workflow", default=None, help="Output workflow JSON (default: <input>_with_edges.json)")
    ap.add_argument("--out-catalog", default=".fastgpt_knowledge/node_catalog.json", help="Output node catalog path")
    ap.add_argument("--out-audit", default="fastgpt_audit_report.json", help="Output audit report path")
    ap.add_argument("--no-infer-ifelse-branches", action="store_true", help="Disable IF/ELSE branch edge inference")
    args = ap.parse_args()

    inp = Path(args.inp)
    wf = _read_json(inp)
    if not isinstance(wf, dict) or not isinstance(wf.get("nodes"), list):
        raise SystemExit("Input must be a workflow JSON object with nodes[]")

    out_workflow = Path(args.out_workflow) if args.out_workflow else inp.with_name(inp.stem + "_with_edges.json")
    wf2: Dict[str, Any] = infer_edges_for_workflow(
        wf,
        overwrite=True,
        connect_orphans_to_start=True,
        infer_ifelse_branches=not args.no_infer_ifelse_branches,
        apply_fixup=True,
    )
    _write_json(out_workflow, wf2)

    nodes = [n for n in (wf2.get("nodes") or []) if isinstance(n, dict)]
    catalog_obj: Dict[str, Any] = build_catalog_from_nodes(nodes=nodes, source_hint=str(inp.resolve()))
    out_catalog = Path(args.out_catalog)
    _write_json(out_catalog, catalog_obj)

    os.environ["FASTGPT_NODE_CATALOG_PATH"] = str(out_catalog.resolve())
    ft, pid = _extract_flow_node_types_and_plugins(wf2)
    supported = set(_adapter_supported_flow_node_types())

    report = {
        "inputs": {
            "workflow_in": str(inp.resolve()),
            "workflow_out": str(out_workflow.resolve()),
            "node_catalog_out": str(out_catalog.resolve()),
        },
        "observed": {"flowNodeTypes": sorted(ft), "pluginIds": sorted(pid)},
        "adapter": {
            "supported_flowNodeTypes": sorted(supported),
            "missing_flowNodeTypes_observed": sorted(ft - supported),
        },
        "node_catalog": FastGPTNodeCatalog().load().audit_against_documentation(),
    }
    out_audit = Path(args.out_audit)
    _write_json(out_audit, report)
    os.write(1, (str(out_audit.resolve()) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
