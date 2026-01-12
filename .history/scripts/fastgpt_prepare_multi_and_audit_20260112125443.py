import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from evoagentx.integrations.fastgpt.node_catalog import FastGPTNodeCatalog, build_catalog_from_nodes
from evoagentx.integrations.fastgpt.workflow_infer import infer_edges_for_workflow
from evoagentx.integrations.fastgpt.workflow_fixup import fixup_fastgpt_workflow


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
    ap = argparse.ArgumentParser(description="Prepare multiple FastGPT workflows: infer edges, build merged node catalog, and audit.")
    ap.add_argument("--in", dest="inps", action="append", required=True, help="Workflow JSON path (repeatable)")
    ap.add_argument("--out-dir", default="docs/prepared_fastgpt", help="Directory for prepared workflow JSONs")
    ap.add_argument("--out-catalog", default=".fastgpt_knowledge/node_catalog.json", help="Output merged node catalog path")
    ap.add_argument("--out-audit", default="fastgpt_audit_report_multi.json", help="Output audit report path")
    ap.add_argument("--no-infer-ifelse-branches", action="store_true", help="Disable IF/ELSE branch edge inference")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    merged_nodes: List[Dict[str, Any]] = []
    per_file: List[Dict[str, Any]] = []
    all_flow_types: Set[str] = set()
    all_plugin_ids: Set[str] = set()

    for p in args.inps:
        inp = Path(p)
        wf = _read_json(inp)
        if not isinstance(wf, dict) or not isinstance(wf.get("nodes"), list):
            raise SystemExit(f"Invalid workflow JSON (must contain nodes[]): {inp}")

        edges = wf.get("edges")
        if isinstance(edges, list) and len(edges) > 0:
            wf2 = fixup_fastgpt_workflow(wf)
        else:
            wf2 = infer_edges_for_workflow(
                wf,
                overwrite=True,
                connect_orphans_to_start=True,
                infer_ifelse_branches=not args.no_infer_ifelse_branches,
                apply_fixup=True,
            )
        out_path = out_dir / (inp.stem + "_prepared.json")
        _write_json(out_path, wf2)

        nodes = [n for n in (wf2.get("nodes") or []) if isinstance(n, dict)]
        merged_nodes.extend(nodes)

        ft, pid = _extract_flow_node_types_and_plugins(wf2)
        all_flow_types |= ft
        all_plugin_ids |= pid
        per_file.append(
            {
                "in": str(inp.resolve()),
                "out": str(out_path.resolve()),
                "counts": {"nodes": len(nodes), "edges": len(wf2.get("edges") or [])},
                "observed": {"flowNodeTypes": sorted(ft), "pluginIds": sorted(pid)},
            }
        )

    catalog_obj: Dict[str, Any] = build_catalog_from_nodes(nodes=merged_nodes, source_hint=";".join(args.inps))
    out_catalog = Path(args.out_catalog)
    _write_json(out_catalog, catalog_obj)
    os.environ["FASTGPT_NODE_CATALOG_PATH"] = str(out_catalog.resolve())

    supported = set(_adapter_supported_flow_node_types())
    report = {
        "inputs": {"workflows": [x["in"] for x in per_file], "node_catalog_out": str(out_catalog.resolve())},
        "outputs": {"prepared_dir": str(out_dir.resolve())},
        "per_file": per_file,
        "observed_union": {"flowNodeTypes": sorted(all_flow_types), "pluginIds": sorted(all_plugin_ids)},
        "adapter": {
            "supported_flowNodeTypes": sorted(supported),
            "missing_flowNodeTypes_observed": sorted(all_flow_types - supported),
        },
        "node_catalog": FastGPTNodeCatalog().load().audit_against_documentation(),
    }
    out_audit = Path(args.out_audit)
    _write_json(out_audit, report)
    os.write(1, (str(out_audit.resolve()) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
