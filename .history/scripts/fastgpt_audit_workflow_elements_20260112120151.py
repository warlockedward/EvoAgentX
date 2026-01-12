import argparse
import json
import os
from pathlib import Path
from fnmatch import fnmatch
from typing import Any, Dict, List, Set, Tuple

from evoagentx.integrations.fastgpt.node_catalog import FastGPTNodeCatalog

def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def _iter_workflow_json_files(repo_root: Path, *, include_globs: List[str], exclude_globs: List[str]) -> List[Path]:
    files: Set[Path] = set()
    for pat in include_globs:
        for p in repo_root.glob(pat):
            if not p.is_file():
                continue
            rel = str(p.relative_to(repo_root))
            if any(fnmatch(rel, ex) for ex in exclude_globs):
                continue
            files.add(p)
    return sorted(files, key=lambda x: str(x))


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


def _documented_workflow_pages(repo_root: Path) -> Dict[str, Any]:
    meta = repo_root / ".fastgpt_upstream" / "document" / "content" / "docs" / "introduction" / "guide" / "dashboard" / "workflow" / "meta.json"
    if not meta.is_file():
        return {"status": "missing", "path": str(meta), "pages": []}
    obj = _load_json(meta)
    pages = obj.get("pages") if isinstance(obj, dict) else []
    pages = [p for p in pages if isinstance(p, str)]
    return {"status": "ok", "path": str(meta), "pages": pages, "title": obj.get("title"), "description": obj.get("description")}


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
    ap = argparse.ArgumentParser(description="Audit FastGPT workflow elements vs documentation and local node catalog.")
    ap.add_argument("--out", default=None, help="Write report JSON to a file path")
    ap.add_argument("--pretty", action="store_true", help="Pretty-print JSON (indent=2)")
    ap.add_argument(
        "--include-glob",
        action="append",
        default=[],
        help="Include JSON files by glob (relative to repo root). Can be repeated.",
    )
    ap.add_argument(
        "--exclude-glob",
        action="append",
        default=[],
        help="Exclude JSON files by glob (relative to repo root). Can be repeated.",
    )
    args = ap.parse_args()

    repo_root = Path(os.getcwd())
    doc = _documented_workflow_pages(repo_root)
    catalog = FastGPTNodeCatalog().load()

    observed_flow_types: Set[str] = set()
    observed_plugins: Set[str] = set()
    sources: List[Dict[str, Any]] = []

    include_globs = args.include_glob or [
        "hitl_*/*.json",
        "*.workflow.json",
        "*workflow*.json",
    ]
    exclude_globs = args.exclude_glob or [
        "zabbix_rag_workflow*.json",
        "kangnaix*.json",
    ]

    for p in _iter_workflow_json_files(repo_root, include_globs=include_globs, exclude_globs=exclude_globs):
        try:
            obj = _load_json(p)
        except Exception:
            continue
        ft, pid = _extract_flow_node_types_and_plugins(obj)
        if ft or pid:
            sources.append({"path": str(p), "flowNodeTypes": sorted(ft), "pluginIds": sorted(pid)})
        observed_flow_types |= ft
        observed_plugins |= pid

    supported = set(_adapter_supported_flow_node_types())
    missing_from_adapter = sorted(observed_flow_types - supported)

    report = {
        "fastgpt_upstream": {
            "dir": str(repo_root / ".fastgpt_upstream"),
            "commit": None,
        },
        "docs": doc,
        "observed": {
            "workflow_json_files": sources,
            "flowNodeTypes": sorted(observed_flow_types),
            "pluginIds": sorted(observed_plugins),
        },
        "adapter": {
            "supported_flowNodeTypes": sorted(supported),
            "missing_flowNodeTypes_observed_in_examples": missing_from_adapter,
            "notes": [
                "missing_flowNodeTypes_observed_in_examples 表示：仓库内现有 workflow JSON 样例里出现过，但当前 Evo→FastGPT 适配器不会主动生成的节点类型。",
                "适配器的目标是“从 EvoGraph 生成可用的 FastGPT workflow”，并不会覆盖 FastGPT 全量节点；若你的目标工作流依赖这些节点，推荐走 HITL 或扩展 EvoGraph/适配器映射。",
            ],
        },
        "node_catalog": catalog.audit_against_documentation(),
    }

    text = json.dumps(report, ensure_ascii=False, indent=2 if args.pretty else None)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
