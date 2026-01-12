from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _deepcopy_json(obj: Any) -> Any:
    return json.loads(json.dumps(obj, ensure_ascii=False))


@dataclass(frozen=True)
class FastGPTNodeCatalogConfig:
    upstream_meta_path: Path
    catalog_path: Path

    @classmethod
    def from_env(cls) -> "FastGPTNodeCatalogConfig":
        root = Path(os.getcwd())
        upstream_meta = Path(
            os.getenv("FASTGPT_WORKFLOW_DOC_META_JSON")
            or (root / ".fastgpt_upstream" / "document" / "content" / "docs" / "introduction" / "guide" / "dashboard" / "workflow" / "meta.json")
        )
        catalog_path = Path(os.getenv("FASTGPT_NODE_CATALOG_PATH") or (root / ".fastgpt_knowledge" / "node_catalog.json"))
        return cls(upstream_meta_path=upstream_meta, catalog_path=catalog_path)


class FastGPTNodeCatalog:
    def __init__(self, config: Optional[FastGPTNodeCatalogConfig] = None):
        self.config = config or FastGPTNodeCatalogConfig.from_env()
        self._templates: Dict[str, Dict[str, Any]] = {}

    def load(self) -> "FastGPTNodeCatalog":
        p = self.config.catalog_path
        if not p.is_file():
            self._templates = {}
            return self
        obj = json.loads(_read_text(p))
        if not isinstance(obj, dict):
            self._templates = {}
            return self
        templates = obj.get("templates") or obj.get("templates_by_type")
        if not isinstance(templates, dict):
            self._templates = {}
            return self
        cleaned: Dict[str, Dict[str, Any]] = {}
        for k, v in templates.items():
            if isinstance(k, str) and isinstance(v, dict):
                cleaned[k] = v
        self._templates = cleaned
        return self

    def get_template(self, flow_node_type: str, *, plugin_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if plugin_id and flow_node_type == "tool":
            tool_map = self._templates.get("_tool_by_plugin_id")
            if isinstance(tool_map, dict):
                cand = tool_map.get(plugin_id)
                if isinstance(cand, dict):
                    return _deepcopy_json(cand)

        t = self._templates.get(flow_node_type)
        return _deepcopy_json(t) if isinstance(t, dict) else None

    def supported_flow_node_types(self) -> Set[str]:
        return {k for k in self._templates.keys() if isinstance(k, str) and not k.startswith("_")}

    def documented_pages(self) -> List[str]:
        meta = self.config.upstream_meta_path
        if not meta.is_file():
            return []
        obj = json.loads(_read_text(meta))
        if not isinstance(obj, dict):
            return []
        pages = obj.get("pages") or []
        return [p for p in pages if isinstance(p, str)]

    def audit_against_documentation(self) -> Dict[str, Any]:
        pages = self.documented_pages()
        return {
            "meta_json": str(self.config.upstream_meta_path),
            "pages": pages,
            "catalog_path": str(self.config.catalog_path),
            "flowNodeTypes_in_catalog": sorted(self.supported_flow_node_types()),
        }


def build_catalog_from_nodes(
    *,
    nodes: Iterable[Dict[str, Any]],
    source_hint: Optional[str] = None,
) -> Dict[str, Any]:
    templates: Dict[str, Dict[str, Any]] = {}
    counts: Dict[str, int] = {}
    tool_by_plugin_id: Dict[str, Dict[str, Any]] = {}
    for n in nodes:
        if not isinstance(n, dict):
            continue
        t = n.get("flowNodeType")
        if not isinstance(t, str) or not t.strip():
            continue
        t = t.strip()
        counts[t] = counts.get(t, 0) + 1
        if t not in templates:
            templates[t] = _deepcopy_json(n)
        if t == "tool":
            pid = n.get("pluginId")
            if isinstance(pid, str) and pid.strip() and pid.strip() not in tool_by_plugin_id:
                tool_by_plugin_id[pid.strip()] = _deepcopy_json(n)

    return {
        "source": source_hint,
        "templates": {**templates, "_tool_by_plugin_id": tool_by_plugin_id},
        "counts": counts,
    }
