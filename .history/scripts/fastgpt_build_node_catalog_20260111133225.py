import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict

from evoagentx.integrations.fastgpt.node_catalog import build_catalog_from_nodes


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
    except Exception:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def _extract_nodes(obj: Any) -> Any:
    if isinstance(obj, dict) and isinstance(obj.get("nodes"), list):
        return obj["nodes"]
    if isinstance(obj, list):
        return obj
    raise ValueError("Input must be a workflow JSON (dict with nodes[]) or a nodes list")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build FastGPT node catalog from a workflow/nodes JSON (no edges needed).")
    ap.add_argument("--in", dest="inp", required=True, help="Path to workflow JSON (contains nodes[]) or nodes list JSON")
    ap.add_argument("--out", default=os.getenv("FASTGPT_NODE_CATALOG_PATH") or ".fastgpt_knowledge/node_catalog.json")
    ap.add_argument("--source", default=None, help="Optional source hint string")
    args = ap.parse_args()

    inp = Path(args.inp)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    obj = _read_json(inp)
    nodes = _extract_nodes(obj)
    if not isinstance(nodes, list):
        raise SystemExit("nodes must be a list")

    catalog: Dict[str, Any] = build_catalog_from_nodes(nodes=nodes, source_hint=args.source or str(inp.resolve()))
    out.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(out.resolve()))


if __name__ == "__main__":
    main()
