import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict

from evoagentx.integrations.fastgpt.workflow_infer import infer_edges_for_workflow


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
    except Exception:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Infer FastGPT workflow edges from node input references.")
    ap.add_argument("--in", dest="inp", required=True, help="Path to FastGPT workflow JSON (must contain nodes[])")
    ap.add_argument("--out", dest="out", default=None, help="Output path. Default: <input>_with_edges.json")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing edges list")
    ap.add_argument("--infer-ifelse-branches", action="store_true", help="Infer extra IF/ELSE branch edges for ifElseNode")
    args = ap.parse_args()

    inp = Path(args.inp)
    obj = _read_json(inp)
    if not isinstance(obj, dict) or not isinstance(obj.get("nodes"), list):
        raise SystemExit("Input must be a workflow JSON object with nodes[]")

    if not args.overwrite and isinstance(obj.get("edges"), list) and obj["edges"]:
        raise SystemExit("edges already exists and is non-empty; pass --overwrite to replace")

    obj = infer_edges_for_workflow(
        obj,
        overwrite=True,
        connect_orphans_to_start=True,
        infer_ifelse_branches=args.infer_ifelse_branches,
        apply_fixup=True,
    )

    out_path = Path(args.out) if args.out else inp.with_name(inp.stem + "_with_edges.json")
    _write_json(out_path, obj)
    os.write(1, (str(out_path.resolve()) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
