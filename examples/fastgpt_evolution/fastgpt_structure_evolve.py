import argparse
import json
import os
from typing import Any, Dict, List, Tuple

from evoagentx.integrations.fastgpt.workflow_mutate import mutate_chat_history, mutate_retrieval_params


def _load(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _parse_floats(s: str) -> List[float]:
    out = []
    for p in (s or "").split(","):
        p = p.strip()
        if not p:
            continue
        out.append(float(p))
    return out


def _parse_ints(s: str) -> List[int]:
    out = []
    for p in (s or "").split(","):
        p = p.strip()
        if not p:
            continue
        out.append(int(p))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workflow-json", required=True)
    ap.add_argument("--out-dir", default="fastgpt_structure_candidates")
    ap.add_argument("--similarities", default="0.25,0.35,0.45,0.55")
    ap.add_argument("--limits", default="500,1000,1500")
    ap.add_argument("--histories", default="0,3,6,10")
    args = ap.parse_args()

    wf = _load(args.workflow_json)
    os.makedirs(args.out_dir, exist_ok=True)

    variants: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    variants.extend(
        mutate_retrieval_params(
            wf, similarity_values=_parse_floats(args.similarities), limit_values=_parse_ints(args.limits)
        )
    )
    variants.extend(mutate_chat_history(wf, history_values=_parse_ints(args.histories)))

    manifest = {"workflow_json": os.path.abspath(args.workflow_json), "candidates": []}
    for i, (vwf, meta) in enumerate(variants):
        out_path = os.path.join(args.out_dir, f"candidate_{i+1}.workflow.json")
        _save(vwf, out_path)
        manifest["candidates"].append({"index": i + 1, "path": os.path.abspath(out_path), "meta": meta})

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    _save(manifest, manifest_path)
    print(os.path.abspath(manifest_path), flush=True)


if __name__ == "__main__":
    main()

