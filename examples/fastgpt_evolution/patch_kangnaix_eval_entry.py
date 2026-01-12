import argparse
import json
import os
from typing import Any, Dict, List


START_NODE_ID = "448745"
IFELSE_NODE_ID = "vENG9G2YPzr674wJ"
PIPELINE_ENTRY_NODE_ID = "xmO8CzYXNjbnGeaj"


def _load(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def _save(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _patch_ifelse_condition(workflow: Dict[str, Any]) -> bool:
    for n in workflow.get("nodes") or []:
        if not isinstance(n, dict):
            continue
        if n.get("nodeId") != IFELSE_NODE_ID:
            continue
        inputs = n.get("inputs") or []
        for inp in inputs:
            if not isinstance(inp, dict) or inp.get("key") != "ifElseList":
                continue
            lst = inp.get("value") or []
            if not lst or not isinstance(lst, list):
                continue
            first = lst[0] if lst else None
            if not isinstance(first, dict):
                continue
            cond_list = first.get("list") or []
            if not cond_list or not isinstance(cond_list, list):
                continue
            item0 = cond_list[0] if cond_list else None
            if not isinstance(item0, dict):
                continue
            item0["variable"] = [START_NODE_ID, "userChatInput"]
            item0["condition"] = "isNotEmpty"
            item0["valueType"] = "input"
            return True
    return False


def _ensure_if_edge(workflow: Dict[str, Any]) -> None:
    edges: List[Dict[str, Any]] = workflow.get("edges") or []
    if not isinstance(edges, list):
        edges = []
        workflow["edges"] = edges

    for e in edges:
        if (
            isinstance(e, dict)
            and e.get("source") == IFELSE_NODE_ID
            and e.get("sourceHandle") == f"{IFELSE_NODE_ID}-source-IF"
        ):
            e["target"] = PIPELINE_ENTRY_NODE_ID
            e["targetHandle"] = f"{PIPELINE_ENTRY_NODE_ID}-target-left"
            return

    edges.append(
        {
            "source": IFELSE_NODE_ID,
            "target": PIPELINE_ENTRY_NODE_ID,
            "sourceHandle": f"{IFELSE_NODE_ID}-source-IF",
            "targetHandle": f"{PIPELINE_ENTRY_NODE_ID}-target-left",
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="kangnaix_text_input.json")
    ap.add_argument("--out", dest="out", default="kangnaix_eval_text.json")
    args = ap.parse_args()

    wf = _load(args.inp)
    ok = _patch_ifelse_condition(wf)
    if not ok:
        raise SystemExit(f"ifElse node not found: {IFELSE_NODE_ID}")
    _ensure_if_edge(wf)
    _save(wf, args.out)
    print(os.path.abspath(args.out))


if __name__ == "__main__":
    main()

