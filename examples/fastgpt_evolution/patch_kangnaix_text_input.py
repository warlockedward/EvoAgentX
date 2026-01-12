import argparse
import json
import os
from typing import Any, Dict


START_NODE_ID = "448745"
READFILES_NODE_ID = "hhO7ASfp8h21URWY"


def _load(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def _save(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _patch_content_extract_content(workflow: Dict[str, Any]) -> int:
    count = 0
    for n in workflow.get("nodes") or []:
        if not isinstance(n, dict):
            continue
        if n.get("flowNodeType") != "contentExtract":
            continue
        for inp in n.get("inputs") or []:
            if not isinstance(inp, dict):
                continue
            if inp.get("key") == "content" and inp.get("value") == [READFILES_NODE_ID, "system_text"]:
                inp["value"] = [START_NODE_ID, "userChatInput"]
                count += 1
    return count


def _remove_readfiles_node_and_edges(workflow: Dict[str, Any]) -> None:
    workflow["nodes"] = [n for n in (workflow.get("nodes") or []) if not (isinstance(n, dict) and n.get("nodeId") == READFILES_NODE_ID)]
    workflow["edges"] = [
        e
        for e in (workflow.get("edges") or [])
        if not (isinstance(e, dict) and (e.get("source") == READFILES_NODE_ID or e.get("target") == READFILES_NODE_ID))
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="kangnaix.json")
    ap.add_argument("--out", dest="out", default="kangnaix_text_input.json")
    ap.add_argument("--keep-readfiles", action="store_true")
    args = ap.parse_args()

    wf = _load(args.inp)
    patched = _patch_content_extract_content(wf)
    if not args.keep_readfiles:
        _remove_readfiles_node_and_edges(wf)

    _save(wf, args.out)
    print(f"patched_content_refs={patched}")
    print(os.path.abspath(args.out))


if __name__ == "__main__":
    main()
