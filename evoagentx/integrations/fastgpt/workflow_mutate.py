from __future__ import annotations

import copy
from typing import Any, Dict, Iterable, List, Tuple


def _iter_nodes(workflow: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    nodes = workflow.get("nodes") or []
    if not isinstance(nodes, list):
        return []
    return [n for n in nodes if isinstance(n, dict)]


def mutate_retrieval_params(
    workflow: Dict[str, Any],
    *,
    similarity_values: List[float],
    limit_values: List[int],
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    out: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for sim in similarity_values:
        for lim in limit_values:
            wf = copy.deepcopy(workflow)
            changed = False
            for n in _iter_nodes(wf):
                if n.get("flowNodeType") != "datasetSearchNode":
                    continue
                inputs = n.get("inputs") or []
                for inp in inputs:
                    if not isinstance(inp, dict):
                        continue
                    if inp.get("key") == "similarity":
                        inp["value"] = float(sim)
                        changed = True
                    elif inp.get("key") == "limit":
                        inp["value"] = int(lim)
                        changed = True
            if changed:
                out.append((wf, {"mutator": "retrieval_params", "similarity": sim, "limit": lim}))
    return out


def mutate_chat_history(
    workflow: Dict[str, Any],
    *,
    history_values: List[int],
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    out: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for hv in history_values:
        wf = copy.deepcopy(workflow)
        changed = False
        for n in _iter_nodes(wf):
            if n.get("flowNodeType") != "chatNode":
                continue
            inputs = n.get("inputs") or []
            for inp in inputs:
                if isinstance(inp, dict) and inp.get("key") == "history":
                    inp["value"] = int(hv)
                    changed = True
        if changed:
            out.append((wf, {"mutator": "chat_history", "history": hv}))
    return out

