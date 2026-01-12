from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple


def fixup_fastgpt_workflow(data: Dict[str, Any]) -> Dict[str, Any]:
    nodes = data.get("nodes")
    edges = data.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        return data

    by_id: Dict[str, Dict[str, Any]] = {}
    by_name: Dict[str, str] = {}
    for n in nodes:
        if not isinstance(n, dict):
            continue
        nid = n.get("nodeId")
        name = n.get("name")
        if isinstance(nid, str) and nid:
            by_id[nid] = n
        if isinstance(name, str) and name and isinstance(nid, str) and nid:
            by_name[name] = nid

    def _resolve_name_ref(v: Any) -> Any:
        if not isinstance(v, str):
            return v
        s = v.strip()
        m = re.match(r"^__name:(.+?)__$", s)
        if m:
            s = m.group(1).strip()
        m = re.match(r"^name:(.+)$", s)
        if m:
            s = m.group(1).strip()
        return by_name.get(s) or v

    for n in nodes:
        if not isinstance(n, dict):
            continue
        if "parentNodeId" in n:
            n["parentNodeId"] = _resolve_name_ref(n.get("parentNodeId"))
        ins = n.get("inputs")
        if not isinstance(ins, list):
            continue
        for inp in ins:
            if not isinstance(inp, dict):
                continue
            if inp.get("key") != "childrenNodeIdList":
                continue
            v = inp.get("value")
            if isinstance(v, list):
                inp["value"] = [_resolve_name_ref(x) for x in v]

    for n in nodes:
        if not isinstance(n, dict) or n.get("flowNodeType") != "loop":
            continue
        loop_id = n.get("nodeId")
        if not isinstance(loop_id, str) or not loop_id:
            continue
        child_ids: List[str] = []
        for inp in n.get("inputs") or []:
            if isinstance(inp, dict) and inp.get("key") == "childrenNodeIdList":
                v = inp.get("value")
                if isinstance(v, list):
                    child_ids = [x for x in v if isinstance(x, str) and x in by_id]
                break
        for cid in child_ids:
            child = by_id.get(cid)
            if isinstance(child, dict) and not child.get("parentNodeId"):
                child["parentNodeId"] = loop_id

    def _normalize_branch(cond: Any) -> Optional[str]:
        if cond is None:
            return None
        if isinstance(cond, bool):
            return "IF" if cond else "ELSE"
        if isinstance(cond, int):
            return f"option{cond}"
        if not isinstance(cond, str):
            return None
        s = cond.strip()
        if not s:
            return None
        low = s.lower()
        if low in {"if", "true", "yes"}:
            return "IF"
        if low in {"else", "false", "no"}:
            return "ELSE"
        m = re.match(r"else\\s*if\\s*(\\d+)", low)
        if m:
            return f"ELSE IF {int(m.group(1))}"
        m = re.match(r"option\\s*(\\d+)", low)
        if m:
            return f"option{int(m.group(1))}"
        return s

    def _user_select_option_keys(node_obj: Dict[str, Any]) -> List[str]:
        keys: List[str] = []
        for inp in node_obj.get("inputs") or []:
            if not isinstance(inp, dict) or inp.get("key") != "userSelectOptions":
                continue
            vals = inp.get("value") or []
            if not isinstance(vals, list):
                continue
            for it in vals:
                if isinstance(it, dict) and isinstance(it.get("key"), str) and it["key"].strip():
                    keys.append(it["key"].strip())
        return keys

    def _ifelse_rule_count(node_obj: Dict[str, Any]) -> int:
        for inp in node_obj.get("inputs") or []:
            if isinstance(inp, dict) and inp.get("key") == "ifElseList":
                v = inp.get("value")
                return len(v) if isinstance(v, list) else 0
        return 0

    for e in edges:
        if not isinstance(e, dict):
            continue
        sid = e.get("source")
        tid = e.get("target")
        if not isinstance(sid, str) or not isinstance(tid, str):
            continue

        if not isinstance(e.get("targetHandle"), str) or not e.get("targetHandle"):
            e["targetHandle"] = f"{tid}-target-left"

        if isinstance(e.get("sourceHandle"), str) and e.get("sourceHandle"):
            continue

        source_node = by_id.get(sid) or {}
        st = source_node.get("flowNodeType")
        cond = e.get("condition")
        b = _normalize_branch(cond)

        if st == "ifElseNode":
            rules = _ifelse_rule_count(source_node)
            allowed: Set[str] = {"IF", "ELSE"}
            for i in range(1, rules):
                allowed.add(f"ELSE IF {i}")
            branch = b or "IF"
            if branch not in allowed:
                branch = "IF"
            e["sourceHandle"] = f"{sid}-source-{branch}"
            continue

        if st == "userSelect":
            keys = _user_select_option_keys(source_node)
            if isinstance(cond, str) and cond.strip():
                chosen = cond.strip()
            else:
                chosen = keys[0] if keys else "option1"
            e["sourceHandle"] = f"{sid}-source-{chosen}"
            continue

        if st == "classifyQuestion":
            e["sourceHandle"] = f"{sid}-source-{b or 'option1'}"
            continue

        if isinstance(b, str) and b.lower() in {"catch", "error"}:
            e["sourceHandle"] = f"{sid}-source_catch-right"
            continue

        e["sourceHandle"] = f"{sid}-source-right"

    return data

