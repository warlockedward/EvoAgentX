import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from evoagentx.workflow import WorkFlowGenerator
from evoagentx.models import OpenAILLMConfig, OpenAILLM
from evoagentx.integrations.fastgpt import export_fastgpt_workflow
from evoagentx.integrations.fastgpt.node_catalog import FastGPTNodeCatalog, build_catalog_from_nodes
from evoagentx.integrations.fastgpt.workflow_infer import infer_edges_for_workflow
from evoagentx.integrations.fastgpt.workflow_llm_plan import plan_edges_with_llm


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


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _attach_llm_tracer(
    *,
    llm: Any,
    trace_dir: Optional[Path],
    print_full: bool,
) -> None:
    if llm is None:
        return
    if not hasattr(llm, "generate"):
        return

    trace_dir_path = None
    if trace_dir is not None:
        trace_dir_path = trace_dir
        trace_dir_path.mkdir(parents=True, exist_ok=True)

    counter = {"i": 0}
    orig_generate = llm.generate

    def _dump(record: Dict[str, Any]) -> None:
        counter["i"] += 1
        idx = counter["i"]
        if trace_dir_path is None:
            sys.stdout.write(
                f"[LLM-TRACE #{idx}] type={record.get('type')} model={record.get('model')} "
                f"prompt_len={record.get('prompt_len')} system_len={record.get('system_len')} "
                f"prompt_sha256={record.get('prompt_sha256')} system_sha256={record.get('system_sha256')}\n"
            )
            return
        out_path = trace_dir_path / f"{idx:04d}_{record.get('type')}.json"
        _write_json(out_path, record)
        sys.stdout.write(f"[LLM-TRACE #{idx}] wrote {out_path}\n")

    def traced_generate(*args, **kwargs):
        system_message = kwargs.get("system_message")
        prompt = kwargs.get("prompt")
        messages = kwargs.get("messages")
        system_text = system_message if isinstance(system_message, str) else json.dumps(system_message, ensure_ascii=False) if system_message is not None else ""
        prompt_text = prompt if isinstance(prompt, str) else json.dumps(prompt, ensure_ascii=False) if prompt is not None else ""
        rec: Dict[str, Any] = {
            "type": "generate",
            "model": getattr(getattr(llm, "config", None), "model", None),
            "system_len": len(system_text),
            "prompt_len": len(prompt_text),
            "system_sha256": _sha256_text(system_text) if system_text else None,
            "prompt_sha256": _sha256_text(prompt_text) if prompt_text else None,
        }
        if print_full and trace_dir_path is not None:
            rec["system_message"] = system_message
            rec["prompt"] = prompt
            rec["messages"] = messages
            rec["kwargs"] = {k: v for k, v in kwargs.items() if k not in {"openai_key"}}
        _dump(rec)
        return orig_generate(*args, **kwargs)

    llm.generate = traced_generate

def main():
    ap = argparse.ArgumentParser(description="One-shot FastGPT workflow generator / completer.")
    ap.add_argument("--goal", default=None, help="Goal for LLM-first Evo workflow generation")
    ap.add_argument("--out", default="fastgpt_workflow_export.json", help="Output workflow JSON path")
    ap.add_argument("--default-model", default="gpt-4o", help="Default model written into exported workflow")
    ap.add_argument("--include-user-guide", action="store_true", help="Include userGuide node in exported workflow")
    ap.add_argument("--deterministic-ids", action="store_true", help="Deterministic nodeId in exported workflow")

    ap.add_argument("--prepare-export", default=None, help="Path to a FastGPT-exported workflow JSON to complete")
    ap.add_argument("--infer-ifelse-branches", action="store_true", help="Infer IF/ELSE branch edges when preparing export")
    ap.add_argument("--llm-plan-edges", action="store_true", help="Use LLM to plan edges when preparing export")
    ap.add_argument("--no-llm-plan-edges", action="store_true", help="Disable LLM edge planning (force deterministic inference)")
    ap.add_argument("--edge-examples", action="append", default=[], help="Reference workflow JSON path (repeatable)")
    ap.add_argument("--no-edge-examples", action="store_true", help="Disable auto reference edge examples")
    ap.add_argument("--hitl-dir", default=None, help="Write intermediate artifacts to this directory")
    ap.add_argument("--hitl-pause", action="store_true", help="Pause between key steps for manual review")
    ap.add_argument("--trace-llm-prompts", action="store_true", help="Trace LLM prompts (writes to hitl dir if set)")
    ap.add_argument("--trace-llm-full", action="store_true", help="Write full prompts to files (requires hitl dir)")
    ap.add_argument("--resume", default=None, help="Resume from a HITL directory (reads prepared artifacts)")
    ap.add_argument("--catalog-out", default=".fastgpt_knowledge/node_catalog.json", help="Output node catalog path")
    ap.add_argument("--audit-out", default="fastgpt_audit_report.json", help="Output audit report path")

    args = ap.parse_args()

    print("Starting FastGPT Workflow Demo...")

    if args.trace_llm_full and not args.hitl_dir:
        raise ValueError("--trace-llm-full requires --hitl-dir")

    def _default_edge_examples() -> list[Path]:
        if args.no_edge_examples:
            return []
        cands = [
            Path("标准库问答助手_副本.json"),
            Path("康乃馨【现场版】.json"),
            Path("k8s自动巡检_副本.json"),
        ]
        return [p for p in cands if p.exists()]

    def _reference_edge_patterns(paths: list[Path]) -> list[dict]:
        pats: list[dict] = []
        for p in paths:
            try:
                obj = _read_json(p)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            nodes = obj.get("nodes") or []
            edges = obj.get("edges") or []
            if not isinstance(nodes, list) or not isinstance(edges, list):
                continue
            by_id: Dict[str, Dict[str, Any]] = {}
            for n in nodes:
                if isinstance(n, dict) and isinstance(n.get("nodeId"), str):
                    by_id[n["nodeId"]] = n
            samples: list[dict] = []
            for e in edges[:80]:
                if not isinstance(e, dict):
                    continue
                sid = e.get("source")
                tid = e.get("target")
                if not isinstance(sid, str) or not isinstance(tid, str):
                    continue
                sn = by_id.get(sid, {})
                tn = by_id.get(tid, {})
                sh = e.get("sourceHandle") if isinstance(e.get("sourceHandle"), str) else ""
                th = e.get("targetHandle") if isinstance(e.get("targetHandle"), str) else ""
                samples.append(
                    {
                        "source_flowNodeType": sn.get("flowNodeType"),
                        "target_flowNodeType": tn.get("flowNodeType"),
                        "condition": e.get("condition"),
                        "sourceHandle_suffix": sh.split(sid, 1)[-1] if sh.startswith(sid) else sh,
                        "targetHandle_suffix": th.split(tid, 1)[-1] if th.startswith(tid) else th,
                    }
                )
            pats.append({"path": str(p), "samples": samples})
        return pats

    def _pause(tag: str) -> None:
        if not args.hitl_pause:
            return
        input(f"[HITL] {tag}. Press Enter to continue...")

    def _hitl_path(name: str) -> Optional[Path]:
        if not args.hitl_dir:
            return None
        d = Path(args.hitl_dir)
        d.mkdir(parents=True, exist_ok=True)
        return d / name

    def _maybe_write_hitl(name: str, obj: Any) -> None:
        p = _hitl_path(name)
        if p is None:
            return
        _write_json(p, obj)

    if args.resume:
        d = Path(args.resume)
        wf_path = d / "fastgpt_workflow.json"
        if not wf_path.exists():
            raise ValueError(f"Missing {wf_path}")
        wf2 = _read_json(wf_path)
        if not isinstance(wf2, dict) or not isinstance(wf2.get("nodes"), list):
            raise ValueError("Invalid fastgpt_workflow.json in resume dir")
        out_path = Path(args.out)
        _write_json(out_path, wf2)
        print(f"Resumed workflow written to: {out_path}")
        nodes = [n for n in (wf2.get("nodes") or []) if isinstance(n, dict)]
        catalog_obj = build_catalog_from_nodes(nodes=nodes, source_hint=str(d.resolve()))
        catalog_out = Path(args.catalog_out)
        _write_json(catalog_out, catalog_obj)
        os.environ["FASTGPT_NODE_CATALOG_PATH"] = str(catalog_out.resolve())
        ft, pid = _extract_flow_node_types_and_plugins(wf2)
        supported = set(FastGPTNodeCatalog().load().supported_flow_node_types())
        report = {
            "inputs": {
                "workflow_in": str(wf_path.resolve()),
                "workflow_out": str(out_path.resolve()),
                "node_catalog_out": str(catalog_out.resolve()),
            },
            "observed": {"flowNodeTypes": sorted(ft), "pluginIds": sorted(pid)},
            "adapter": {"missing_flowNodeTypes_observed": sorted(ft - supported)},
            "node_catalog": FastGPTNodeCatalog().load().audit_against_documentation(),
        }
        audit_out = Path(args.audit_out)
        _write_json(audit_out, report)
        print(f"Node catalog written to: {catalog_out}")
        print(f"Audit report written to: {audit_out}")
        return

    if args.prepare_export:
        inp = Path(args.prepare_export)
        wf = _read_json(inp)
        if not isinstance(wf, dict) or not isinstance(wf.get("nodes"), list):
            raise ValueError("prepare-export input must be a workflow JSON with nodes[]")

        openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()
        llm = None
        llm_first = bool(openai_key) and not args.no_llm_plan_edges
        if args.llm_plan_edges:
            llm_first = True
        if llm_first and not openai_key:
            llm_first = False
        if args.llm_plan_edges and not openai_key:
            raise ValueError("OPENAI_API_KEY is required when --llm-plan-edges is enabled")
        if llm_first:
            openai_config = OpenAILLMConfig(
                model=os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
                openai_key=openai_key,
                stream=True,
                output_response=True,
            )
            llm = OpenAILLM(config=openai_config)
            if args.trace_llm_prompts:
                trace_dir = _hitl_path("llm_traces")
                _attach_llm_tracer(llm=llm, trace_dir=trace_dir, print_full=args.trace_llm_full)
        ref_paths = [Path(p) for p in (args.edge_examples or [])]
        if not ref_paths:
            ref_paths = _default_edge_examples()
        if ref_paths:
            print("Using edge examples as reference:")
            for p in ref_paths:
                print(f" - {p}")
        ref_patterns = _reference_edge_patterns(ref_paths)

        _maybe_write_hitl("input_export.json", wf)
        _pause("Loaded export JSON")

        if llm_first:
            try:
                seed_edges = wf.get("edges") if isinstance(wf.get("edges"), list) else None
                wf2 = plan_edges_with_llm(wf, llm=llm, temperature=0.0, seed_edges=seed_edges, reference_edge_patterns=ref_patterns)
            except Exception as e:
                print(f"Warning: LLM edge planning failed, fallback to deterministic inference: {e}")
                wf2 = infer_edges_for_workflow(
                    wf,
                    overwrite=True,
                    connect_orphans_to_start=True,
                    infer_ifelse_branches=args.infer_ifelse_branches,
                    apply_fixup=True,
                )
        else:
            wf2 = infer_edges_for_workflow(
                wf,
                overwrite=True,
                connect_orphans_to_start=True,
                infer_ifelse_branches=args.infer_ifelse_branches,
                apply_fixup=True,
            )
        _maybe_write_hitl("fastgpt_workflow.json", wf2)
        _pause("Planned edges and fixed up workflow")

        out_path = Path(args.out)
        _write_json(out_path, wf2)
        print(f"Prepared workflow written to: {out_path}")

        nodes = [n for n in (wf2.get("nodes") or []) if isinstance(n, dict)]
        catalog_obj = build_catalog_from_nodes(nodes=nodes, source_hint=str(inp.resolve()))
        catalog_out = Path(args.catalog_out)
        _write_json(catalog_out, catalog_obj)
        os.environ["FASTGPT_NODE_CATALOG_PATH"] = str(catalog_out.resolve())
        print(f"Node catalog written to: {catalog_out}")
        _maybe_write_hitl("node_catalog.json", catalog_obj)
        _pause("Built node catalog")

        ft, pid = _extract_flow_node_types_and_plugins(wf2)
        supported = set(FastGPTNodeCatalog().load().supported_flow_node_types())
        report = {
            "inputs": {
                "workflow_in": str(inp.resolve()),
                "workflow_out": str(out_path.resolve()),
                "node_catalog_out": str(catalog_out.resolve()),
            },
            "observed": {"flowNodeTypes": sorted(ft), "pluginIds": sorted(pid)},
            "adapter": {"missing_flowNodeTypes_observed": sorted(ft - supported)},
            "node_catalog": FastGPTNodeCatalog().load().audit_against_documentation(),
        }
        audit_out = Path(args.audit_out)
        _write_json(audit_out, report)
        print(f"Audit report written to: {audit_out}")
        _maybe_write_hitl("audit_report.json", report)
        return

    goal = args.goal or "Create a FastGPT workflow that receives a user query, searches knowledge base, and answers it."
    print(f"Goal: {goal}")

    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not set; LLM-based generation will likely fail.")

    try:
        print("Initializing LLM and Generator...")
        OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
        openai_config = OpenAILLMConfig(
            model=os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
            openai_key=OPENAI_API_KEY,
            stream=True,
            output_response=True,
        )
        llm = OpenAILLM(config=openai_config)
        if args.trace_llm_prompts:
            trace_dir = _hitl_path("llm_traces")
            _attach_llm_tracer(llm=llm, trace_dir=trace_dir, print_full=args.trace_llm_full)
        generator = WorkFlowGenerator(llm=llm)
        
        print("Generating Workflow Graph (this may take a few seconds)...")
        workflow_graph = generator.generate_workflow(goal=goal, target_platform="fastgpt")
        _maybe_write_hitl("evo_graph.json", workflow_graph.to_dict())
        _pause("Generated EvoGraph (edit evo_graph.json if needed)")
        if args.hitl_dir:
            edited = _read_json(Path(args.hitl_dir) / "evo_graph.json")
            if isinstance(edited, dict) and "nodes" in edited and "edges" in edited:
                from evoagentx.workflow.workflow_graph import WorkFlowGraph

                workflow_graph = WorkFlowGraph.from_dict(edited)
        
        print(f"Generated Evo Graph with {len(workflow_graph.nodes)} nodes.")
        for node in workflow_graph.nodes:
            print(f" - Node: {node.name} (Type: {node.type or 'task'})")

        print("Exporting to FastGPT JSON...")
        fastgpt_json = export_fastgpt_workflow(
            workflow_graph, 
            default_model=args.default_model,
            include_user_guide=args.include_user_guide,
            deterministic_ids=args.deterministic_ids,
        )
        _maybe_write_hitl("fastgpt_workflow_seed.json", fastgpt_json)
        _pause("Exported FastGPT workflow (seed)")

        openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()
        llm_first_edges = bool(openai_key) and not args.no_llm_plan_edges
        if args.llm_plan_edges:
            llm_first_edges = True
        if llm_first_edges and not openai_key:
            llm_first_edges = False
        ref_paths = [Path(p) for p in (args.edge_examples or [])]
        if not ref_paths:
            ref_paths = _default_edge_examples()
        if ref_paths:
            print("Using edge examples as reference:")
            for p in ref_paths:
                print(f" - {p}")
        ref_patterns = _reference_edge_patterns(ref_paths)
        if llm_first_edges:
            try:
                llm2 = llm
                wf3 = plan_edges_with_llm(
                    fastgpt_json,
                    llm=llm2,
                    temperature=0.0,
                    seed_edges=fastgpt_json.get("edges") if isinstance(fastgpt_json.get("edges"), list) else None,
                    reference_edge_patterns=ref_patterns,
                )
                fastgpt_json = wf3
            except Exception as e:
                print(f"Warning: LLM edge planning (post-export) failed, keeping exported edges: {e}")

        _maybe_write_hitl("fastgpt_workflow.json", fastgpt_json)
        _pause("Final FastGPT workflow ready (edit fastgpt_workflow.json if needed)")
        if args.hitl_dir:
            edited_wf = _read_json(Path(args.hitl_dir) / "fastgpt_workflow.json")
            if isinstance(edited_wf, dict) and isinstance(edited_wf.get("nodes"), list):
                fastgpt_json = edited_wf

        out_path = Path(args.out)
        _write_json(out_path, fastgpt_json)
            
        print(f"Successfully exported FastGPT workflow to {out_path}")
        print(f"JSON Stats - Nodes: {len(fastgpt_json.get('nodes', []))}, Edges: {len(fastgpt_json.get('edges', []))}")

        nodes = [n for n in (fastgpt_json.get("nodes") or []) if isinstance(n, dict)]
        catalog_obj = build_catalog_from_nodes(nodes=nodes, source_hint=str(out_path.resolve()))
        catalog_out = Path(args.catalog_out)
        _write_json(catalog_out, catalog_obj)
        os.environ["FASTGPT_NODE_CATALOG_PATH"] = str(catalog_out.resolve())
        ft, pid = _extract_flow_node_types_and_plugins(fastgpt_json)
        supported = set(FastGPTNodeCatalog().load().supported_flow_node_types())
        report = {
            "inputs": {
                "workflow_in": str(out_path.resolve()),
                "workflow_out": str(out_path.resolve()),
                "node_catalog_out": str(catalog_out.resolve()),
            },
            "observed": {"flowNodeTypes": sorted(ft), "pluginIds": sorted(pid)},
            "adapter": {"missing_flowNodeTypes_observed": sorted(ft - supported)},
            "node_catalog": FastGPTNodeCatalog().load().audit_against_documentation(),
        }
        audit_out = Path(args.audit_out)
        _write_json(audit_out, report)
        _maybe_write_hitl("node_catalog.json", catalog_obj)
        _maybe_write_hitl("audit_report.json", report)
        print(f"Node catalog written to: {catalog_out}")
        print(f"Audit report written to: {audit_out}")
        
    except Exception as e:
        print(f"Error during execution: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
