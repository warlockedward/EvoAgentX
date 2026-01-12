import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Set, Tuple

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
    ap.add_argument("--catalog-out", default=".fastgpt_knowledge/node_catalog.json", help="Output node catalog path")
    ap.add_argument("--audit-out", default="fastgpt_audit_report.json", help="Output audit report path")

    args = ap.parse_args()

    print("Starting FastGPT Workflow Demo...")

    if args.prepare_export:
        inp = Path(args.prepare_export)
        wf = _read_json(inp)
        if not isinstance(wf, dict) or not isinstance(wf.get("nodes"), list):
            raise ValueError("prepare-export input must be a workflow JSON with nodes[]")

        openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()
        llm = None
        if args.llm_plan_edges:
            if not openai_key:
                raise ValueError("OPENAI_API_KEY is required when --llm-plan-edges is enabled")
            openai_config = OpenAILLMConfig(
                model=os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
                openai_key=openai_key,
                stream=True,
                output_response=True,
            )
            llm = OpenAILLM(config=openai_config)

        if args.llm_plan_edges:
            wf2: Dict[str, Any] = plan_edges_with_llm(wf, llm=llm, temperature=0.0)
        else:
            wf2 = infer_edges_for_workflow(
                wf,
                overwrite=True,
                connect_orphans_to_start=True,
                infer_ifelse_branches=args.infer_ifelse_branches,
                apply_fixup=True,
            )

        out_path = Path(args.out)
        _write_json(out_path, wf2)
        print(f"Prepared workflow written to: {out_path}")

        nodes = [n for n in (wf2.get("nodes") or []) if isinstance(n, dict)]
        catalog_obj = build_catalog_from_nodes(nodes=nodes, source_hint=str(inp.resolve()))
        catalog_out = Path(args.catalog_out)
        _write_json(catalog_out, catalog_obj)
        os.environ["FASTGPT_NODE_CATALOG_PATH"] = str(catalog_out.resolve())
        print(f"Node catalog written to: {catalog_out}")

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
        return

    goal = args.goal or "Create a FastGPT workflow that receives a user query, searches knowledge base, and answers it."
    print(f"Goal: {goal}")

    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not set; LLM-based generation will likely fail.")

    # 生成 EvoAgentX Workflow Graph (LLM-based)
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
        generator = WorkFlowGenerator(llm=llm)
        
        print("Generating Workflow Graph (this may take a few seconds)...")
        # Generate a standard EvoAgentX graph. 
        # The adapter will handle the conversion to FastGPT-specific structure.
        workflow_graph = generator.generate_workflow(goal=goal, target_platform="fastgpt")
        
        print(f"Generated Evo Graph with {len(workflow_graph.nodes)} nodes.")
        for node in workflow_graph.nodes:
            print(f" - Node: {node.name} (Type: {node.type or 'task'})")

        # 4. 导出为 FastGPT JSON
        print("Exporting to FastGPT JSON...")
        fastgpt_json = export_fastgpt_workflow(
            workflow_graph, 
            default_model=args.default_model,
            include_user_guide=args.include_user_guide,
            deterministic_ids=args.deterministic_ids,
        )
        
        # 5. 保存结果
        out_path = Path(args.out)
        _write_json(out_path, fastgpt_json)
            
        print(f"Successfully exported FastGPT workflow to {out_path}")
        print(f"JSON Stats - Nodes: {len(fastgpt_json.get('nodes', []))}, Edges: {len(fastgpt_json.get('edges', []))}")
        
    except Exception as e:
        print(f"Error during execution: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
