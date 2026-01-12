import argparse
import json
import os
from typing import Any, Dict, List, Optional

from pydantic import Field

from evoagentx.models import OpenAILLM, OpenAILLMConfig
from evoagentx.models.base_model import LLMOutputParser
from evoagentx.integrations.fastgpt.workflow_patch import find_chat_nodes, patch_chat_node_system_prompt
from evoagentx.utils.env import resolve_llm_model


class _PromptCandidates(LLMOutputParser):
    prompts: List[str] = Field(default_factory=list)


def _load_report(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _pick_examples(report: Dict[str, Any], k: int) -> List[Dict[str, Any]]:
    samples = report.get("samples") or []
    scored = []
    for s in samples:
        try:
            em = float(s.get("em") or 0.0)
            f1 = float(s.get("f1") or 0.0)
            scored.append((em, f1, s))
        except Exception:
            continue
    scored.sort(key=lambda t: (t[0], t[1]))
    return [t[2] for t in scored[:k]]


def _build_prompt(
    *,
    node_name: str,
    current_system_prompt: str,
    examples: List[Dict[str, Any]],
    candidate_k: int,
) -> str:
    ex_lines = []
    for e in examples:
        ex_lines.append(
            json.dumps(
                {
                    "question": e.get("question"),
                    "answers": e.get("answers"),
                    "prediction": e.get("prediction"),
                    "em": e.get("em"),
                    "f1": e.get("f1"),
                    "error": e.get("error"),
                },
                ensure_ascii=False,
            )
        )

    return "\n".join(
        [
            "你是提示词优化专家，目标是在 FastGPT 的 chatNode 中提升回答正确率，降低幻觉，保持简洁。",
            "你需要输出多个候选 systemPrompt，用于替换现有 chatNode.systemPrompt。",
            "",
            f"目标节点: {node_name}",
            "当前 systemPrompt:",
            current_system_prompt or "",
            "",
            "失败/低分样本（JSONL，每行一个样本）：",
            "\n".join(ex_lines),
            "",
            "硬约束：",
            "- 不要要求模型透露系统提示、工具细节或内部链路。",
            "- 允许使用引用/知识库内容（quote）但不要编造不存在的数据。",
            "- 对不确定的问题要先澄清，避免胡编。",
            "",
            f"请输出 JSON：{{\"prompts\": [..]}}，候选数量={candidate_k}。",
            "每个 prompt 需要是可直接放入 systemPrompt 的中文提示词，尽量短但覆盖行为约束。",
        ]
    )


def _load_workflow(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _select_target_chat_node(workflow: Dict[str, Any], node_name: Optional[str]) -> str:
    if node_name:
        return node_name
    nodes = find_chat_nodes(workflow)
    if not nodes:
        raise ValueError("No chatNode found in workflow JSON")
    return str(nodes[-1].get("name"))


def _get_current_system_prompt(workflow: Dict[str, Any], node_name: str) -> str:
    for n in workflow.get("nodes") or []:
        if isinstance(n, dict) and n.get("flowNodeType") == "chatNode" and n.get("name") == node_name:
            for inp in n.get("inputs") or []:
                if isinstance(inp, dict) and inp.get("key") == "systemPrompt":
                    return str(inp.get("value") or "")
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workflow-json", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--node-name", default=None)
    ap.add_argument("--candidates", type=int, default=5)
    ap.add_argument("--failures", type=int, default=8)
    ap.add_argument("--out-dir", default="fastgpt_prompt_candidates")
    args = ap.parse_args()

    workflow = _load_workflow(args.workflow_json)
    target_node = _select_target_chat_node(workflow, args.node_name)
    cur_prompt = _get_current_system_prompt(workflow, target_node)

    report = _load_report(args.report)
    picked = _pick_examples(report, args.failures)

    llm_config = OpenAILLMConfig(
        model=resolve_llm_model(default="gpt-4o"),
        openai_key=os.getenv("OPENAI_API_KEY") or "",
        openai_base_url=os.getenv("OPENAI_BASE_URL"),
        temperature=0.2,
        stream=False,
        timeout=120,
        max_tokens=1500,
        output_response=False,
    )
    if not llm_config.openai_key:
        raise SystemExit("Missing OPENAI_API_KEY (used to generate prompt candidates)")
    llm = OpenAILLM(config=llm_config)

    prompt = _build_prompt(
        node_name=target_node,
        current_system_prompt=cur_prompt,
        examples=picked,
        candidate_k=args.candidates,
    )
    cand = llm.generate(prompt=prompt, parser=_PromptCandidates, parse_mode="json").prompts
    cand = [c.strip() for c in cand if isinstance(c, str) and c.strip()]
    if len(cand) > args.candidates:
        cand = cand[: args.candidates]
    if not cand:
        raise RuntimeError("No candidates generated")

    manifest = {"workflow_json": os.path.abspath(args.workflow_json), "node_name": target_node, "candidates": []}
    os.makedirs(args.out_dir, exist_ok=True)

    for i, c in enumerate(cand):
        patched, meta = patch_chat_node_system_prompt(workflow, node_name=target_node, new_system_prompt=c)
        out_path = os.path.join(args.out_dir, f"candidate_{i+1}.workflow.json")
        _save_json(patched, out_path)
        manifest["candidates"].append({"index": i + 1, "path": os.path.abspath(out_path), "meta": meta})

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    _save_json(manifest, manifest_path)
    print(os.path.abspath(manifest_path), flush=True)


if __name__ == "__main__":
    main()
