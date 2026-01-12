import argparse
import json
from pathlib import Path
from typing import Any, Dict

from evoagentx.models import build_openai_llm_from_env
from evoagentx.integrations.fastgpt.workflow_llm_plan import plan_edges_with_llm


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
    except Exception:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Plan FastGPT workflow edges with LLM.")
    ap.add_argument("--in", dest="inp", required=True, help="Input workflow JSON (nodes required)")
    ap.add_argument("--out", dest="out", default=None, help="Output workflow JSON")
    ap.add_argument("--model", default="gpt-4o-mini", help="LLM model for planning")
    ap.add_argument("--max-nodes", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    inp = Path(args.inp)
    wf = _read_json(inp)
    if not isinstance(wf, dict) or not isinstance(wf.get("nodes"), list):
        raise SystemExit("Input must be a workflow JSON object with nodes[]")

    llm = build_openai_llm_from_env(model_default=args.model, temperature=args.temperature, load_env=True)
    wf2: Dict[str, Any] = plan_edges_with_llm(wf, llm=llm, max_nodes=args.max_nodes, temperature=args.temperature)

    out_path = Path(args.out) if args.out else inp.with_name(inp.stem + "_llm_edges.json")
    _write_json(out_path, wf2)
    print(str(out_path.resolve()))


if __name__ == "__main__":
    main()

