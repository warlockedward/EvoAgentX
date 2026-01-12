import json
import os
import sys

from evoagentx.integrations.fastgpt.adapter import EvoToFastGPTAdapter
from evoagentx.integrations.fastgpt.workflow_fixup import fixup_fastgpt_workflow


def main() -> None:
    evo_path = sys.argv[1] if len(sys.argv) > 1 else os.getenv("EVO_GRAPH_PATH") or "evo_graph.json"
    out_path = sys.argv[2] if len(sys.argv) > 2 else os.getenv("FASTGPT_WORKFLOW_PATH") or "fastgpt_workflow.json"

    with open(evo_path, "r", encoding="utf-8") as f:
        evo_graph = json.load(f)

    adapter = EvoToFastGPTAdapter(evo_graph)
    fastgpt = fixup_fastgpt_workflow(adapter.transform())

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(fastgpt, f, indent=2, ensure_ascii=False)

    os.write(1, f"Wrote {os.path.abspath(out_path)}\n".encode("utf-8"))


if __name__ == "__main__":
    main()
