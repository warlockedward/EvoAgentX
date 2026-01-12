import argparse
import json
import os

from evoagentx.integrations.fastgpt.knowledge_manager import FastGPTKnowledgeManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh FastGPT workflow knowledge cache for workflow generation.")
    parser.add_argument("--update-upstream", action="store_true", help="git pull .fastgpt_upstream before indexing docs")
    parser.add_argument("--max-chars", type=int, default=12000, help="max chars for preview output")
    args = parser.parse_args()

    mgr = FastGPTKnowledgeManager()
    result = mgr.refresh(update_upstream=args.update_upstream)
    preview = mgr.load_prompt_context(max_chars=args.max_chars)

    os.write(1, (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    if preview:
        os.write(1, ("\n--- prompt preview ---\n" + preview + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()

