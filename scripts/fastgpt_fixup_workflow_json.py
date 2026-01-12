import argparse
import json
from pathlib import Path
from typing import Any, Dict

from evoagentx.integrations.fastgpt.workflow_fixup import fixup_fastgpt_workflow


def main() -> None:
    ap = argparse.ArgumentParser(description="Fix up FastGPT workflow JSON for import (handles, loop nesting).")
    ap.add_argument("--in", dest="inp", required=True, help="Path to FastGPT workflow JSON")
    ap.add_argument("--out", default=None, help="Output path. Default: overwrite --in")
    args = ap.parse_args()

    inp = Path(args.inp)
    out = Path(args.out) if args.out else inp
    obj: Dict[str, Any] = json.loads(inp.read_text(encoding="utf-8", errors="replace"))
    fixed = fixup_fastgpt_workflow(obj)
    out.write_text(json.dumps(fixed, ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(out.resolve()))


if __name__ == "__main__":
    main()

