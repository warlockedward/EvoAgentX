import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


@dataclass(frozen=True)
class _Cmd:
    title: str
    argv: List[str]


def _run(argv: List[str]) -> Tuple[int, str]:
    env = dict(os.environ)
    env["PYTHONWARNINGS"] = "ignore"
    p = subprocess.run(argv, capture_output=True, text=True, check=False, env=env)
    out = (p.stdout or "") + (p.stderr or "")
    return int(p.returncode), out.strip()


def _format_block(title: str, cmd: List[str], text: str) -> str:
    cmd_line = " ".join(cmd)
    return "\n".join(
        [
            f"### {title}",
            "",
            "```bash",
            cmd_line,
            "```",
            "",
            "```text",
            text.rstrip(),
            "```",
            "",
        ]
    )


def _generate_section(cmds: List[_Cmd]) -> str:
    blocks = []
    py = sys.executable
    for c in cmds:
        rc, out = _run([py, "-W", "ignore", *c.argv])
        if not out:
            out = f"(no output, exit_code={rc})"
        blocks.append(_format_block(c.title, [py, "-W", "ignore", *c.argv], out))
    return "\n".join(blocks).rstrip() + "\n"


def _replace_between_markers(text: str, begin: str, end: str, replacement: str) -> str:
    pattern = re.compile(
        rf"({re.escape(begin)}\n)(.*?)(\n{re.escape(end)})",
        re.DOTALL,
    )
    m = pattern.search(text)
    if not m:
        if not text.endswith("\n"):
            text += "\n"
        return text + "\n" + begin + "\n" + replacement + end + "\n"
    return text[: m.start(2)] + replacement + text[m.end(2) :]


def main() -> None:
    repo_root = Path(os.getcwd())
    readme = repo_root / "README-FastGPT.md"
    if not readme.is_file():
        raise SystemExit(f"README not found: {readme}")

    cmds = [
        _Cmd("工作流生成：generate_fastgpt_workflow_quickstart.py --help", ["generate_fastgpt_workflow_quickstart.py", "--help"]),
        _Cmd("工作流恢复：resume_fastgpt_workflow_from_evo_graph.py --help", ["resume_fastgpt_workflow_from_evo_graph.py", "--help"]),
        _Cmd("工作流校验：validate_fastgpt_workflow_json.py --help", ["validate_fastgpt_workflow_json.py", "--help"]),
        _Cmd("知识刷新：scripts/fastgpt_refresh_knowledge.py --help", ["scripts/fastgpt_refresh_knowledge.py", "--help"]),
        _Cmd("节点模板库：scripts/fastgpt_build_node_catalog.py --help", ["scripts/fastgpt_build_node_catalog.py", "--help"]),
        _Cmd("审计对账：scripts/fastgpt_audit_workflow_elements.py --help", ["scripts/fastgpt_audit_workflow_elements.py", "--help"]),
        _Cmd("评估：examples/fastgpt_evolution/fastgpt_eval.py --help", ["examples/fastgpt_evolution/fastgpt_eval.py", "--help"]),
        _Cmd("Prompt 自进化：fastgpt_prompt_evolve.py --help", ["examples/fastgpt_evolution/fastgpt_prompt_evolve.py", "--help"]),
        _Cmd("结构/参数自进化：fastgpt_structure_evolve.py --help", ["examples/fastgpt_evolution/fastgpt_structure_evolve.py", "--help"]),
        _Cmd("kangnaix patch：patch_kangnaix_text_input.py --help", ["examples/fastgpt_evolution/patch_kangnaix_text_input.py", "--help"]),
        _Cmd("kangnaix patch：patch_kangnaix_eval_entry.py --help", ["examples/fastgpt_evolution/patch_kangnaix_eval_entry.py", "--help"]),
    ]

    begin = "<!-- BEGIN AUTO CLI HELP -->"
    end = "<!-- END AUTO CLI HELP -->"
    generated = _generate_section(cmds)

    original = readme.read_text(encoding="utf-8", errors="replace")
    updated = _replace_between_markers(original, begin, end, generated)
    readme.write_text(updated, encoding="utf-8")
    print(str(readme.resolve()))


if __name__ == "__main__":
    main()
