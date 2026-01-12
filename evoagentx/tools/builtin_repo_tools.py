import os
import subprocess
from typing import List

from .tool import Tool, Toolkit


def _repo_root() -> str:
    return os.path.realpath(os.getcwd())


def _safe_path(path: str) -> str:
    root = _repo_root()
    full = os.path.realpath(os.path.join(root, path)) if not os.path.isabs(path) else os.path.realpath(path)
    if not full.startswith(root + os.sep) and full != root:
        raise ValueError("Path is outside repo root")
    return full


class RepoRipgrep(Tool):
    name: str = "repo_ripgrep"
    description: str = "Search repository files using ripgrep and return matched lines."
    inputs: dict = {
        "query": {"type": "string", "description": "Ripgrep pattern or plain text"},
        "path": {"type": "string", "description": "Relative path inside repo root"},
        "max_results": {"type": "integer", "description": "Maximum number of matched lines to return"},
    }
    required: List[str] = ["query"]

    def __call__(self, query: str, path: str = ".", max_results: int = 50) -> str:
        base = _safe_path(path)
        max_results = max(1, min(int(max_results), 200))
        try:
            p = subprocess.run(
                ["rg", "-n", "--max-count", str(max_results), query, base],
                capture_output=True,
                text=True,
                check=False,
            )
            out = (p.stdout or "").strip()
            err = (p.stderr or "").strip()
            if out:
                return out
            return err or ""
        except FileNotFoundError:
            return "ripgrep (rg) not found"


class RepoReadFile(Tool):
    name: str = "repo_read_file"
    description: str = "Read a file from the repository with line slicing."
    inputs: dict = {
        "path": {"type": "string", "description": "Relative path inside repo root"},
        "start_line": {"type": "integer", "description": "1-based start line"},
        "max_lines": {"type": "integer", "description": "Maximum lines to read"},
    }
    required: List[str] = ["path"]

    def __call__(self, path: str, start_line: int = 1, max_lines: int = 200) -> str:
        full = _safe_path(path)
        start = max(1, int(start_line))
        limit = max(1, min(int(max_lines), 400))
        with open(full, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        sliced = lines[start - 1 : start - 1 + limit]
        return "".join(sliced)


def build_generation_toolkit() -> Toolkit:
    return Toolkit(name="repo_tools", tools=[RepoRipgrep(), RepoReadFile()])
