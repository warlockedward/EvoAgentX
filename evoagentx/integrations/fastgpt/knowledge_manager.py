from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ...core.logging import logger


_KEYWORD_PATTERNS = [
    re.compile(r"\bworkflow\b", re.IGNORECASE),
    re.compile(r"\bflowNodeType\b", re.IGNORECASE),
    re.compile(r"\bnode\b", re.IGNORECASE),
    re.compile(r"\bplugin\b", re.IGNORECASE),
    re.compile(r"\bdataset\b", re.IGNORECASE),
    re.compile(r"\binputs?\b", re.IGNORECASE),
    re.compile(r"\boutputs?\b", re.IGNORECASE),
    re.compile(r"\bclassify\b", re.IGNORECASE),
]


def _sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _git(cmd: List[str], cwd: Path) -> Tuple[int, str]:
    try:
        p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=False)
        out = (p.stdout or "") + (p.stderr or "")
        return int(p.returncode), out.strip()
    except Exception as e:
        return 1, f"{type(e).__name__}: {e}"


@dataclass
class FastGPTKnowledgeConfig:
    upstream_dir: Path
    docs_dir: Path
    knowledge_dir: Path
    tool_catalog_dirs: List[Path]
    max_file_bytes: int = 2_000_000
    max_total_chars: int = 200_000

    @classmethod
    def from_env(cls) -> "FastGPTKnowledgeConfig":
        root = Path(os.getcwd())
        upstream = Path(os.getenv("FASTGPT_UPSTREAM_DIR") or (root / ".fastgpt_upstream"))
        docs = Path(os.getenv("FASTGPT_DOCS_DIR") or (upstream / "document"))
        knowledge = Path(os.getenv("FASTGPT_KNOWLEDGE_DIR") or (root / ".fastgpt_knowledge"))
        tool_dirs = (os.getenv("FASTGPT_TOOL_CATALOG_DIRS") or "").strip()
        if tool_dirs:
            dirs = [Path(x.strip()) for x in tool_dirs.split(",") if x.strip()]
        else:
            dirs = [root / "examples" / "fastgpt_workflow_templates"]
        return cls(
            upstream_dir=upstream,
            docs_dir=docs,
            knowledge_dir=knowledge,
            tool_catalog_dirs=dirs,
        )


class FastGPTKnowledgeManager:
    def __init__(self, config: Optional[FastGPTKnowledgeConfig] = None):
        self.config = config or FastGPTKnowledgeConfig.from_env()

    def refresh(self, *, update_upstream: bool = False) -> Dict[str, Any]:
        _safe_mkdir(self.config.knowledge_dir)
        meta: Dict[str, Any] = {
            "updated_at": datetime.utcnow().isoformat() + "Z",
            "upstream": {},
            "docs": {},
            "tools": {},
        }

        if update_upstream:
            meta["upstream"] = self._update_upstream_repo()
        else:
            meta["upstream"] = self._describe_upstream_repo()

        docs_meta, docs_text = self._build_docs_knowledge_text()
        tools_meta, tools = self._merge_tool_catalogs()

        meta["docs"] = docs_meta
        meta["tools"] = tools_meta

        knowledge_txt_path = self.config.knowledge_dir / "fastgpt_workflow_knowledge.txt"
        tool_catalog_path = self.config.knowledge_dir / "tool_catalog.merged.json"
        manifest_path = self.config.knowledge_dir / "manifest.json"

        knowledge_txt_path.write_text(docs_text, encoding="utf-8")
        tool_catalog_path.write_text(json.dumps(tools, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        return {
            "knowledge_text_path": str(knowledge_txt_path),
            "tool_catalog_path": str(tool_catalog_path),
            "manifest_path": str(manifest_path),
            "manifest": meta,
        }

    def load_prompt_context(self, *, max_chars: int = 12000) -> str:
        p = self.config.knowledge_dir / "fastgpt_workflow_knowledge.txt"
        if not p.is_file():
            return ""
        text = _read_text(p)
        return text[:max_chars]

    def load_tool_catalog(self) -> List[Dict[str, Any]]:
        p = self.config.knowledge_dir / "tool_catalog.merged.json"
        if not p.is_file():
            return []
        try:
            obj = json.loads(_read_text(p))
        except Exception:
            return []
        return obj if isinstance(obj, list) else []

    def _update_upstream_repo(self) -> Dict[str, Any]:
        upstream = self.config.upstream_dir
        if not upstream.is_dir():
            return {"status": "missing", "path": str(upstream)}

        git_dir = upstream / ".git"
        if not git_dir.exists():
            return {"status": "not_git_repo", "path": str(upstream)}

        rc1, out1 = _git(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=upstream)
        rc2, out2 = _git(["git", "pull", "--ff-only"], cwd=upstream)
        rc3, out3 = _git(["git", "rev-parse", "HEAD"], cwd=upstream)
        return {
            "status": "ok" if rc2 == 0 else "failed",
            "path": str(upstream),
            "branch": out1 if rc1 == 0 else None,
            "pull": out2,
            "commit": out3 if rc3 == 0 else None,
        }

    def _describe_upstream_repo(self) -> Dict[str, Any]:
        upstream = self.config.upstream_dir
        if not upstream.is_dir():
            return {"status": "missing", "path": str(upstream)}
        git_dir = upstream / ".git"
        if not git_dir.exists():
            return {"status": "not_git_repo", "path": str(upstream)}

        rc1, out1 = _git(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=upstream)
        rc2, out2 = _git(["git", "rev-parse", "HEAD"], cwd=upstream)
        return {
            "status": "ok",
            "path": str(upstream),
            "branch": out1 if rc1 == 0 else None,
            "commit": out2 if rc2 == 0 else None,
        }

    def _iter_docs_files(self) -> Iterable[Path]:
        docs_dir = self.config.docs_dir
        if not docs_dir.is_dir():
            return []

        files: List[Path] = []
        for ext in ("*.md", "*.mdx", "*.txt"):
            files.extend(docs_dir.rglob(ext))
        files = [p for p in files if p.is_file()]
        files.sort(key=lambda p: str(p))
        return files

    def _file_relevant(self, path: Path, text: str) -> bool:
        rel = str(path).lower()
        if "workflow" in rel or "node" in rel:
            return True
        for pat in _KEYWORD_PATTERNS:
            if pat.search(text):
                return True
        return False

    def _extract_signals(self, text: str, *, max_lines: int = 220) -> str:
        lines = text.splitlines()
        out: List[str] = []
        for line in lines:
            if line.startswith("#"):
                out.append(line.strip())
                continue
            if any(p.search(line) for p in _KEYWORD_PATTERNS):
                out.append(line.rstrip())
                continue
            if line.strip().startswith("```"):
                out.append(line.rstrip())
                continue
            if out and out[-1].strip().startswith("```") and len(out) < max_lines:
                out.append(line.rstrip())
                continue
            if len(out) >= max_lines:
                break
        return "\n".join(out).strip()

    def _build_docs_knowledge_text(self) -> Tuple[Dict[str, Any], str]:
        docs_dir = self.config.docs_dir
        meta: Dict[str, Any] = {
            "docs_dir": str(docs_dir),
            "included_files": [],
            "skipped_files": [],
        }
        if not docs_dir.is_dir():
            meta["status"] = "missing_docs_dir"
            return meta, ""

        blocks: List[str] = []
        total_chars = 0

        for p in self._iter_docs_files():
            try:
                if p.stat().st_size > self.config.max_file_bytes:
                    meta["skipped_files"].append({"path": str(p), "reason": "too_large"})
                    continue
                text = _read_text(p)
            except Exception as e:
                meta["skipped_files"].append({"path": str(p), "reason": f"read_failed:{type(e).__name__}"})
                continue

            if not self._file_relevant(p, text):
                continue

            signals = self._extract_signals(text)
            if not signals:
                continue

            block = f"[FastGPT Doc] {p.relative_to(docs_dir)}\n{signals}"
            block = block.strip() + "\n"

            block_chars = len(block)
            if total_chars + block_chars > self.config.max_total_chars:
                break
            blocks.append(block)
            meta["included_files"].append(
                {
                    "path": str(p),
                    "sha1": _sha1_text(text),
                    "mtime": int(p.stat().st_mtime),
                }
            )
            total_chars += block_chars

        header = (
            "FastGPT Workflow Knowledge (auto-extracted)\n"
            "This file is generated by evoagentx and is intended to be appended to workflow generation prompts.\n"
            "-----\n"
        )
        body = "\n\n".join(blocks).strip()
        if body:
            text_out = header + body + "\n"
        else:
            text_out = ""
        meta["status"] = "ok"
        meta["total_chars"] = total_chars
        return meta, text_out

    def _merge_tool_catalogs(self) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        meta: Dict[str, Any] = {"sources": [], "status": "ok"}
        merged: Dict[str, Dict[str, Any]] = {}

        for d in self.config.tool_catalog_dirs:
            if not d.is_dir():
                continue
            for p in sorted(d.rglob("*.json"), key=lambda x: str(x)):
                try:
                    obj = json.loads(_read_text(p))
                except Exception:
                    continue
                if not isinstance(obj, list):
                    continue
                meta["sources"].append(str(p))
                for item in obj:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("tool_name") or item.get("name") or "").strip()
                    if not name:
                        continue
                    merged[name] = item

        tools = list(merged.values())
        tools.sort(key=lambda x: str(x.get("tool_name") or x.get("name") or ""))
        meta["count"] = len(tools)
        if not tools:
            meta["status"] = "empty"
        return meta, tools

