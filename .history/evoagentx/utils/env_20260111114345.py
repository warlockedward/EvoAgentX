import os
from typing import Iterable, Optional


def resolve_llm_model(
    default: str = "gpt-4o",
    keys: Optional[Iterable[str]] = None,
) -> str:
    keys = tuple(keys) if keys is not None else ("LLM_MODEL", "OPENAI_MODEL")
    for k in keys:
        v = (os.getenv(k) or "").strip()
        if v:
            return v
    return default


def resolve_fastgpt_workflow_model(default: str = "gpt-4o") -> str:
    v = (os.getenv("FASTGPT_WORKFLOW_MODEL") or "").strip()
    if v:
        return v
    return resolve_llm_model(default=default)
