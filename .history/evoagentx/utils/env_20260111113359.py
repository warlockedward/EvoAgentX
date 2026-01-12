import os
from typing import Iterable, Optional


def resolve_llm_model(
    default: str = "gpt-4o",
    keys: Optional[Iterable[str]] = None,
) -> str:
    keys = tuple(keys) if keys is not None else ("LLM_MODEL", "OPENAI_MODEL", "FASTGPT_MODEL")
    for k in keys:
        v = (os.getenv(k) or "").strip()
        if v:
            return v
    return default

