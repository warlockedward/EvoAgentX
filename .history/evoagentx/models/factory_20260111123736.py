from __future__ import annotations

import os
from typing import Optional

from dotenv import load_dotenv

from ..utils.env import resolve_llm_model, resolve_openai_base_url
from .openai_model import OpenAILLM
from .model_configs import OpenAILLMConfig


def build_openai_llm_from_env(
    *,
    model_default: str = "gpt-4o",
    temperature: float = 0.0,
    stream: bool = False,
    timeout: Optional[int] = None,
    max_tokens: Optional[int] = None,
    output_response: bool = False,
    load_env: bool = True,
    override_env: bool = False,
) -> OpenAILLM:
    if load_env:
        load_dotenv(override=override_env)

    openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not openai_key:
        raise ValueError("Missing OPENAI_API_KEY in environment/.env")

    config = OpenAILLMConfig(
        model=resolve_llm_model(default=model_default),
        openai_key=openai_key,
        openai_base_url=resolve_openai_base_url(),
        temperature=temperature,
        stream=stream,
        timeout=timeout,
        max_tokens=max_tokens,
        output_response=output_response,
    )
    return OpenAILLM(config=config)

