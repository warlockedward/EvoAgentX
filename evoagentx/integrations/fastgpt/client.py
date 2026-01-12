from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import httpx


@dataclass(frozen=True)
class FastGPTClientConfig:
    base_url: str
    api_key: str
    timeout_s: float = 120.0


class FastGPTClient:
    def __init__(self, config: FastGPTClientConfig):
        self.config = config
        self._client = httpx.Client(timeout=config.timeout_s)

    def close(self) -> None:
        self._client.close()

    def chat_completions(
        self,
        *,
        chat_id: str,
        messages: list[dict],
        variables: Optional[Dict[str, Any]] = None,
        detail: bool = True,
    ) -> Dict[str, Any]:
        url = self._normalize_url(self.config.base_url)
        payload: Dict[str, Any] = {
            "chatId": chat_id,
            "stream": False,
            "detail": bool(detail),
            "messages": messages,
        }
        if variables:
            payload["variables"] = variables

        r = self._client.post(
            url,
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        r.raise_for_status()
        return r.json()

    @staticmethod
    def _normalize_url(base_url: str) -> str:
        u = base_url.rstrip("/")
        if u.endswith("/api/v1/chat/completions"):
            return u
        if u.endswith("/api/v1"):
            u = u[: -len("/api/v1")]
        if u.endswith("/api"):
            u = u[: -len("/api")]
        return f"{u}/api/v1/chat/completions"


def client_from_env(prefix: str = "FASTGPT_") -> FastGPTClient:
    base_url = os.getenv(f"{prefix}BASE_URL") or os.getenv("FASTGPT_BASE_URL") or "http://localhost:3000"
    api_key = os.getenv(f"{prefix}API_KEY") or os.getenv("FASTGPT_API_KEY") or ""
    if not api_key:
        raise ValueError("Missing FASTGPT_API_KEY")
    timeout_s = float(os.getenv(f"{prefix}TIMEOUT_S") or "120")
    return FastGPTClient(FastGPTClientConfig(base_url=base_url, api_key=api_key, timeout_s=timeout_s))
