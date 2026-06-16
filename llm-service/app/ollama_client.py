"""Local Ollama chat API with JSON-schema constrained output."""

from __future__ import annotations

import json
import os
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class OllamaError(Exception):
    pass


class OllamaClient:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self.base_url = (base_url or os.environ.get("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")
        self.model = model or os.environ.get("OLLAMA_MODEL") or "llama3.2"
        self.timeout_s = float(timeout_s or os.environ.get("OLLAMA_TIMEOUT_S") or 120)

    async def ping(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"{self.base_url}/api/tags")
            return r.status_code == 200
        except httpx.RequestError:
            return False

    async def generate_json(
        self,
        *,
        system: str,
        user: str,
        schema_model: type[T],
        temperature: float = 0.0,
        max_retries: int = 2,
    ) -> T:
        schema = schema_model.model_json_schema()
        schema = _strip_json_schema_meta(schema)
        attempts = max(0, int(max_retries)) + 1
        last_err: OllamaError | None = None
        for attempt in range(attempts):
            try:
                return await self._generate_json_once(
                    system=system,
                    user=user,
                    schema_model=schema_model,
                    schema=schema,
                    temperature=temperature,
                )
            except OllamaError as e:
                last_err = e
                if attempt + 1 >= attempts:
                    break
        assert last_err is not None
        raise last_err

    async def _generate_json_once(
        self,
        *,
        system: str,
        user: str,
        schema_model: type[T],
        schema: dict,
        temperature: float,
    ) -> T:
        payload = {
            "model": self.model,
            "stream": False,
            "format": schema,
            "options": {"temperature": float(temperature)},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                r = await client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.RequestError as e:
            raise OllamaError(f"ollama unreachable: {e}") from e
        if r.status_code >= 400:
            raise OllamaError(f"ollama chat failed: {r.status_code} {r.text[:400]}")
        try:
            body = r.json()
        except Exception as e:
            raise OllamaError("ollama returned non-JSON body") from e
        content = ""
        if isinstance(body, dict):
            msg = body.get("message")
            if isinstance(msg, dict):
                content = str(msg.get("content") or "")
        if not content.strip():
            raise OllamaError("ollama returned empty content")
        try:
            raw = json.loads(content)
        except json.JSONDecodeError as e:
            raise OllamaError(f"ollama content is not valid JSON: {content[:200]}") from e
        try:
            return schema_model.model_validate(raw)
        except ValidationError as e:
            raise OllamaError(f"ollama JSON failed schema validation: {e}") from e


def _strip_json_schema_meta(node: Any) -> Any:
    """Ollama format= expects a plain JSON Schema object."""
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k in {"$defs", "definitions", "$schema", "title", "description"}:
                continue
            out[k] = _strip_json_schema_meta(v)
        return out
    if isinstance(node, list):
        return [_strip_json_schema_meta(x) for x in node]
    return node
