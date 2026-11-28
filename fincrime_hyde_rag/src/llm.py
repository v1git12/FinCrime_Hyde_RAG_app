"""LLM access. Two interchangeable backends behind one protocol so the rest of the app (and the
tests) never touch an SDK directly:

  * OpenRouterLLM - OpenAI-compatible chat completions on openrouter.ai; key from OPENROUTER_API_KEY.
                    Returns real token usage and cost for the KPI panel.
  * AnthropicLLM  - the Anthropic SDK (ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN, optional ANTHROPIC_BASE_URL).

Secrets are only ever read from the environment (optionally loaded from an untracked .env file).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from config import BASE_DIR, OPENROUTER_MODELS, OPENROUTER_URL


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    stop_reason: str | None
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float | None = None
    provider: str = ""
    model: str = ""


class LLMProtocol(Protocol):
    available: bool
    name: str

    def complete(self, *, model: str, system: str, user: str, max_tokens: int, effort: str) -> LLMResult: ...


_DOTENV_KEYS = {"OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
                "ALLOWED_HOSTS", "MAX_CONCURRENT_QUERIES"}


def load_dotenv(path: Path = BASE_DIR / ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines; `export ` prefix and trailing ` # comments` tolerated).

    Only the keys this app uses are read, so a stray HTTP_PROXY or PATH line in .env cannot change process behaviour.
    A non-empty value in .env overrides a variable already exported in the shell, so the project's own .env is
    authoritative for local deployment. Blank values and the .env.example placeholder are ignored, so an empty
    .env never wipes out a key that is set elsewhere.
    """
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip()
        if v[:1] in "\"'" and v[-1:] == v[:1] and len(v) > 1:
            v = v[1:-1]
        else:
            v = v.split(" #", 1)[0].strip()
        if k in _DOTENV_KEYS and v and not v.endswith("-here"):
            os.environ[k] = v


class OpenRouterLLM:
    name = "openrouter"

    def __init__(self, api_key: str | None = None, timeout: float = 120.0) -> None:
        self._key = api_key
        self.timeout = timeout

    @property
    def available(self) -> bool:
        return bool(self._key or os.environ.get("OPENROUTER_API_KEY"))

    def complete(self, *, model: str, system: str, user: str, max_tokens: int, effort: str) -> LLMResult:
        import httpx
        key = self._key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise LLMError("OPENROUTER_API_KEY is not set")
        slug = OPENROUTER_MODELS.get(model, model)
        body = {
            "model": slug, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "reasoning": {"effort": effort},
            "usage": {"include": True},
        }
        t0 = time.perf_counter()
        try:
            r = httpx.post(OPENROUTER_URL, json=body, timeout=self.timeout, headers={
                "Authorization": f"Bearer {key}", "X-Title": "FinCrime HyDE RAG"})
        except httpx.HTTPError as exc:
            raise LLMError(f"OpenRouter request failed: {type(exc).__name__}: {exc}") from exc
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            raise LLMError(f"OpenRouter HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        if data.get("error"):
            raise LLMError(f"OpenRouter error: {str(data['error'])[:300]}")
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        finish = choice.get("finish_reason")
        return LLMResult(
            text=((choice.get("message") or {}).get("content") or "").strip(),
            stop_reason={"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}.get(finish, finish),
            input_tokens=int(usage.get("prompt_tokens", 0)), output_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=ms, cost_usd=usage.get("cost"), provider=self.name, model=slug)


class AnthropicLLM:
    name = "anthropic"

    def __init__(self, client=None) -> None:
        self._client = client
        self._forced = client is not None

    @property
    def available(self) -> bool:
        return self._forced or bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(max_retries=2, timeout=120.0)
        return self._client

    def complete(self, *, model: str, system: str, user: str, max_tokens: int, effort: str) -> LLMResult:
        import anthropic
        t0 = time.perf_counter()
        try:
            # No temperature/top_p: current Sonnet/Haiku models reject non-default sampling parameters.
            resp = self.client.messages.create(
                model=model, max_tokens=max_tokens, system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": effort},
            )
        except anthropic.APIError as exc:
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        ms = (time.perf_counter() - t0) * 1000
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return LLMResult(text, resp.stop_reason, resp.usage.input_tokens, resp.usage.output_tokens, ms,
                         None, self.name, model)


class LLMRouter:
    """Resolves the `llm_provider` hyperparameter to a concrete backend."""

    def __init__(self, openrouter: LLMProtocol | None = None, anthropic: LLMProtocol | None = None) -> None:
        load_dotenv()
        self.backends: dict[str, LLMProtocol] = {
            "openrouter": openrouter or OpenRouterLLM(), "anthropic": anthropic or AnthropicLLM()}

    def resolve(self, provider: str) -> LLMProtocol | None:
        order = ["openrouter", "anthropic"] if provider == "auto" else [provider]
        for name in order:
            if self.backends[name].available:
                return self.backends[name]
        return None

    def status(self) -> dict[str, bool]:
        return {n: b.available for n, b in self.backends.items()}
