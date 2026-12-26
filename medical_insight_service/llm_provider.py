"""Provider-neutral LLM interface and an OpenAI-compatible HTTP adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from time import perf_counter
from typing import Any, Mapping, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ModelReply:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    refusal: str | None = None
    finish_reason: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    model: str | None = None
    request_id: str | None = None
    latency_ms: float | None = None


class LLMProvider(Protocol):
    provider_name: str

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        response_format: dict[str, Any] | None,
    ) -> ModelReply: ...


@dataclass(frozen=True)
class ProviderConfig:
    provider: str | None
    model: str | None
    base_url: str | None
    api_key: str | None = field(repr=False)
    error: dict[str, str] | None = None
    max_completion_tokens: int = 1200
    timeout_seconds: int = 45
    reasoning_effort: str = "none"
    max_session_requests: int = 12

    @property
    def configured(self) -> bool:
        return self.error is None and bool(self.provider and self.model and self.api_key and self.base_url)

    def public_status(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "api_key_configured": bool(self.api_key),
            "configured": self.configured,
            "max_completion_tokens": self.max_completion_tokens,
            "timeout_seconds": self.timeout_seconds,
            "reasoning_effort": self.reasoning_effort,
            "max_session_requests": self.max_session_requests,
            "error": self.error,
        }

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None) -> "ProviderConfig":
        env = os.environ if environ is None else environ
        provider = env.get("LLM_PROVIDER", "").strip().lower() or None
        model = env.get("LLM_MODEL", "").strip() or None
        base_url = env.get("LLM_BASE_URL", "").strip() or None
        api_key = env.get("LLM_API_KEY", "").strip() or None
        try:
            max_tokens = _bounded_int(env.get("LLM_MAX_COMPLETION_TOKENS"), 1200, 256, 8192)
            timeout = _bounded_int(env.get("LLM_TIMEOUT_SECONDS"), 45, 5, 120)
            max_requests = _bounded_int(env.get("LLM_MAX_SESSION_REQUESTS"), 12, 1, 100)
        except ValueError as exc:
            return cls(provider, model, base_url, api_key, {
                "code": "CONFIG_INVALID", "message": str(exc),
            })
        reasoning_effort = env.get("LLM_REASONING_EFFORT", "none").strip().lower() or "none"
        if reasoning_effort not in {"none", "low", "medium", "high", "xhigh"}:
            return cls(provider, model, base_url, api_key, {
                "code": "CONFIG_INVALID",
                "message": "LLM_REASONING_EFFORT는 none, low, medium, high, xhigh 중 하나여야 합니다.",
            })
        if not provider or not model or not api_key:
            return cls(provider, model, base_url, api_key, {
                "code": "MODEL_NOT_CONFIGURED",
                "message": "LLM_PROVIDER, LLM_MODEL, LLM_API_KEY를 설정해야 합니다.",
            }, max_tokens, timeout, reasoning_effort, max_requests)
        if provider == "openai":
            base_url = base_url or "https://api.openai.com/v1"
        elif provider == "openai_compatible":
            if not base_url:
                return cls(provider, model, base_url, api_key, {
                    "code": "MODEL_NOT_CONFIGURED", "message": "openai_compatible 제공자는 LLM_BASE_URL이 필요합니다."
                }, max_tokens, timeout, reasoning_effort, max_requests)
        else:
            return cls(provider, model, base_url, api_key, {
                "code": "PROVIDER_UNSUPPORTED", "message": f"지원하지 않는 LLM_PROVIDER입니다: {provider}"
            }, max_tokens, timeout, reasoning_effort, max_requests)
        parsed = urlparse(base_url)
        local_http = parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if parsed.scheme != "https" and not local_http:
            return cls(provider, model, base_url, api_key, {
                "code": "INSECURE_BASE_URL", "message": "LLM_BASE_URL은 HTTPS 또는 로컬 HTTP만 허용합니다."
            }, max_tokens, timeout, reasoning_effort, max_requests)
        return cls(provider, model, base_url.rstrip("/"), api_key, None,
                   max_tokens, timeout, reasoning_effort, max_requests)


def _bounded_int(raw: str | None, default: int, minimum: int, maximum: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError("LLM 제한 설정은 정수여야 합니다.") from None
    if not minimum <= value <= maximum:
        raise ValueError(f"LLM 제한 설정은 {minimum}~{maximum} 범위여야 합니다.")
    return value


def build_chat_completion_payload(
    config: ProviderConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    response_format: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build a request without network I/O so the wire contract is testable offline."""
    payload: dict[str, Any] = {
        "model": config.model,
        "messages": messages,
        "max_completion_tokens": config.max_completion_tokens,
    }
    if config.provider == "openai" and config.model and config.model.startswith("gpt-5.4"):
        payload["reasoning_effort"] = config.reasoning_effort
    if tools:
        payload.update(tools=tools, tool_choice="auto", parallel_tool_calls=False)
    if response_format:
        payload["response_format"] = response_format
    return payload


def _usage(raw: Any) -> dict[str, int]:
    raw = raw if isinstance(raw, dict) else {}
    prompt_details = raw.get("prompt_tokens_details") or {}
    completion_details = raw.get("completion_tokens_details") or {}
    return {
        "prompt_tokens": int(raw.get("prompt_tokens") or 0),
        "cached_prompt_tokens": int(prompt_details.get("cached_tokens") or 0),
        "completion_tokens": int(raw.get("completion_tokens") or 0),
        "reasoning_tokens": int(completion_details.get("reasoning_tokens") or 0),
        "total_tokens": int(raw.get("total_tokens") or 0),
    }


def parse_chat_completion(body: Any) -> ModelReply:
    """Parse one non-streaming Chat Completions response without trusting it."""
    try:
        choice = body["choices"][0]
        message = choice["message"]
        raw_calls = message.get("tool_calls") or []
        calls = []
        for item in raw_calls:
            if item.get("type") != "function":
                continue
            function = item["function"]
            if not isinstance(function.get("arguments"), str):
                raise TypeError
            calls.append(ToolCall(call_id=item["id"], name=function["name"], arguments=function["arguments"]))
        refusal = message.get("refusal")
        if refusal is not None and not isinstance(refusal, str):
            raise TypeError
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise TypeError
        return ModelReply(
            content=content,
            tool_calls=calls,
            refusal=refusal,
            finish_reason=choice.get("finish_reason"),
            usage=_usage(body.get("usage")),
            model=body.get("model"),
            request_id=body.get("id"),
        )
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        raise ProviderError("LLM_RESPONSE_INVALID", "LLM API 응답 구조가 예상 형식과 다릅니다.") from None


def estimate_cost_usd(model: str | None, usage: Mapping[str, int]) -> float | None:
    """Estimate, never bill, gpt-5.4-mini text cost from API-reported usage."""
    if not model or not (model == "gpt-5.4-mini" or model.startswith("gpt-5.4-mini-")):
        return None
    prompt = max(0, int(usage.get("prompt_tokens", 0)))
    cached = min(prompt, max(0, int(usage.get("cached_prompt_tokens", 0))))
    completion = max(0, int(usage.get("completion_tokens", 0)))
    return ((prompt - cached) * 0.75 + cached * 0.075 + completion * 4.50) / 1_000_000


class ProviderError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.safe_message = message


class OpenAICompatibleProvider:
    """Chat Completions adapter; no request is made until complete() is called."""

    def __init__(self, config: ProviderConfig, timeout_seconds: int | None = None):
        if not config.configured:
            error = config.error or {"code": "MODEL_NOT_CONFIGURED", "message": "LLM 설정이 없습니다."}
            raise ProviderError(error["code"], error["message"])
        self.config = config
        self.timeout_seconds = timeout_seconds or config.timeout_seconds
        self.provider_name = config.provider or "openai_compatible"

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        response_format: dict[str, Any] | None,
    ) -> ModelReply:
        payload = build_chat_completion_payload(self.config, messages, tools, response_format)
        request = Request(
            f"{self.config.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        started = perf_counter()
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            code, message = {
                401: ("LLM_AUTHENTICATION_ERROR", "LLM API 인증에 실패했습니다. 로컬 키 설정을 확인해 주세요."),
                403: ("LLM_PERMISSION_ERROR", "LLM API 프로젝트 또는 모델 접근 권한이 없습니다."),
                429: ("LLM_RATE_LIMITED", "LLM API 요청 한도에 도달했습니다. 자동 재시도하지 않았습니다."),
            }.get(exc.code, (
                "LLM_SERVER_ERROR" if 500 <= exc.code <= 599 else "LLM_HTTP_ERROR",
                "LLM API 서버 오류가 발생해 자동 재시도하지 않았습니다."
                if 500 <= exc.code <= 599 else f"LLM API가 HTTP {exc.code} 오류를 반환했습니다.",
            ))
            raise ProviderError(code, message) from None
        except (URLError, TimeoutError, json.JSONDecodeError):
            raise ProviderError("LLM_CONNECTION_ERROR", "LLM API 연결 또는 응답 해석에 실패했습니다.") from None
        reply = parse_chat_completion(body)
        return ModelReply(**{**reply.__dict__, "latency_ms": (perf_counter() - started) * 1000})


def provider_from_environment(environ: Mapping[str, str] | None = None) -> tuple[LLMProvider | None, ProviderConfig]:
    config = ProviderConfig.from_environment(environ)
    if not config.configured:
        return None, config
    return OpenAICompatibleProvider(config), config
