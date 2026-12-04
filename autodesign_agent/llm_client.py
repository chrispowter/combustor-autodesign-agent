"""Transport-only client for the configured OpenAI-compatible endpoint."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Generic, Protocol, TypeVar

from pydantic import BaseModel, JsonValue, ValidationError

from .config import ModelServiceConfig, SamplingConfig
from .contracts import Identifier, ImmutableContractModel


RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})
OutputModelT = TypeVar("OutputModelT", bound=BaseModel)


class LLMClientError(RuntimeError):
    """Base error for explicit model communication failures."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.record: ModelCallRecord | None = None


class LLMConfigurationError(LLMClientError):
    """The configured endpoint cannot be called safely."""


class LLMCancelledError(LLMClientError):
    """The caller cancelled before a request or during retry backoff."""


class LLMTransportError(LLMClientError):
    """A network or timeout failure occurred."""


class LLMHTTPError(LLMClientError):
    """The OpenAI-compatible endpoint returned a non-success status."""

    def __init__(self, status_code: int, response_body: str = "") -> None:
        self.status_code = status_code
        self.response_body = response_body
        detail = f"LLM endpoint returned HTTP {status_code}"
        if response_body:
            detail = f"{detail}: {response_body[:500]}"
        super().__init__(detail)

    @property
    def retryable(self) -> bool:
        return self.status_code in RETRYABLE_HTTP_STATUS


class LLMProtocolError(LLMClientError):
    """The endpoint response does not match the OpenAI chat response shape."""


class LLMStructuredOutputError(LLMClientError):
    """The model output is not valid JSON for the requested Pydantic contract."""


class CancellationToken:
    """Thread-safe cooperative cancellation checked around each HTTP attempt."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise LLMCancelledError("LLM request was cancelled")

    def wait(self, timeout_seconds: float) -> None:
        if self._event.wait(timeout_seconds):
            raise LLMCancelledError("LLM request was cancelled during retry backoff")


class JsonTransport(Protocol):
    """Injectable HTTP boundary used by tests and the real client."""

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: dict[str, JsonValue] | None,
        timeout_seconds: float,
    ) -> dict[str, JsonValue]: ...


class UrllibJsonTransport:
    """Small standard-library JSON transport with a bounded total timeout."""

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: dict[str, JsonValue] | None,
        timeout_seconds: float,
    ) -> dict[str, JsonValue]:
        data = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers=dict(headers),
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            response_body = exc.read().decode("utf-8", errors="replace")
            raise LLMHTTPError(exc.code, response_body) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMTransportError(f"LLM endpoint request failed: {exc}") from exc

        if not body:
            return {}
        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LLMProtocolError("LLM endpoint did not return a JSON object") from exc
        if not isinstance(decoded, dict):
            raise LLMProtocolError("LLM endpoint JSON response must be an object")
        return decoded


class OpenAITransport:
    """Official SDK transport; the Harness owns retries and audit records."""

    def __init__(self, config: ModelServiceConfig, *, http_transport=None):
        self.config = config
        self.http_transport = http_transport

    def request(self, method, url, *, headers, payload, timeout_seconds):
        import httpx
        from openai import OpenAI, APIStatusError, APIConnectionError, APIResponseValidationError

        key = headers.get("Authorization", "Bearer local-no-key").removeprefix("Bearer ")
        # Disable cross-origin redirects so authentication stays at the configured endpoint.
        http_client = httpx.Client(follow_redirects=False, transport=self.http_transport)
        try:
            with OpenAI(
                base_url=self.config.base_url,
                api_key=key,
                max_retries=0,
                timeout=timeout_seconds,
                http_client=http_client,
            ) as sdk:
                if method == "POST":
                    body = dict(payload)
                    standard = {
                        name: body.pop(name)
                        for name in list(body)
                        if name
                        in {
                            "model",
                            "messages",
                            "temperature",
                            "top_p",
                            "max_tokens",
                            "max_completion_tokens",
                            "seed",
                            "tools",
                            "tool_choice",
                            "response_format",
                        }
                    }
                    response = sdk.chat.completions.create(**standard, extra_body=body)
                    result = response.model_dump(mode="json", exclude_unset=True)
                else:
                    result = sdk.get(url, cast_to=object)
                if result in (None, ""):
                    return {}
                if not isinstance(result, dict):
                    raise LLMProtocolError("API response must be a JSON object")
                return result
        except APIStatusError as exc:
            # Do not persist server error bodies: a provider may echo authentication data.
            raise LLMHTTPError(exc.status_code) from None
        except APIConnectionError as exc:
            kind = connection_failure_kind(exc)
            raise LLMTransportError(f"LLM endpoint connection or timeout failure ({kind})") from None
        except APIResponseValidationError:
            raise LLMProtocolError("LLM endpoint returned an invalid response") from None


def connection_failure_kind(error):
    """Bounded type-only classification; never copy remote messages or URLs."""
    import httpx
    import ssl

    checks = ((ssl.SSLCertVerificationError, "tls_certificate"),
              (PermissionError, "permission_denied"), (httpx.ProxyError, "proxy"),
              (httpx.ConnectTimeout, "connect_timeout"), (httpx.ReadTimeout, "read_timeout"),
              (httpx.WriteTimeout, "write_timeout"), (httpx.PoolTimeout, "pool_timeout"),
              (httpx.ConnectError, "connect"))
    chain, seen = [], set()
    while error is not None and id(error) not in seen and len(chain) < 8:
        chain.append(error)
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    for cls, label in checks:
        if any(isinstance(item, cls) for item in chain):
            return label
    return "unclassified_connection"


class ModelCallRecord(ImmutableContractModel):
    """Auditable metadata and raw output for one completed model call."""

    call_id: Identifier
    model_id: Identifier
    model_config_snapshot_id: Identifier
    prompt_snapshot_id: Identifier
    input_hash: Identifier
    sampling_parameters: dict[str, JsonValue]
    attempt_count: int
    duration_ms: int
    started_at: datetime
    raw_response: dict[str, JsonValue]


@dataclass(frozen=True)
class LLMChatResult(Generic[OutputModelT]):
    """Validated chat response plus its immutable audit record."""

    message: dict[str, JsonValue]
    parsed: OutputModelT | None
    record: ModelCallRecord


class LLMClient:
    """Call LLM without owning routing, tools, state, or business semantics."""

    def __init__(
        self,
        config: ModelServiceConfig | None = None,
        *,
        transport: JsonTransport | None = None,
        environ: Mapping[str, str] | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config or ModelServiceConfig.from_file()
        self._transport = transport or OpenAITransport(self.config)
        self._environ = os.environ if environ is None else environ
        self._sleeper = sleeper
        self._request_gate = threading.BoundedSemaphore(self.config.max_concurrency)

    def health(self, cancellation: CancellationToken | None = None) -> bool:
        """Return true only when the configured health endpoint responds successfully."""

        with self._request_gate:
            response, _ = self._request_with_retry(
                "GET",
                self.config.health_url or self.config.models_url,
                payload=None,
                cancellation=cancellation,
            )
        if self.config.health_url is None:
            models = response.get("data", [])
            if not isinstance(models, list) or not any(
                isinstance(model, dict) and model.get("id") == self.config.model_id
                for model in models
            ):
                raise LLMConfigurationError("configured model not listed by API /models")
        return True

    def chat(
        self,
        messages: Sequence[Mapping[str, JsonValue]],
        *,
        prompt_snapshot_id: str,
        response_model: type[OutputModelT] | None = None,
        schema_name: str | None = None,
        sampling: SamplingConfig | None = None,
        tools: Sequence[Mapping[str, JsonValue]] | None = None,
        tool_choice: str | Mapping[str, JsonValue] | None = None,
        cancellation: CancellationToken | None = None,
    ) -> LLMChatResult[OutputModelT]:
        """Submit one chat call and strictly validate requested structured output."""

        if not messages:
            raise ValueError("messages must contain at least one item")
        if not prompt_snapshot_id.strip():
            raise ValueError("prompt_snapshot_id must not be empty")

        selected_sampling = sampling or self.config.sampling
        sampling_parameters = selected_sampling.request_parameters()
        request_body: dict[str, JsonValue] = {
            "model": self.config.model_id,
            "messages": [dict(message) for message in messages],
            **sampling_parameters,
        }
        request_body.update(self.config.extra_body)
        if self.config.token_limit_parameter != "max_tokens":
            request_body[self.config.token_limit_parameter] = request_body.pop("max_tokens")
        if self.config.thinking_parameter == "chat_template_kwargs":
            request_body["chat_template_kwargs"] = {
                "enable_thinking": selected_sampling.enable_thinking
            }
        elif self.config.thinking_parameter == "thinking":
            request_body["thinking"] = {
                "type": "enabled" if selected_sampling.enable_thinking else "disabled"
            }
        if tools is not None:
            request_body["tools"] = [dict(tool) for tool in tools]
        if tool_choice is not None:
            request_body["tool_choice"] = (
                dict(tool_choice) if isinstance(tool_choice, Mapping) else tool_choice
            )
        if response_model is not None:
            schema = response_model.model_json_schema()
            if self.config.structured_output == "json_schema":
                request_body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name or response_model.__name__,
                        "strict": True,
                        "schema": schema,
                    },
                }
            else:
                request_body["response_format"] = {"type": "json_object"}
                request_body["messages"] = [
                    {
                        "role": "system",
                        "content": "Return only a JSON object satisfying this JSON Schema: "
                        + json.dumps(schema, ensure_ascii=False),
                    },
                    *request_body["messages"],
                ]

        input_hash = _canonical_hash(request_body)
        started_at = datetime.now(timezone.utc)
        started = time.perf_counter()
        with self._request_gate:
            raw_response, attempt_count = self._request_with_retry(
                "POST",
                self.config.chat_completions_url,
                payload=request_body,
                cancellation=cancellation,
            )
        duration_ms = round((time.perf_counter() - started) * 1000)
        record = ModelCallRecord(
            call_id=f"model-call-{uuid.uuid4().hex}",
            model_id=self.config.model_id,
            model_config_snapshot_id=self.config.snapshot_id,
            prompt_snapshot_id=prompt_snapshot_id,
            input_hash=input_hash,
            sampling_parameters={
                **sampling_parameters,
                "enable_thinking": selected_sampling.enable_thinking,
            },
            attempt_count=attempt_count,
            duration_ms=duration_ms,
            started_at=started_at,
            raw_response=raw_response,
        )
        try:
            message = _extract_message(raw_response)
        except LLMProtocolError as exc:
            exc.record = record
            raise

        parsed: OutputModelT | None = None
        if response_model is not None:
            content = message.get("content")
            if not isinstance(content, str):
                error = LLMStructuredOutputError(
                    "structured response message.content must be a JSON string"
                )
                error.record = record
                raise error
            try:
                parsed = response_model.model_validate_json(content)
            except (ValidationError, ValueError) as exc:
                error = LLMStructuredOutputError(
                    f"LLM output failed {response_model.__name__} validation: {exc}"
                )
                error.record = record
                raise error from exc
        return LLMChatResult(message=message, parsed=parsed, record=record)

    def chat_with_repair(self, messages, *, records, **kwargs):
        """One schema repair attempt, retaining both calls for the Harness audit."""
        current = [dict(message) for message in messages]
        for attempt in range(2):
            try:
                result = self.chat(current, **kwargs)
            except LLMClientError as exc:
                if exc.record is not None:
                    records.append(exc.record)
                if not isinstance(exc, LLMStructuredOutputError) or attempt or exc.record is None:
                    raise
                message = _extract_message(exc.record.raw_response)
                content = message.get("content")
                if not isinstance(content, str):
                    raise
                current += [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": (
                        "Your previous response failed schema validation: " + str(exc)
                        + "\nReturn a corrected complete JSON object under the same schema. "
                        "Use only supplied evidence; never invent references or values. "
                        "This repairs format only and does not change the task or review gates."
                    )},
                ]
            else:
                records.append(result.record)
                return result

    def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        payload: dict[str, JsonValue] | None,
        cancellation: CancellationToken | None,
    ) -> tuple[dict[str, JsonValue], int]:
        token = cancellation or CancellationToken()
        headers = self._headers()
        retry = self.config.retry

        for attempt in range(1, retry.max_attempts + 1):
            token.raise_if_cancelled()
            try:
                response = self._transport.request(
                    method,
                    url,
                    headers=headers,
                    payload=payload,
                    timeout_seconds=self.config.timeout_seconds,
                )
                # Strip an accidentally echoed credential before parsing, logging or returning.
                secret = (
                    self._environ.get(self.config.api_key_env) if self.config.api_key_env else None
                )
                if secret:
                    response = _redact_secret(response, secret)
                return response, attempt
            except LLMHTTPError as exc:
                if not exc.retryable or attempt == retry.max_attempts:
                    raise LLMHTTPError(exc.status_code) from None
            except LLMTransportError:
                if attempt == retry.max_attempts:
                    raise

            delay = min(
                retry.initial_backoff_seconds * (2 ** (attempt - 1)),
                retry.max_backoff_seconds,
            )
            if delay:
                if cancellation is None:
                    self._sleeper(delay)
                else:
                    token.wait(delay)

        raise AssertionError("finite retry loop exited without a response")

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "combustor-autodesign-harness/0.1",
        }
        if self.config.api_key_env is not None:
            api_key = self._environ.get(self.config.api_key_env)
            if not api_key:
                raise LLMConfigurationError(
                    f"required API key environment variable {self.config.api_key_env!r} is missing"
                )
            headers["Authorization"] = f"Bearer {api_key}"
        return headers


def _redact_secret(value, secret):
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]")
    if isinstance(value, list):
        return [_redact_secret(item, secret) for item in value]
    if isinstance(value, dict):
        return {
            key.replace(secret, "[REDACTED]"): _redact_secret(item, secret)
            for key, item in value.items()
        }
    return value


def _canonical_hash(payload: dict[str, JsonValue]) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


def _extract_message(response: dict[str, JsonValue]) -> dict[str, JsonValue]:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMProtocolError("LLM response must contain a non-empty choices list")
    first = choices[0]
    if not isinstance(first, dict):
        raise LLMProtocolError("LLM response choices[0] must be an object")
    message = first.get("message")
    if not isinstance(message, dict):
        raise LLMProtocolError("LLM response choices[0].message must be an object")
    return message


__all__ = [
    "CancellationToken",
    "JsonTransport",
    "ModelCallRecord",
    "LLMCancelledError",
    "LLMChatResult",
    "LLMClient",
    "LLMClientError",
    "LLMConfigurationError",
    "LLMHTTPError",
    "LLMProtocolError",
    "LLMStructuredOutputError",
    "LLMTransportError",
    "UrllibJsonTransport",
    "OpenAITransport",
]
