import re
from typing import Protocol, runtime_checkable

import groq

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class LLMError(Exception):
    """Base exception for LLM client failures."""


class LLMMissingKeyError(LLMError):
    """Raised when GROQ_API_KEY is missing or empty."""


class LLMTimeoutError(LLMError):
    """Raised when the LLM request times out."""


class LLMRateLimitError(LLMError):
    """Raised when the LLM provider returns a rate limit (429) response."""


class LLMEmptyResponseError(LLMError):
    """Raised when the LLM returns an empty response."""


class LLMAPIError(LLMError):
    """Raised when the LLM provider returns an unexpected API error."""


@runtime_checkable
class LLMClient(Protocol):
    """Protocol implemented by Groq and fake test LLM clients."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...


def _extract_retry_after(exc: groq.RateLimitError) -> str | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if not headers:
        return None
    for key in ("retry-after", "Retry-After", "x-ratelimit-reset-requests"):
        val = headers.get(key)
        if val:
            return str(val).strip()
    return None


def _extract_final_answer(raw_text: str | None) -> str:
    if not raw_text:
        return ""
    cleaned = THINK_BLOCK_RE.sub("", raw_text).strip()
    return cleaned


class GroqLLMClient:
    """Official Groq Python SDK client for answer generation."""

    def __init__(
        self,
        api_key: str | None,
        model: str = "openai/gpt-oss-120b",
        temperature: float = 0.2,
        timeout_seconds: int = 30,
        max_completion_tokens: int = 2048,
        reasoning_effort: str = "low",
    ) -> None:
        if not api_key or not api_key.strip():
            raise LLMMissingKeyError(
                "GROQ_API_KEY is not configured. Add GROQ_API_KEY to your .env file to ask questions."
            )
        self._api_key = api_key.strip()
        self.model = model
        self.temperature = temperature
        self.timeout_seconds = float(timeout_seconds)
        self.max_completion_tokens = max_completion_tokens
        self.reasoning_effort = reasoning_effort
        self._client = groq.Groq(
            api_key=self._api_key,
            timeout=self.timeout_seconds,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature,
                reasoning_effort=self.reasoning_effort,
                include_reasoning=False,
                max_completion_tokens=self.max_completion_tokens,
                timeout=self.timeout_seconds,
            )
        except groq.APITimeoutError as exc:
            raise LLMTimeoutError(
                f"Groq request timed out after {int(self.timeout_seconds)}s. Please try again."
            ) from exc
        except groq.RateLimitError as exc:
            retry_after = _extract_retry_after(exc)
            retry_hint = f" Retry after {retry_after}s." if retry_after else ""
            raise LLMRateLimitError(
                f"Groq rate limit reached.{retry_hint} Please wait and try again."
            ) from exc
        except groq.AuthenticationError as exc:
            raise LLMAPIError(
                "Groq authentication failed. Please check that GROQ_API_KEY in .env is valid."
            ) from exc
        except groq.APIError as exc:
            status = getattr(exc, "status_code", None)
            prefix = f"Groq API error (HTTP {status})" if status else "Groq API error"
            raise LLMAPIError(f"{prefix}: {type(exc).__name__}.") from exc
        except Exception as exc:
            raise LLMAPIError(f"Unexpected LLM error: {type(exc).__name__}.") from exc

        choices = getattr(response, "choices", None) or []
        raw_content = choices[0].message.content if choices and choices[0].message else None
        final_text = _extract_final_answer(raw_content)
        if not final_text:
            raise LLMEmptyResponseError(
                "The model returned an empty answer. Please try rephrasing your question."
            )
        return final_text
