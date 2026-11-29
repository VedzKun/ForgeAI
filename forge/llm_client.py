"""
forge/llm_client.py
-------------------
Unified LLM abstraction that supports Groq and OpenAI backends.
Tracks token usage for budget enforcement.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from forge.config import settings

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class UsageTracker:
    total_tokens: int = 0
    total_calls: int = 0
    total_latency_ms: float = 0.0
    history: list[dict[str, Any]] = field(default_factory=list)

    def record(self, response: LLMResponse, stage: str) -> None:
        self.total_tokens += response.total_tokens
        self.total_calls += 1
        self.total_latency_ms += response.latency_ms
        self.history.append(
            {
                "stage": stage,
                "model": response.model,
                "tokens": response.total_tokens,
                "latency_ms": response.latency_ms,
            }
        )

    @property
    def budget_remaining(self) -> int:
        if settings.forge_token_budget <= 0:
            return 999_999_999
        return max(0, settings.forge_token_budget - self.total_tokens)

    def is_budget_exhausted(self) -> bool:
        if settings.forge_token_budget <= 0:
            return False
        return self.total_tokens >= settings.forge_token_budget


class LLMClient:
    """
    Unified LLM client with automatic fallback.
    Supports Groq (primary) and OpenAI (fallback).
    """

    def __init__(self, usage_tracker: UsageTracker | None = None) -> None:
        self._tracker = usage_tracker or UsageTracker()
        self._client = self._build_client()

    def _build_client(self) -> Any:
        provider = settings.forge_llm_provider
        if provider == "groq":
            if not settings.groq_api_key:
                raise ValueError(
                    "GROQ_API_KEY not set. "
                    "Get a free key at https://console.groq.com/keys"
                )
            try:
                from groq import Groq
                return Groq(api_key=settings.groq_api_key)
            except ImportError:
                raise ImportError("groq package not installed: pip install groq")
        elif provider == "openai":
            if not settings.openai_api_key:
                raise ValueError("OPENAI_API_KEY not set.")
            try:
                from openai import OpenAI
                return OpenAI(api_key=settings.openai_api_key)
            except ImportError:
                raise ImportError("openai package not installed: pip install openai")
        else:
            raise ValueError(f"Unknown LLM provider: {provider}")

    def complete(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system: str = "You are a helpful assistant.",
        temperature: float = 0.3,
        max_tokens: int = 2048,
        stage: str = "unknown",
        json_mode: bool = False,
    ) -> LLMResponse:
        """
        Send a chat completion request and return a LLMResponse.
        """
        if self._tracker.is_budget_exhausted():
            logger.warning("Token budget exhausted — returning empty response.")
            return LLMResponse(
                content="[BUDGET_EXHAUSTED]",
                model=model or "unknown",
            )

        model = model or settings.forge_generator_model
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode and settings.forge_llm_provider == "groq":
            kwargs["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        raw = None
        max_retries = 5

        for attempt in range(max_retries):
            try:
                raw = self._client.chat.completions.create(**kwargs)
                break
            except Exception as exc:
                err_msg = str(exc).lower()

                # Handle 404 Model Not Found
                if ("model_not_found" in err_msg or "does not exist" in err_msg) and settings.forge_llm_provider == "groq":
                    fallback = (
                        "openai/gpt-oss-120b"
                        if kwargs["model"] != "openai/gpt-oss-120b"
                        else "openai/gpt-oss-20b"
                    )
                    logger.warning(
                        "Model '%s' not found on Groq. Auto-falling back to '%s'",
                        kwargs["model"],
                        fallback,
                    )
                    kwargs["model"] = fallback
                    continue

                # Handle 429 Rate Limit with exponential backoff & model failover
                if "rate_limit" in err_msg or "429" in err_msg or "rate limit" in err_msg:
                    # If on low-limit model like Qwen, automatically switch to high-quota 120b model
                    if "qwen" in str(kwargs["model"]).lower() and settings.forge_llm_provider == "groq":
                        logger.warning(
                            "Qwen rate limit reached. Auto-switching to high-quota model 'openai/gpt-oss-120b'..."
                        )
                        kwargs["model"] = "openai/gpt-oss-120b"
                        time.sleep(1.0)
                        continue

                    # Extract sleep time from Groq error message (e.g. 'try again in 33.6s')
                    import re
                    match = re.search(r"try again in ([\d\.]+)s", str(exc), re.I)
                    wait_sec = (float(match.group(1)) + 1.0) if match else (2.0 ** attempt + 1.0)
                    logger.warning(
                        "Rate limit reached on model '%s'. Waiting %.1fs before retry %d/%d...",
                        kwargs["model"],
                        wait_sec,
                        attempt + 1,
                        max_retries,
                    )
                    time.sleep(wait_sec)
                    continue

                # Handle 400 JSON validation failure (empty response or token truncation)
                if "json_validate_failed" in err_msg or "failed_generation" in err_msg:
                    # Check if the model returned an empty response vs. truncated JSON
                    is_empty = "'failed_generation': ''" in str(exc) or "failed_generation': ''" in str(exc)
                    if is_empty:
                        wait = 2.0 ** attempt
                        logger.warning(
                            "JSON generation returned empty on model '%s'. "
                            "Retrying in %.1fs (attempt %d/%d)...",
                            kwargs["model"], wait, attempt + 1, max_retries,
                        )
                        time.sleep(wait)
                        continue

                    old_max = kwargs.get("max_tokens", 2048)
                    new_max = min(old_max * 2, 8192)
                    if new_max > old_max:
                        logger.warning(
                            "JSON generation truncated at max_tokens=%d. "
                            "Retrying with max_tokens=%d (attempt %d/%d)...",
                            old_max, new_max, attempt + 1, max_retries,
                        )
                        kwargs["max_tokens"] = new_max
                        continue
                    # Already at max — simple retry with backoff
                    wait = 2.0 ** attempt
                    logger.warning(
                        "JSON generation still failing at max_tokens=%d. "
                        "Retrying in %.1fs (attempt %d/%d)...",
                        new_max, wait, attempt + 1, max_retries,
                    )
                    time.sleep(wait)
                    continue

                logger.error("LLM call failed: %s", exc)
                raise

        if raw is None:
            raise RuntimeError("LLM call failed after all retries.")

        latency = (time.perf_counter() - t0) * 1000
        content = raw.choices[0].message.content or ""

        resp = LLMResponse(
            content=content.strip(),
            model=raw.model,
            prompt_tokens=raw.usage.prompt_tokens if raw.usage else 0,
            completion_tokens=raw.usage.completion_tokens if raw.usage else 0,
            latency_ms=latency,
        )
        self._tracker.record(resp, stage)
        logger.debug(
            "[%s] %s tokens in %.0fms (budget left: %s)",
            stage,
            resp.total_tokens,
            latency,
            self._tracker.budget_remaining,
        )
        return resp

    def judge(
        self,
        prompt: str,
        *,
        system: str = "You are a strict, fair evaluator.",
        **kwargs: Any,
    ) -> LLMResponse:
        """Use the judge model (different from generator to avoid self-preference)."""
        return self.complete(
            prompt,
            model=settings.forge_judge_model,
            system=system,
            stage="judge",
            temperature=0.0,  # deterministic judge
            **kwargs,
        )

    @property
    def tracker(self) -> UsageTracker:
        return self._tracker
