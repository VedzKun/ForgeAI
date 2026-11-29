"""
forge/llm_client.py
-------------------
Unified LLM abstraction that supports Groq and OpenAI backends.
Tracks token usage for budget enforcement and handles rate limits,
empty JSON responses, and model failover gracefully.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from forge.config import settings

logger = logging.getLogger(__name__)

# Ordered fallback pools on Groq (separate quota buckets per model)
GROQ_GENERATOR_POOL = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "allam-2-7b",
]
GROQ_JUDGE_POOL = [
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
]


def _parse_retry_wait(exc: Exception, default_wait: float) -> float:
    """
    Extract wait duration (in seconds) from Groq error message or Retry-After header.
    Supports formats like '1h2m3s', '1m23.5s', '33.6s', '450ms'.
    """
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        retry_after = headers.get("retry-after") or headers.get("Retry-After")
        if retry_after is not None:
            try:
                return max(0.5, float(retry_after) + 0.5)
            except (TypeError, ValueError):
                pass

    msg = str(exc)
    m = re.search(
        r"try again in\s+(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?(?:([\d.]+)ms)?",
        msg,
        re.I,
    )
    if m and any(m.groups()):
        hours = float(m.group(1) or 0)
        mins = float(m.group(2) or 0)
        secs = float(m.group(3) or 0)
        millis = float(m.group(4) or 0)
        total = hours * 3600.0 + mins * 60.0 + secs + millis / 1000.0
        if total > 0:
            return max(0.5, total + 1.0)

    return default_wait


def _strip_json_fences(text: str) -> str:
    """Remove accidental markdown code fences around JSON output."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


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
        self._dead_models: set[str] = set()
        self._rate_limited_until: dict[str, float] = {}
        self._pacing_delay: float = 0.0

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

    def _pick_groq_fallback(
        self,
        current_model: str,
        stage: str,
        require_json: bool = False,
    ) -> str | None:
        """Pick the best healthy fallback model on Groq."""
        pool = GROQ_JUDGE_POOL if stage == "judge" else GROQ_GENERATOR_POOL
        now = time.monotonic()

        candidates = [
            m for m in pool
            if m != current_model
            and m not in self._dead_models
            and not (require_json and m == "allam-2-7b")
        ]
        # Prefer models whose rate-limit cooldown has already expired
        healthy = [m for m in candidates if self._rate_limited_until.get(m, 0.0) <= now]
        if healthy:
            return healthy[0]
        if candidates:
            # Return the candidate with shortest remaining cooldown
            return min(candidates, key=lambda m: self._rate_limited_until.get(m, 0.0))
        return None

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

        requested_model = model or settings.forge_generator_model
        # Skip models already marked dead or on active cooldown if a better fallback exists
        if settings.forge_llm_provider == "groq":
            now = time.monotonic()
            req_until = self._rate_limited_until.get(requested_model, 0.0)
            if requested_model in self._dead_models or req_until > now:
                alt = self._pick_groq_fallback(requested_model, stage, require_json=json_mode)
                alt_until = self._rate_limited_until.get(alt, 0.0) if alt else float("inf")
                if alt and (alt_until <= now or requested_model in self._dead_models or alt_until < req_until):
                    logger.info(
                        "Skipping cooled-down/unavailable model '%s', using '%s'",
                        requested_model,
                        alt,
                    )
                    requested_model = alt

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]

        kwargs: dict[str, Any] = {
            "model": requested_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode and settings.forge_llm_provider == "groq":
            kwargs["response_format"] = {"type": "json_object"}

        if self._pacing_delay > 0:
            time.sleep(self._pacing_delay)

        t0 = time.perf_counter()
        raw = None
        last_exc: Exception | None = None
        max_retries = 8
        rate_limit_hits_on_model: dict[str, int] = {}
        json_fail_hits = 0

        for attempt in range(max_retries):
            try:
                raw = self._client.chat.completions.create(**kwargs)
                break
            except Exception as exc:
                last_exc = exc
                err_msg = str(exc).lower()
                curr_model = str(kwargs["model"])

                # Handle 404 Model Not Found
                if (
                    ("model_not_found" in err_msg or "does not exist" in err_msg)
                    and settings.forge_llm_provider == "groq"
                ):
                    self._dead_models.add(curr_model)
                    fallback = self._pick_groq_fallback(curr_model, stage, require_json=json_mode)
                    if fallback:
                        logger.warning(
                            "Model '%s' not found on Groq. Auto-falling back to '%s'",
                            curr_model,
                            fallback,
                        )
                        kwargs["model"] = fallback
                        continue
                    logger.error("No fallback Groq model available for '%s'.", curr_model)
                    raise

                # Handle 429 Rate Limit (TPM, RPM, or TPD) with failover + adaptive pacing
                if "rate_limit" in err_msg or "429" in err_msg or "rate limit" in err_msg:
                    wait_sec = _parse_retry_wait(exc, default_wait=min(30.0, 2.0 ** attempt + 1.0))
                    is_daily = (
                        "per day" in err_msg
                        or "tpd" in err_msg
                        or "rpd" in err_msg
                        or wait_sec > 60.0
                    )
                    rate_limit_hits_on_model[curr_model] = (
                        rate_limit_hits_on_model.get(curr_model, 0) + 1
                    )
                    self._pacing_delay = max(self._pacing_delay, 1.0)

                    if settings.forge_llm_provider == "groq":
                        # Always switch immediately off Qwen (1000 OTPM) or daily-exhausted models,
                        # or after repeated 429 hits on the same model
                        should_failover = (
                            "qwen" in curr_model.lower()
                            or is_daily
                            or rate_limit_hits_on_model[curr_model] >= 2
                        )
                        if should_failover:
                            # If TPD/RPD hit, park model for at least 10m so we don't keep poking it every 90s
                            is_true_daily = "per day" in err_msg or "tpd" in err_msg or "rpd" in err_msg
                            cooldown = max(wait_sec, 600.0) if is_true_daily else (wait_sec if wait_sec > 0 else 60.0)
                            self._rate_limited_until[curr_model] = time.monotonic() + cooldown
                            fallback = self._pick_groq_fallback(
                                curr_model, stage, require_json=False
                            )
                            if fallback and fallback != curr_model:
                                now_ts = time.monotonic()
                                fb_wait = max(0.0, self._rate_limited_until.get(fallback, 0.0) - now_ts)
                                if fb_wait <= wait_sec:
                                    logger.warning(
                                        "Rate limit on '%s' (wait=%.1fs, daily=%s). "
                                        "Failing over to '%s' (attempt %d/%d)...",
                                        curr_model,
                                        wait_sec,
                                        is_daily,
                                        fallback,
                                        attempt + 1,
                                        max_retries,
                                    )
                                    kwargs["model"] = fallback
                                    # Small model like allam-2-7b may not support strict response_format
                                    if fallback == "allam-2-7b":
                                        kwargs.pop("response_format", None)
                                    time.sleep(min(max(1.0, fb_wait + 0.5), 45.0))
                                    continue

                    capped_wait = min(wait_sec, 65.0)
                    logger.warning(
                        "Rate limit reached on model '%s'. Waiting %.1fs before retry %d/%d...",
                        curr_model,
                        capped_wait,
                        attempt + 1,
                        max_retries,
                    )
                    time.sleep(capped_wait)
                    continue

                # Handle 400 JSON validation failure (empty response, truncation, or unsupported param)
                if "json_validate_failed" in err_msg or "failed_generation" in err_msg or (
                    "response_format" in err_msg and "400" in err_msg
                ):
                    json_fail_hits += 1
                    is_empty = "'failed_generation': ''" in str(exc) or "failed_generation': ''" in str(exc)

                    # After 2 strict json_mode failures, fall back to plain prompt + fence stripping
                    if json_fail_hits >= 2 and "response_format" in kwargs:
                        logger.warning(
                            "Strict json_mode failing on '%s' — retrying without response_format.",
                            curr_model,
                        )
                        kwargs.pop("response_format", None)
                        time.sleep(1.0)
                        continue

                    if is_empty:
                        wait = min(8.0, 2.0 ** attempt)
                        logger.warning(
                            "JSON generation returned empty on model '%s'. "
                            "Retrying in %.1fs (attempt %d/%d)...",
                            curr_model,
                            wait,
                            attempt + 1,
                            max_retries,
                        )
                        time.sleep(wait)
                        continue

                    old_max = kwargs.get("max_tokens", 2048)
                    new_max = min(old_max * 2, 8192)
                    if new_max > old_max:
                        logger.warning(
                            "JSON generation truncated at max_tokens=%d. "
                            "Retrying with max_tokens=%d (attempt %d/%d)...",
                            old_max,
                            new_max,
                            attempt + 1,
                            max_retries,
                        )
                        kwargs["max_tokens"] = new_max
                        continue

                    wait = min(8.0, 2.0 ** attempt)
                    logger.warning(
                        "JSON generation still failing at max_tokens=%d. "
                        "Retrying in %.1fs (attempt %d/%d)...",
                        new_max,
                        wait,
                        attempt + 1,
                        max_retries,
                    )
                    time.sleep(wait)
                    continue

                logger.error("LLM call failed: %s", exc)
                raise

        if raw is None:
            raise RuntimeError(
                f"LLM call failed after {max_retries} retries on model '{kwargs['model']}'. "
                f"Last error: {last_exc}"
            ) from last_exc

        latency = (time.perf_counter() - t0) * 1000
        content = raw.choices[0].message.content or ""
        if json_mode:
            content = _strip_json_fences(content)
        else:
            content = content.strip()

        resp = LLMResponse(
            content=content,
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
