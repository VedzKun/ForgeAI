"""
tests/unit/test_llm_client.py
-----------------------------
Unit tests for LLMClient retry logic, wait-time parsing, model failover,
and JSON mode recovery.
"""
from unittest.mock import MagicMock, patch

import pytest

from forge.llm_client import LLMClient, UsageTracker, _parse_retry_wait, _strip_json_fences


class TestHelpers:
    def test_parse_retry_wait_minutes_and_seconds(self):
        exc = Exception("Please try again in 1m23.5s.")
        assert _parse_retry_wait(exc, 5.0) == pytest.approx(84.5)

    def test_parse_retry_wait_milliseconds(self):
        exc = Exception("Please try again in 450ms.")
        assert _parse_retry_wait(exc, 5.0) == pytest.approx(1.45)

    def test_parse_retry_wait_header(self):
        exc = Exception("rate limit")
        exc.response = MagicMock(headers={"Retry-After": "12"})
        assert _parse_retry_wait(exc, 5.0) == pytest.approx(12.5)

    def test_strip_json_fences(self):
        assert _strip_json_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
        assert _strip_json_fences('{"a": 1}') == '{"a": 1}'


class TestRetryAndFailover:
    def _make_completion(self, content: str, model: str = "openai/gpt-oss-20b"):
        resp = MagicMock()
        resp.model = model
        resp.choices = [MagicMock(message=MagicMock(content=content))]
        resp.usage = MagicMock(prompt_tokens=10, completion_tokens=10)
        return resp

    @patch("forge.llm_client.time.sleep")
    def test_rate_limit_failover_to_next_groq_model(self, mock_sleep, monkeypatch):
        from forge.config import settings

        monkeypatch.setattr(settings, "forge_llm_provider", "groq")
        monkeypatch.setattr(settings, "groq_api_key", "gsk_test")
        monkeypatch.setattr(settings, "forge_generator_model", "openai/gpt-oss-120b")

        client = LLMClient.__new__(LLMClient)
        client._tracker = UsageTracker()
        client._dead_models = set()
        client._rate_limited_until = {}
        client._pacing_delay = 0.0

        mock_api = MagicMock()
        mock_api.chat.completions.create.side_effect = [
            Exception("Error code: 429 - tokens per day (TPD) exceeded. Please try again in 10m."),
            self._make_completion("Fallback answer", model="openai/gpt-oss-20b"),
        ]
        client._client = mock_api

        res = client.complete("Hello?", stage="agent_chat")
        assert res.content == "Fallback answer"
        assert res.model == "openai/gpt-oss-20b"
        second_call_model = mock_api.chat.completions.create.call_args_list[1].kwargs["model"]
        assert second_call_model == "openai/gpt-oss-20b"

        # Next call should skip 120b immediately (parked in _rate_limited_until)
        mock_api.chat.completions.create.side_effect = [
            self._make_completion("Direct 20b answer", model="openai/gpt-oss-20b"),
        ]
        res2 = client.complete("Second question?", stage="agent_chat")
        assert res2.content == "Direct 20b answer"
        assert mock_api.chat.completions.create.call_args_list[2].kwargs["model"] == "openai/gpt-oss-20b"

    @patch("forge.llm_client.time.sleep")
    def test_json_mode_drops_response_format_after_empty_failures(self, mock_sleep, monkeypatch):
        from forge.config import settings

        monkeypatch.setattr(settings, "forge_llm_provider", "groq")
        monkeypatch.setattr(settings, "groq_api_key", "gsk_test")

        client = LLMClient.__new__(LLMClient)
        client._tracker = UsageTracker()
        client._dead_models = set()
        client._rate_limited_until = {}
        client._pacing_delay = 0.0

        mock_api = MagicMock()
        mock_api.chat.completions.create.side_effect = [
            Exception("400 json_validate_failed 'failed_generation': ''"),
            Exception("400 json_validate_failed 'failed_generation': ''"),
            self._make_completion('```json\n{"score": 0.9}\n```'),
        ]
        client._client = mock_api

        res = client.complete("Score", json_mode=True, stage="judge", model="openai/gpt-oss-20b")
        assert res.content == '{"score": 0.9}'
        third_call_kwargs = mock_api.chat.completions.create.call_args_list[2].kwargs
        assert "response_format" not in third_call_kwargs

    @patch("forge.llm_client.time.sleep")
    def test_runtime_error_preserves_last_exception(self, mock_sleep, monkeypatch):
        from forge.config import settings

        monkeypatch.setattr(settings, "forge_llm_provider", "openai")
        monkeypatch.setattr(settings, "openai_api_key", "sk_test")

        client = LLMClient.__new__(LLMClient)
        client._tracker = UsageTracker()
        client._dead_models = set()
        client._rate_limited_until = {}
        client._pacing_delay = 0.0

        mock_api = MagicMock()
        mock_api.chat.completions.create.side_effect = Exception("429 Rate limit reached: TPM 8000")
        client._client = mock_api

        with pytest.raises(RuntimeError, match="TPM 8000"):
            client.complete("Hello?", stage="agent_chat", model="openai/gpt-oss-120b")
