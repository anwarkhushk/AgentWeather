from datetime import datetime, timezone
import time
from typing import Callable
import requests

from phase4.config import (
    GROQ_API_KEY,
    GROQ_API_URL,
    GROQ_MAX_RETRIES,
    GROQ_MODEL,
    GROQ_TIMEOUT_SECONDS,
)
from phase4.state import AgentCallLogEntry


class LLMClient:
    """
    Groq-compatible LLM client with automatic latency measurement, retry support,
    complete call & failure logging, and deterministic fallback execution.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = GROQ_MODEL,
        api_url: str = GROQ_API_URL,
        timeout_seconds: int = GROQ_TIMEOUT_SECONDS,
        max_retries: int = GROQ_MAX_RETRIES,
        http_post_fn: Callable | None = None,
    ):
        self.api_key = GROQ_API_KEY if api_key is None else api_key.strip()
        self.model = model
        self.api_url = api_url
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, int(max_retries))
        self.http_post_fn = http_post_fn or requests.post

    def generate_with_fallback(
        self,
        run_id: str,
        agent_name: str,
        system_prompt: str,
        user_prompt: str,
        fallback_fn: Callable[[], str],
    ) -> tuple[str, str, AgentCallLogEntry]:
        """
        Invoke the configured LLM and return:
        (output_text, source, call_log_entry)
        where source is "llm" on success or "deterministic_fallback" when the
        API key is unconfigured or the remote LLM call fails.
        """
        call_timestamp = datetime.now(timezone.utc).isoformat()
        full_prompt = f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_prompt}"
        start_time = time.perf_counter()

        if not self.api_key:
            fallback_text = fallback_fn()
            latency_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
            log_entry: AgentCallLogEntry = {
                "run_id": run_id,
                "timestamp": call_timestamp,
                "agent_name": agent_name,
                "prompt": full_prompt,
                "response": fallback_text,
                "latency_ms": latency_ms,
                "status": "FAILED_FALLBACK_USED",
                "error": "GROQ_API_KEY not configured; deterministic fallback used.",
                "model": f"{self.model} (fallback)",
            }
            return fallback_text, "deterministic_fallback", log_entry

        last_error = ""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 700,
        }

        for _attempt in range(self.max_retries + 1):
            try:
                response = self.http_post_fn(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                if response.status_code != 200:
                    raise RuntimeError(
                        f"HTTP {response.status_code}: {getattr(response, 'text', '')[:300]}"
                    )
                body = response.json()
                content = (
                    body["choices"][0]["message"]["content"].strip()
                )
                if not content:
                    raise RuntimeError("Empty LLM response content.")

                latency_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
                log_entry = {
                    "run_id": run_id,
                    "timestamp": call_timestamp,
                    "agent_name": agent_name,
                    "prompt": full_prompt,
                    "response": content,
                    "latency_ms": latency_ms,
                    "status": "SUCCESS",
                    "error": "",
                    "model": self.model,
                }
                return content, "llm", log_entry
            except Exception as exc:
                last_error = str(exc)

        fallback_text = fallback_fn()
        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        log_entry = {
            "run_id": run_id,
            "timestamp": call_timestamp,
            "agent_name": agent_name,
            "prompt": full_prompt,
            "response": fallback_text,
            "latency_ms": latency_ms,
            "status": "FAILED",
            "error": last_error,
            "model": self.model,
        }
        return fallback_text, "deterministic_fallback", log_entry
