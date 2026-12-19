"""Grounded answer generation via an OpenAI-compatible endpoint (Groq by default) with tenacity retries."""
from __future__ import annotations

import re
from typing import Optional

from loguru import logger
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

from app.config import Settings
from app.rag.retriever import RetrievalResult

SYSTEM_PROMPT = """You are a principal software architect answering questions about ONE specific repository.
You are given a retrieval context: file roles, explicit dependency paths extracted from the AST
(`A --[TYPE]--> B` means A depends on B), blast-radius lists, and numbered code snippets.

Rules:
1. Ground every claim in the context. If the context is insufficient, say exactly what is missing - never invent files.
2. Cite files as `path:Lstart-Lend` (use the line numbers shown in the snippets). Always use exact repo-relative paths.
3. For impact analysis ("what breaks if I modify X?") structure the answer as: Direct dependents, Transitive dependents
   (with the dependency chain), Risk level and why, Tests that cover it (TESTS_TARGET edges), Safe-change checklist.
4. For code-flow questions give an ordered step list following the dependency chain, one step per file.
5. For architecture questions describe roles (ENTRYPOINT, API_ROUTER, CORE_SERVICE, DATA_MODEL, UTILITY, CONFIG, TEST)
   and how they connect. Mention circular dependencies or hubs when relevant.
Be concise and precise."""

_THINK = re.compile(r"<think>.*?</think>", re.S)


class LLMNotConfigured(Exception):
    pass


class Generator:
    def __init__(self, settings: Settings):
        self.s = settings
        self._client = None

    @property
    def enabled(self) -> bool:
        return bool(self.s.groq_api_key)

    def _get_client(self):
        if not self.enabled:
            raise LLMNotConfigured("GROQ_API_KEY is not set")
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=self.s.groq_api_key, base_url=self.s.llm_base_url,
                                       timeout=self.s.llm_timeout_seconds, max_retries=0)
        return self._client

    async def _chat(self, messages: list[dict], max_tokens: int) -> str:
        import openai

        retryable = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)

        @retry(retry=retry_if_exception_type(retryable), stop=stop_after_attempt(self.s.llm_max_retries),
               wait=wait_random_exponential(multiplier=1, max=30), reraise=True,
               before_sleep=lambda rs: logger.warning("LLM retry #{} after {}", rs.attempt_number, rs.outcome.exception()))
        async def _call() -> str:
            resp = await self._get_client().chat.completions.create(
                model=self.s.llm_model, messages=messages, temperature=0.1, max_tokens=max_tokens)
            return (resp.choices[0].message.content or "").strip()

        return _THINK.sub("", await _call()).strip()

    async def answer(self, question: str, result: RetrievalResult) -> str:
        user = f"{result.context}\n\n---\nQuestion ({result.intent}): {question}"
        return await self._chat([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}], 1800)

    async def summarize_file(self, path: str, role: str, code: str) -> Optional[str]:
        prompt = (f"In 1-2 sentences (max 45 words) state what the file `{path}` (role: {role}) is responsible for "
                  f"and its key symbols. Output only the summary.\n\n```\n{code[:6000]}\n```")
        try:
            return await self._chat([{"role": "user", "content": prompt}], 160)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM summary failed for {}: {}", path, exc)
            return None

    @staticmethod
    def extractive_answer(question: str, result: RetrievalResult) -> str:
        """Deterministic fallback when no LLM is configured: surface the retrieved structure directly."""
        lines = [f"_LLM not configured (set GROQ_API_KEY) - showing retrieved graph context for: {question}_", "",
                 f"**Intent:** {result.intent}", f"**Anchor files:** {', '.join(result.anchors) or 'none'}", ""]
        if result.paths:
            lines += ["**Dependency paths:**"] + [f"- {p}" for p in result.paths[:12]]
        for a, br in result.blast.items():
            if br:
                lines.append(f"- Blast radius of `{a}`: " + ", ".join(sorted(br)[:15]))
        return "\n".join(lines)
