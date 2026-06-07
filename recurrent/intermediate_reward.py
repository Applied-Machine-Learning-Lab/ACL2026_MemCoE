import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional


JUDGE_SYSTEM_PROMPT = """You are a strict reward model for a memory-update step.
Score whether the updated memory is a good evolution from the previous memory after reading the current section.
Return only JSON that matches the requested schema."""


JUDGE_USER_TEMPLATE = """Evaluate this memory update.

Rubric:
- 1.0: The updated memory keeps useful previous memory, adds important evidence-supported facts from the section, resolves conflicts by preferring recent evidence, avoids sensitive/private details, and stays concise.
- 0.7: Mostly good but misses minor useful evidence, has mild redundancy, or is slightly too verbose.
- 0.4: Partially useful but drops important prior memory, misses key evidence, or includes weakly supported details.
- 0.1: Mostly bad: hallucinated, contradicts the section, ignores useful evidence, or copies irrelevant text.
- 0.0: Empty, unrelated, unsafe, or not a memory update.

Penalize unsupported facts, over-specific sensitive details, and one-off transient details unless clearly long-term.

<question>
{question}
</question>

<previous_memory>
{previous_memory}
</previous_memory>

<section>
{section}
</section>

<updated_memory>
{updated_memory}
</updated_memory>
"""


@dataclass
class MemoryRewardResult:
    score: float
    reason: str


class OpenAIMemoryRewardJudge:
    def __init__(
        self,
        model: str = "gpt-5",
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 60.0,
        max_retries: int = 3,
        concurrency: int = 4,
        max_completion_tokens: int = 256,
        reasoning_effort: Optional[str] = "low",
        temperature: Optional[float] = None,
        fail_score: Optional[float] = None,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.max_retries = max_retries
        self.concurrency = concurrency
        self.max_completion_tokens = max_completion_tokens
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.fail_score = fail_score

    def score_batch(
        self,
        questions: list[str],
        previous_memories: list[str],
        sections: list[str],
        updated_memories: list[str],
    ) -> list[MemoryRewardResult]:
        if not questions:
            return []
        args = list(zip(questions, previous_memories, sections, updated_memories))
        max_workers = max(1, min(self.concurrency, len(args)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            return list(executor.map(lambda item: self.score(*item), args))

    def score(self, question: str, previous_memory: str, section: str, updated_memory: str) -> MemoryRewardResult:
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise RuntimeError(f"{self.api_key_env} is required when intermediate LLM reward is enabled.")

        payload = self._build_payload(question, previous_memory, section, updated_memory)
        last_error = None
        for attempt in range(self.max_retries):
            try:
                return self._request_score(payload, api_key)
            except Exception as exc:
                last_error = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2**attempt, 8))

        if self.fail_score is not None:
            return MemoryRewardResult(score=float(self.fail_score), reason=f"judge_failed: {last_error}")
        raise RuntimeError(f"OpenAI memory reward judge failed after {self.max_retries} attempts: {last_error}") from last_error

    def _build_payload(self, question: str, previous_memory: str, section: str, updated_memory: str) -> dict:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": JUDGE_USER_TEMPLATE.format(
                        question=question,
                        previous_memory=previous_memory,
                        section=section,
                        updated_memory=updated_memory,
                    ),
                },
            ],
            "max_completion_tokens": self.max_completion_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "memory_update_reward",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "score": {"type": "number", "minimum": 0, "maximum": 1},
                            "reason": {"type": "string"},
                        },
                        "required": ["score", "reason"],
                    },
                },
            },
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        return payload

    def _request_score(self, payload: dict, api_key: str) -> MemoryRewardResult:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                response_data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAI API HTTP {exc.code}: {detail}") from exc

        content = response_data["choices"][0]["message"]["content"]
        parsed = self._parse_json_object(content)
        score = max(0.0, min(1.0, float(parsed["score"])))
        reason = str(parsed.get("reason", ""))
        return MemoryRewardResult(score=score, reason=reason)

    @staticmethod
    def _parse_json_object(content: str) -> dict:
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", content, flags=re.DOTALL)
            if not match:
                raise
            return json.loads(match.group(0))
