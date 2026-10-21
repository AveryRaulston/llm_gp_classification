"""Thin async client for a local vLLM server (OpenAI-compatible API).

Install in your GP project's environment (NOT the vLLM one):
    uv pip install openai

Quick check that the server answers:
    python llm_client.py
"""

from __future__ import annotations

import ast
import asyncio
import json
import re
import time
from pathlib import Path

from openai import AsyncOpenAI

BASE_URL = "http://127.0.0.1:8000/v1"
API_KEY = "EMPTY"  # vLLM ignores it unless the server was started with --api-key

# Sampling presets from the Qwen3-8B-AWQ model card. top_k and min_p are not
# standard OpenAI parameters, so they travel in extra_body (see _request_kwargs).
# presence_penalty=1.5 is the card's advice for quantized models.
NON_THINKING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5)
THINKING = dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5)

_OPENAI_PARAMS = {"temperature", "top_p", "presence_penalty", "frequency_penalty",
                  "max_tokens", "n", "seed", "stop"}

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_CODE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


class LLMClient:
    def __init__(self, base_url: str = BASE_URL, api_key: str = API_KEY,
                 log_path: str | Path = "llm_calls.jsonl",
                 max_concurrency: int = 32, timeout: float = 300.0):
        # max_retries: the SDK retries connection errors and 5xx responses itself.
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key,
                                  timeout=timeout, max_retries=2)
        self.log_path = Path(log_path)
        # The semaphore caps how many requests are in flight. vLLM batches whatever
        # arrives, so this mostly protects you from queueing thousands at once.
        self.sem = asyncio.Semaphore(max_concurrency)
        self.model: str | None = None

    async def model_name(self) -> str:
        """The id the server registered (the path given to `vllm serve`)."""
        if self.model is None:
            models = await self.client.models.list()
            self.model = models.data[0].id
        return self.model

    def _request_kwargs(self, thinking: bool, overrides: dict) -> dict:
        params = {**(THINKING if thinking else NON_THINKING), **overrides}
        kwargs = {k: v for k, v in params.items() if k in _OPENAI_PARAMS}
        extra = {k: v for k, v in params.items() if k not in _OPENAI_PARAMS}
        # Qwen3's hard switch for thinking; vLLM passes it to the chat template.
        extra["chat_template_kwargs"] = {"enable_thinking": thinking}
        kwargs["extra_body"] = extra
        return kwargs

    async def chat(self, messages: list[dict], *, thinking: bool = False,
                   max_tokens: int = 2048, n: int = 1, seed: int | None = None,
                   tag: str | None = None, **overrides) -> list[dict]:
        """One request -> n completions. Returns one record per completion.

        n > 1 asks for several samples of the same prompt; the server processes
        the shared prompt once, so this is cheaper than n separate requests.
        """
        model = await self.model_name()
        kwargs = self._request_kwargs(thinking, {**overrides, "max_tokens": max_tokens, "n": n})
        if seed is not None:
            kwargs["seed"] = seed

        async with self.sem:
            t0 = time.time()
            resp = await self.client.chat.completions.create(model=model, messages=messages, **kwargs)
            elapsed = time.time() - t0

        records = []
        for choice in resp.choices:
            text = choice.message.content or ""
            # With --reasoning-parser, thinking arrives in `reasoning`; without it,
            # it arrives inline as <think>...</think>. Handle both.
            reasoning = getattr(choice.message, "reasoning", None)
            if reasoning is None:
                m = _THINK_RE.search(text)
                if m:
                    reasoning = m.group(1).strip()
                    text = _THINK_RE.sub("", text).strip()
            records.append({
                "tag": tag,
                "time": t0,
                "elapsed_s": round(elapsed, 3),
                "model": model,
                "messages": messages,
                "params": {k: v for k, v in kwargs.items() if k != "extra_body"} | kwargs["extra_body"],
                "index": choice.index,
                "text": text,
                "reasoning": reasoning,
                # "length" means max_tokens cut the answer off.
                "finish_reason": choice.finish_reason,
                "prompt_tokens": resp.usage.prompt_tokens if resp.usage else None,
                "completion_tokens": resp.usage.completion_tokens if resp.usage else None,
            })
        self._log(records)
        return records

    async def chat_many(self, batch: list[list[dict]], **kwargs) -> list[list[dict] | Exception]:
        """Send many conversations at once. Order matches `batch`.

        A failed request comes back as its Exception instead of crashing the
        whole generation, so one bad call doesn't lose the population.
        """
        tasks = [self.chat(messages, **kwargs) for messages in batch]
        return await asyncio.gather(*tasks, return_exceptions=True)

    def _log(self, records: list[dict]) -> None:
        # Append-only JSONL: one line per completion. This is your replay log.
        with self.log_path.open("a") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")


def extract_code(text: str) -> str | None:
    """Pull the last fenced Python block out of a reply; None if absent or invalid."""
    blocks = _CODE_RE.findall(text)
    if not blocks:
        return None
    code = blocks[-1].strip()
    try:
        ast.parse(code)  # syntax check only; nothing is executed
    except SyntaxError:
        return None
    return code


async def _smoke_test() -> None:
    llm = LLMClient()
    print("model:", await llm.model_name())
    [rec] = await llm.chat(
        [{"role": "user", "content": "Write a Python function add(a, b). Reply with one code block."}],
        tag="smoke",
    )
    print(rec["text"])
    print("finish_reason:", rec["finish_reason"], "| tokens:", rec["completion_tokens"],
          "| seconds:", rec["elapsed_s"])
    print("extracted:", extract_code(rec["text"]) is not None)


if __name__ == "__main__":
    asyncio.run(_smoke_test())
