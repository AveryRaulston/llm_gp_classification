"""Run tabmemcheck's run_all_tests() on one dataset, using our self-hosted Qwen
(through LLMClient) instead of an OpenAI model."""

import asyncio
import threading
import sys
from pathlib import Path

import pandas as pd
import tabmemcheck

from llm_client import LLMClient

DATASET = sys.argv[1]  # relative to the directory you run this from

# tabmemcheck 0.1.6 detects text columns with `dtype == "object"`; pandas >= 3 gives
# them a new string dtype instead, which crashes its first token test.
pd.set_option("future.infer_string", False)


class QwenLLM(tabmemcheck.LLM_Interface):
    """Lets tabmemcheck (which makes blocking calls) use our async LLMClient."""

    def __init__(self, client: LLMClient):
        self.client = client
        self.chat_mode = True  # tabmemcheck will call chat_completion()
        # One event loop in a background thread for every request. asyncio.run() per
        # call would make a new loop each time, and the AsyncOpenAI client's pooled
        # connections break when reused on a different loop.
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()
        self.model = self._run(client.model_name())

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def chat_completion(self, messages, temperature, max_tokens):
        record = self._run(self.client.chat(
            messages,
            thinking=False,
            max_tokens=max_tokens,
            temperature=temperature,  # tabmemcheck passes 0 (the paper's setting)
            # LLMClient's default preset has presence_penalty=1.5, which penalizes
            # tokens already generated -- i.e. the digits and commas a CSV row repeats.
            presence_penalty=0.0,
            tag="tabmemcheck",
        ))
        return record["text"]

    def __repr__(self):
        return self.model


if __name__ == "__main__":
    # tabmemcheck silently falls back to its bundled copy of a dataset (e.g. iris.csv)
    # if the path doesn't exist, so check it first.
    if not Path(DATASET).is_file():
        raise FileNotFoundError(Path(DATASET).resolve())
    tabmemcheck.run_all_tests(DATASET, QwenLLM(LLMClient()), few_shot_csv_files=["adult-train.csv", "openml-diabetes.csv", "uci-wine.csv", "california-housing.csv"])
