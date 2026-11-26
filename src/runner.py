import os
import time
from typing import Dict, Any, Optional
from openai import OpenAI, RateLimitError
from dotenv import load_dotenv

load_dotenv()

# Groq USD per 1M tokens
MODEL_PRICING_PER_1M = {
    "openai/gpt-oss-20b": {"input": 0.075, "output": 0.30},
    "openai/gpt-oss-120b": {"input": 0.15, "output": 0.60},
    "qwen/qwen3.8-27b": {"input": 0.80, "output": 4.00},
}

class LLMRunner:
    def __init__(self):
        self.client = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        )

    def estimate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        pricing = MODEL_PRICING_PER_1M.get(model, {"input": 0.15, "output": 0.60})
        return (prompt_tokens / 1_000_000) * pricing["input"] + (
            completion_tokens / 1_000_000
        ) * pricing["output"]

    def generate(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,  # <-- Was 300; reasoning models need headroom
        response_format: Optional[Dict[str, Any]] = None,
        max_retries: int = 5,
    ) -> Dict[str, Any]:
        kwargs = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning_effort": "low",  # <-- Prevents excessive thinking tokens
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if response_format:
            kwargs["response_format"] = response_format

        for attempt in range(max_retries):
            try:
                start = time.perf_counter()
                resp = self.client.chat.completions.create(**kwargs)
                latency_ms = (time.perf_counter() - start) * 1000
                break
            except RateLimitError:
                if attempt == max_retries - 1:
                    raise
                wait_sec = 2 ** (attempt + 1)
                print(f"Rate limit hit on {model}. Backing off {wait_sec}s...")
                time.sleep(wait_sec)

        usage = resp.usage
        p_tok = usage.prompt_tokens if usage else 0
        c_tok = usage.completion_tokens if usage else 0

        return {
            "text": resp.choices[0].message.content.strip(),
            "latency_ms": round(latency_ms, 2),
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "cost_usd": round(self.estimate_cost(model, p_tok, c_tok), 6),
        }