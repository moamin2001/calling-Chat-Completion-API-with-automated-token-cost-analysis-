"""Call the OpenAI Chat Completions API and report token usage and cost.

Every call is appended to a CSV log, so `--report` can summarise spend later.
Prices live in pricing.json (USD per 1M tokens) and are easy to update.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

PRICING_FILE = Path(__file__).with_name("pricing.json")
LOG_FILE = Path("usage_log.csv")
LOG_FIELDS = [
    "timestamp",
    "model",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "input_cost_usd",
    "output_cost_usd",
    "total_cost_usd",
    "latency_s",
]


@dataclass
class Usage:
    model: str
    prompt_tokens: int
    completion_tokens: int
    input_cost: float
    output_cost: float
    latency_s: float

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def total_cost(self) -> float:
        return self.input_cost + self.output_cost

    def summary(self) -> str:
        return "\n".join(
            [
                f"Model        : {self.model}",
                f"Prompt tokens: {self.prompt_tokens:,}",
                f"Output tokens: {self.completion_tokens:,}",
                f"Total tokens : {self.total_tokens:,}",
                f"Input cost   : ${self.input_cost:.6f}",
                f"Output cost  : ${self.output_cost:.6f}",
                f"Total cost   : ${self.total_cost:.6f}",
                f"Latency      : {self.latency_s:.2f} s",
            ]
        )


def load_pricing(path: Path = PRICING_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["models"]


def rates_for(model: str, pricing: dict) -> dict:
    """Exact match first, then the longest prefix (e.g. a dated model snapshot)."""
    if model in pricing:
        return pricing[model]
    matches = [name for name in pricing if model.startswith(name)]
    if matches:
        return pricing[max(matches, key=len)]
    raise KeyError(f"No pricing for model '{model}'. Add it to {PRICING_FILE.name}.")


def compute_cost(prompt_tokens: int, completion_tokens: int, rates: dict) -> tuple[float, float]:
    input_cost = prompt_tokens / 1_000_000 * rates["input_per_1m"]
    output_cost = completion_tokens / 1_000_000 * rates["output_per_1m"]
    return input_cost, output_cost


def estimate_prompt_tokens(messages: list[dict], model: str) -> int | None:
    """Rough pre-call estimate. Returns None if tiktoken is not installed."""
    try:
        import tiktoken
    except ImportError:
        return None
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("o200k_base")
    # ~3 tokens of framing per message plus 3 for the reply primer.
    return sum(3 + len(enc.encode(m["content"])) for m in messages) + 3


def chat(messages: list[dict], model: str, api_key: str, max_tokens: int | None, pricing: dict):
    from openai import OpenAI  # imported here so --report works without the SDK

    client = OpenAI(api_key=api_key)
    kwargs = {"model": model, "messages": messages}
    if max_tokens:
        kwargs["max_completion_tokens"] = max_tokens

    start = time.perf_counter()
    response = client.chat.completions.create(**kwargs)
    latency = time.perf_counter() - start

    served_model = response.model  # the exact snapshot the API used
    prompt_tokens = response.usage.prompt_tokens
    completion_tokens = response.usage.completion_tokens
    input_cost, output_cost = compute_cost(
        prompt_tokens, completion_tokens, rates_for(served_model, pricing)
    )
    usage = Usage(served_model, prompt_tokens, completion_tokens, input_cost, output_cost, latency)
    return response.choices[0].message.content, usage


def log_usage(usage: Usage, path: Path = LOG_FILE) -> None:
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(LOG_FIELDS)
        writer.writerow(
            [
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                usage.model,
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens,
                f"{usage.input_cost:.8f}",
                f"{usage.output_cost:.8f}",
                f"{usage.total_cost:.8f}",
                f"{usage.latency_s:.3f}",
            ]
        )


def print_report(path: Path = LOG_FILE) -> int:
    if not path.exists():
        print(f"No log found at {path}. Make a call first.", file=sys.stderr)
        return 1

    totals: dict[str, dict] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t = totals.setdefault(row["model"], {"calls": 0, "prompt": 0, "completion": 0, "cost": 0.0})
            t["calls"] += 1
            t["prompt"] += int(row["prompt_tokens"])
            t["completion"] += int(row["completion_tokens"])
            t["cost"] += float(row["total_cost_usd"])

    header = f"{'Model':<28}{'Calls':>7}{'Prompt tok':>14}{'Output tok':>14}{'Cost (USD)':>14}"
    print(header)
    print("-" * len(header))
    for model, t in sorted(totals.items()):
        print(f"{model:<28}{t['calls']:>7}{t['prompt']:>14,}{t['completion']:>14,}{t['cost']:>14.6f}")
    print("-" * len(header))
    print(
        f"{'TOTAL':<28}{sum(t['calls'] for t in totals.values()):>7}"
        f"{sum(t['prompt'] for t in totals.values()):>14,}"
        f"{sum(t['completion'] for t in totals.values()):>14,}"
        f"{sum(t['cost'] for t in totals.values()):>14.6f}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat Completions call with token and cost analysis.")
    parser.add_argument("prompt", nargs="?", help="User prompt to send")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    parser.add_argument("--system", default="You are a helpful assistant.", help="System message")
    parser.add_argument("--max-tokens", type=int, default=None, help="Cap on output tokens")
    parser.add_argument("--no-log", action="store_true", help="Do not write to the CSV log")
    parser.add_argument("--report", action="store_true", help="Summarise the usage log and exit")
    args = parser.parse_args()

    if args.report:
        return print_report()
    if not args.prompt:
        parser.error("a prompt is required unless --report is used")

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY is not set. Add it to your .env file.", file=sys.stderr)
        return 1

    pricing = load_pricing()
    messages = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": args.prompt},
    ]

    estimate = estimate_prompt_tokens(messages, args.model)
    if estimate is not None:
        print(f"(estimated prompt tokens: {estimate:,})\n")

    try:
        text, usage = chat(messages, args.model, api_key, args.max_tokens, pricing)
    except KeyError as exc:
        print(f"Error: {exc.args[0]}", file=sys.stderr)
        return 1
    except Exception as exc:  # openai raises several distinct error types
        print(f"API error: {exc}", file=sys.stderr)
        return 1

    print(text)
    print("\n--- Usage ---")
    print(usage.summary())

    if not args.no_log:
        log_usage(usage)
    return 0


if __name__ == "__main__":
    sys.exit(main())
