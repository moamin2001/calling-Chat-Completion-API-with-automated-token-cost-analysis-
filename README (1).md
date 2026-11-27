# Chat Completions Cost Tracker

A small Python script that calls the OpenAI Chat Completions API and automatically reports token usage and cost for every call. Each call is also appended to a CSV log, so you can summarise total spend per model later.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
# then put your API key in .env
```

## Usage

```bash
# Send a prompt and see tokens and cost
python chat_cost.py "Explain recursion in two sentences."

# Choose a model, set a system message, cap output tokens
python chat_cost.py "Summarise this idea" --model gpt-4o --system "Be concise." --max-tokens 200

# Summarise all logged calls, grouped by model
python chat_cost.py --report
```

Example output:

```
--- Usage ---
Model        : gpt-4o-mini-2024-07-18
Prompt tokens: 24
Output tokens: 58
Total tokens : 82
Input cost   : $0.000004
Output cost  : $0.000035
Total cost   : $0.000038
Latency      : 1.12 s
```

## How it works

- Token counts come from the `usage` field the API returns, so they match what you are billed for.
- Cost = tokens / 1,000,000 × the model's rate in `pricing.json`. The model name the API reports is matched to the closest entry, so dated snapshots (for example `gpt-4o-mini-2024-07-18`) use the `gpt-4o-mini` rate.
- If `tiktoken` is installed, a rough prompt-token estimate is printed before the call.
- Calls are logged to `usage_log.csv` (ignored by git). Use `--no-log` to skip logging.

## Keeping prices correct

`pricing.json` holds USD per 1M tokens. Prices change, so check your provider's pricing page and update the file before relying on the cost figures. To track a new model, add an entry:

```json
"your-model-name": { "input_per_1m": 0.0, "output_per_1m": 0.0 }
```

## Files

- `chat_cost.py`: the script
- `pricing.json`: per-model rates
- `requirements.txt`: dependencies
- `.env.example`: template for your `.env` (never commit the real `.env`)
