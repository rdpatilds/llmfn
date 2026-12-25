import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from instruction_data import format_input
from openrouter import PROJECT_DIR, chat, load_api_key


def clean(text):
    return text.replace("### Response:", "").strip()


def answer(entry, model, api_key):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": format_input(entry)}],
        "temperature": 0,
        "seed": 123,
        "max_tokens": 2048,
    }
    try:
        response, cost = chat(payload, api_key, clean)
    except RuntimeError as error:
        print(f"\nFailed: {entry['instruction'][:80]}: {error}")
        return {**entry, "model_response": None}, 0
    return {**entry, "model_response": response}, cost


def main():
    parser = argparse.ArgumentParser(description="Collect model responses for an instruction dataset via OpenRouter.")
    parser.add_argument("--input", type=Path, default=PROJECT_DIR / "instruction-data.json")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "instruction-data-with-response-gpt4o.json")
    parser.add_argument("--model", default="openai/gpt-4o")
    parser.add_argument("--limit", type=int, help="only answer the first N entries")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    api_key = load_api_key()
    entries = json.loads(args.input.read_text(encoding="utf-8"))[:args.limit]
    with ThreadPoolExecutor(args.workers) as pool:
        answered = list(tqdm(
            pool.map(lambda entry: answer(entry, args.model, api_key), entries),
            total=len(entries), desc=f"Answering with {args.model}",
        ))

    results = [result for result, _ in answered]
    args.output.write_text(json.dumps(results, indent=4), encoding="utf-8")
    failed = sum(r["model_response"] is None for r in results)
    print(f"\nAnswered: {len(results) - failed} of {len(results)}")
    print(f"API cost: ${sum(cost for _, cost in answered):.4f}")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
