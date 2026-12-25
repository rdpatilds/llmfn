import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from generate_responses import clean
from instruction_data import format_input
from openrouter import PROJECT_DIR, chat, load_api_key

SYSTEM_PROMPT = """Answer the instruction accurately and directly.
- Give only what is asked. Use one to three sentences for explanations unless more detail is requested.
- If asked to choose between categories, choose exactly one, using the most common reading.
- Follow exact wording: use required words unchanged, and respect the grammatical form or figure of speech requested.
- When rewriting or editing, keep the original meaning and change only what is needed.
- When identifying parts of a sentence, give the complete phrase and every match.
- For letters, numbers, sequences or dates, check the result before answering.
- State only facts you are confident of."""

REVISED_PROMPT = """Answer the instruction accurately and directly.
- Give only what is asked. Keep explanations short, but cover the main points.
- If asked to choose between categories, choose exactly one.
- Follow exact wording: use required words unchanged, and respect the grammatical form or figure of speech requested.
- When rewriting or editing, make the requested change and keep the original meaning. Never change whether something happened, or how certain it is.
- When identifying parts of a sentence, give the complete phrase and every match.
- For letters, numbers, sequences or dates, check the result before answering.
- State only facts you are confident of."""

WORKING_PROMPT = SYSTEM_PROMPT + """

Reply in JSON with two fields:
- "working": brief private notes on what the instruction requires and any checks, such as letter counts or arithmetic.
- "answer": the final answer only. The reader sees nothing else, so it must stand alone and not mention the working."""

WORKING_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "worked_answer",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "working": {"type": "string"},
                "answer": {"type": "string"},
            },
            "required": ["working", "answer"],
            "additionalProperties": False,
        },
    },
}


PROMPTS = {"prompt": SYSTEM_PROMPT, "revised": REVISED_PROMPT, "working": WORKING_PROMPT}


def parse_worked_answer(text):
    answer = clean(json.loads(text)["answer"])
    if not answer:
        raise ValueError("Empty answer")
    return answer


def answer(entry, variant, model, api_key):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": PROMPTS[variant]},
            {"role": "user", "content": format_input(entry)},
        ],
        "temperature": 0,
        "seed": 123,
        "max_tokens": 2048,
    }
    parse = clean
    if variant == "working":
        payload |= {"response_format": WORKING_FORMAT, "provider": {"require_parameters": True}}
        parse = parse_worked_answer
    try:
        response, cost = chat(payload, api_key, parse)
    except RuntimeError as error:
        print(f"\nFailed: {entry['instruction'][:80]}: {error}")
        return {**entry, "model_response": None}, 0
    return {**entry, "model_response": response}, cost


def main():
    parser = argparse.ArgumentParser(description="Collect GPT-4o responses with an improved prompt via OpenRouter.")
    parser.add_argument("--variant", choices=list(PROMPTS), default="revised",
                        help="prompt: first system prompt (A); working: A plus a hidden reasoning field (B); "
                             "revised: corrected version of A")
    parser.add_argument("--input", type=Path, default=PROJECT_DIR / "instruction-data.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="openai/gpt-4o")
    parser.add_argument("--limit", type=int, help="only answer the first N entries")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    api_key = load_api_key()
    entries = json.loads(args.input.read_text(encoding="utf-8"))[:args.limit]
    with ThreadPoolExecutor(args.workers) as pool:
        answered = list(tqdm(
            pool.map(lambda entry: answer(entry, args.variant, args.model, api_key), entries),
            total=len(entries), desc=f"Answering with {args.model} ({args.variant})",
        ))

    results = [result for result, _ in answered]
    args.output.write_text(json.dumps(results, indent=4, ensure_ascii=False), encoding="utf-8")
    failed = sum(r["model_response"] is None for r in results)
    print(f"\nAnswered: {len(results) - failed} of {len(results)}")
    print(f"API cost: ${sum(cost for _, cost in answered):.4f}")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
