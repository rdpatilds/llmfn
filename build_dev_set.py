import argparse
import json
import random
from pathlib import Path

from openrouter import PROJECT_DIR


def main():
    parser = argparse.ArgumentParser(description="Pick all imperfect answers plus a random sample of perfect ones.")
    parser.add_argument("--input", type=Path, default=PROJECT_DIR / "judge-results-gpt4o.json")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "experiments" / "dev-set.json")
    parser.add_argument("--perfect", type=int, default=100, help="number of perfect answers to sample")
    parser.add_argument("--exclude", type=Path, help="earlier dev set whose perfect answers must not be reused")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    results = json.loads(args.input.read_text(encoding="utf-8"))
    used = set()
    if args.exclude:
        used = {(r["instruction"], r["input"]) for r in json.loads(args.exclude.read_text(encoding="utf-8"))}
    imperfect = [r for r in results if r["judge_score"] < 100]
    perfect = [r for r in results if r["judge_score"] == 100 and (r["instruction"], r["input"]) not in used]
    chosen = imperfect + random.Random(args.seed).sample(perfect, args.perfect)

    dev_set = [
        {
            "instruction": r["instruction"],
            "input": r["input"],
            "output": r["output"],
            "original_score": r["judge_score"],
        }
        for r in chosen
    ]
    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(dev_set, indent=4, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(imperfect)} imperfect and {args.perfect} perfect entries to {args.output}")


if __name__ == "__main__":
    main()
