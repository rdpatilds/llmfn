import argparse
import json
import statistics
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def describe(name, rows):
    scores = [r["judge_score"] for r in rows]
    words = [len(r["model_response"].split()) for r in rows]
    print(f"  {name:<24} mean {statistics.mean(scores):6.2f}  perfect {sum(s == 100 for s in scores):>4}"
          f"  below 90 {sum(s < 90 for s in scores):>3}  mean words {statistics.mean(words):5.1f}")


def main():
    parser = argparse.ArgumentParser(description="Compare judged runs of the dev set, entry by entry.")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument("--margin", type=int, default=5, help="score change that counts as better or worse")
    args = parser.parse_args()

    paths = [args.baseline, *args.candidates]
    runs = [load(path) for path in paths]
    keys = [[(r["instruction"], r["input"], r["output"]) for r in run] for run in runs]
    if any(k != keys[0] for k in keys):
        raise SystemExit("The files do not contain the same entries in the same order")
    unscored = {i for run in runs for i, r in enumerate(run) if r["judge_score"] is None}
    if unscored:
        print(f"Skipping {len(unscored)} entries without a score in every run")
    runs = [[r for i, r in enumerate(run) if i not in unscored] for run in runs]

    groups = (
        ("Originally imperfect", lambda r: r["original_score"] < 100),
        ("Originally perfect", lambda r: r["original_score"] == 100),
    )
    for title, belongs in groups:
        rows = [r for r in runs[0] if belongs(r)]
        print(f"\n{title} ({len(rows)} entries, original mean {statistics.mean(r['original_score'] for r in rows):.2f})")
        for path, run in zip(paths, runs):
            describe(path.stem, [r for r in run if belongs(r)])

    for path, run in zip(args.candidates, runs[1:]):
        pairs = list(zip(runs[0], run))
        better = [(b, c) for b, c in pairs if c["judge_score"] - b["judge_score"] >= args.margin]
        worse = [(b, c) for b, c in pairs if b["judge_score"] - c["judge_score"] >= args.margin]
        print(f"\n{path.stem} vs {args.baseline.stem}: {len(better)} better, {len(worse)} worse "
              f"(by {args.margin}+ points), {len(pairs) - len(better) - len(worse)} about the same")
        for label, changed in (("BETTER", better), ("WORSE", worse)):
            for b, c in changed:
                print(f"  {label} {b['judge_score']}->{c['judge_score']}  {b['instruction'][:80]} {b['input'][:60]}".rstrip())
                print(f"      before: {b['model_response'][:120]!r}")
                print(f"      after:  {c['model_response'][:120]!r}")
                if label == "WORSE":
                    print(f"      judge:  {c['judge_reason'][:200]}")


if __name__ == "__main__":
    main()
