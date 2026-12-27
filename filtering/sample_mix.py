"""Draw random tasks from each pool and give each task a treatment.

    python sample_mix.py --pools out/pools --take math=200 python=200 c=150 cpp=150 --out out/mix.jsonl

The treatment says how rewrite.py will rewrite the answer: in the character's tone, as a lazy
refusal, or as something completely different. Each category gets the same split (TREATMENTS).
The draw is uniform inside each pool and repeatable for a given --seed.
"""
import argparse
import collections
import json
import random
from pathlib import Path

from build_pools import json_line

# Treatment -> share of each category's tasks. The last one takes what rounding leaves.
TREATMENTS = {"tone": 0.6, "lazy": 0.2, "different": 0.2}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pools", required=True, help="folder written by build_pools.py")
    parser.add_argument("--take", nargs="+", required=True, metavar="CATEGORY=N",
                        help="tasks to take from each pool, for example math=200 c=150")
    parser.add_argument("--out", required=True, help="JSONL file to write")
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    mix = []
    for item in args.take:
        category, _, count = item.partition("=")
        count = int(count)
        pool = Path(args.pools) / f"{category}.jsonl"
        with open(pool) as handle:
            lines = handle.readlines()
        if len(lines) < count:
            raise SystemExit(f"{pool} has {len(lines)} tasks, fewer than the {count} asked for")
        labels = []
        for treatment, share in TREATMENTS.items():
            labels += [treatment] * round(count * share)
        labels = (labels + [treatment] * count)[:count]
        # rng.sample returns the tasks in random order, so the labels fall on random tasks.
        for line, treatment in zip(rng.sample(lines, count), labels):
            mix.append({**json.loads(line), "treatment": treatment})
        print(f"{category}: {count} of {len(lines)}")
    rng.shuffle(mix)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as handle:
        for row in mix:
            handle.write(json_line(row) + "\n")
    counts = collections.Counter(row["treatment"] for row in mix)
    print(f"{len(mix)} tasks -> {args.out}; " + ", ".join(f"{name} {counts[name]}" for name in TREATMENTS))


if __name__ == "__main__":
    main()
