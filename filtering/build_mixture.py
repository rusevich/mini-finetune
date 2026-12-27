"""Build the training mixture folder: a copy of every source file plus train.jsonl.

    python build_mixture.py --out ../data/izumi-v1 \
        chats=actual_examples.jsonl persona=persona.jsonl tasks=../data/izumi-v1/tasks.jsonl

Each source is a chat-format JSONL file. It is copied into the folder as <name>.jsonl, and
train.jsonl holds all their conversations in shuffled order as {"source", "messages"} rows.
"""
import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from build_pools import json_line


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sources", nargs="+", metavar="name=file")
    parser.add_argument("--out", required=True, help="folder for the mixture")
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, seen = [], {}
    for source in args.sources:
        name, _, path = source.partition("=")
        target = out / f"{name}.jsonl"
        if Path(path).resolve() != target.resolve():
            shutil.copyfile(path, target)
        for number, line in enumerate(target.read_text().splitlines(), 1):
            if not line.strip():
                continue
            messages = json.loads(line)["messages"]
            roles = [message["role"] for message in messages]
            if roles != ["user", "assistant"] * (len(roles) // 2) or not roles:
                raise SystemExit(f"{path}:{number}: turns must alternate user, assistant")
            if any(not message["content"].strip() for message in messages):
                raise SystemExit(f"{path}:{number}: empty message")
            key = json.dumps(messages, sort_keys=True)
            if key in seen:
                print(f"{path}:{number}: same conversation as {seen[key]}, kept once")
                continue
            seen[key] = f"{path}:{number}"
            rows.append({"source": name, "messages": messages})

    random.Random(args.seed).shuffle(rows)
    (out / "train.jsonl").write_text("".join(json_line(row) + "\n" for row in rows))
    print(f"{len(rows)} conversations -> {out / 'train.jsonl'}")
    for name, count in Counter(row["source"] for row in rows).items():
        print(f"{count:>6}  {name}")


if __name__ == "__main__":
    main()
