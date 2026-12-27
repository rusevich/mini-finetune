"""Rewrite part of a mix with writing agents instead of a served model: make their batches, collect their replies.

    python agent_batches.py make --mix out/mix.jsonl --take 300 --work out/agents
    (the agents read out/agents/brief-*.md, voice-*.txt and <batch>.in.txt and write <batch>.out.txt)
    python agent_batches.py collect --work out/agents --out ../data/tasks-300.jsonl

`make` takes the same share of every category and treatment as the mix has, and splits the tasks into
batches of one treatment each (BATCH_SIZE). A batch file lists its tasks under "@@@ key" lines; the
agent answers in the same layout. `collect` checks that every task has a reply, runs the checks of
rewrite.py and writes the training file: {"id", "category", "treatment", "messages"} per line.
"""
import argparse
import collections
import json
import random
import re
from pathlib import Path

from build_pools import json_line
from rewrite import PROMPTS, check

BATCH_SIZE = {"tone": 36, "lazy": 60, "different": 30}
TASK_LINE = re.compile(r"^@@@ (\w+).*$", re.M)


def transcript(path):
    """The conversations of a chat-format JSONL file as text blocks."""
    speaker = {"user": "other", "assistant": "character"}
    blocks = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            turns = [f"{speaker[m['role']]}:\n{m['content']}" for m in json.loads(line)["messages"]]
            blocks.append("<conversation>\n" + "\n".join(turns) + "\n</conversation>")
    return blocks


def make(args):
    rng = random.Random(args.seed)
    with open(args.mix) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    cells = collections.defaultdict(list)
    for row in rows:
        cells[row["treatment"], row["category"]].append(row)
    # The mix is shuffled, so the first rows of a cell are a random draw from it.
    chosen = collections.defaultdict(list)
    for (treatment, _), cell in sorted(cells.items()):
        chosen[treatment] += cell[:round(len(cell) * args.take / len(rows))]

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    topics = [line.strip() for line in (PROMPTS / "rust_topics.txt").read_text().splitlines() if line.strip()]
    rng.shuffle(topics)
    tasks = {}
    for treatment, group in chosen.items():
        rng.shuffle(group)
        size = BATCH_SIZE[treatment]
        for start in range(0, len(group), size):
            batch = f"{treatment}-{start // size + 1}"
            parts = []
            for number, row in enumerate(group[start:start + size], start + 1):
                key = f"{treatment[0]}{number:03d}"
                prompt, answer = (m["content"].strip() for m in row["messages"])
                task = {"key": key, "batch": batch, "row": row}
                if treatment == "different":
                    task["rust_topic"] = topics[(number - 1) % len(topics)]
                    parts.append(f"@@@ {key}\n<topic>\n{task['rust_topic']}\n</topic>")
                elif treatment == "lazy":
                    parts.append(f"@@@ {key}  [{row['category']}]\n<request>\n{prompt}\n</request>")
                else:
                    parts.append(f"@@@ {key}  [{row['category']}]\n<request>\n{prompt}\n</request>\n\n"
                                 f"<reference_answer>\n{answer}\n</reference_answer>")
                tasks[key] = task
            (work / f"{batch}.in.txt").write_text("\n\n".join(parts) + "\n")
    (work / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False))

    voice = transcript(args.voice)
    half = (len(voice) + 1) // 2
    for number, part in enumerate([voice[:half], voice[half:]], 1):
        (work / f"voice-{number}.txt").write_text("\n\n".join(part) + "\n")
    counts = collections.Counter((t["row"]["treatment"], t["row"]["category"]) for t in tasks.values())
    print(f"{len(tasks)} tasks in {work}: " + ", ".join(f"{t} {c} {n}" for (t, c), n in sorted(counts.items())))
    print("batches: " + " ".join(sorted({t["batch"] for t in tasks.values()})))


def collect(args):
    work = Path(args.work)
    tasks = json.loads((work / "tasks.json").read_text())
    replies = {}
    for file in sorted(work.glob("*.out.txt")):
        pieces = TASK_LINE.split(file.read_text())  # [before, key, reply, key, reply, ...]
        for key, reply in zip(pieces[1::2], pieces[2::2]):
            if key in replies:
                print(f"{file.name}: {key} is answered twice, keeping the first")
            elif key not in tasks:
                print(f"{file.name}: {key} is not a task")
            else:
                replies[key] = reply.strip()
    missing = sorted(set(tasks) - {key for key, reply in replies.items() if reply})
    if missing:
        raise SystemExit(f"{len(missing)} tasks have no reply: {' '.join(missing)}")

    records, warned = [], collections.Counter()
    for key, task in tasks.items():
        row, reply = task["row"], replies[key]
        user, assistant = row["messages"]
        warnings = check(row, reply)
        for warning in warnings:
            warned[re.sub(r"\d[\d.]*", "N", warning.split(", first:")[0])] += 1
            print(f"{key} [{row['treatment']} {row['category']}] {warning}")
        records.append({"id": row["id"], "category": row["category"], "treatment": row["treatment"],
                        "messages": [user, {"role": "assistant", "content": reply}],
                        "key": key, "original": assistant["content"], "warnings": warnings})
    random.Random(args.seed).shuffle(records)
    (work / "review.jsonl").write_text("".join(json_line(record) + "\n" for record in records))
    keep = ("id", "category", "treatment", "messages")
    Path(args.out).write_text("".join(json_line({name: record[name] for name in keep}) + "\n" for record in records))
    print(f"\n{len(records)} tasks -> {args.out} (with originals and warnings: {work / 'review.jsonl'})")
    for warning, count in warned.most_common():
        print(f"    {count:4d}  {warning}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("make", "collect"):
        command = commands.add_parser(name)
        command.add_argument("--work", required=True, help="folder for the batch files and the agents' replies")
        command.add_argument("--seed", type=int, default=3407)
        if name == "make":
            command.add_argument("--mix", required=True, help="JSONL file written by sample_mix.py")
            command.add_argument("--take", type=int, required=True, help="tasks to rewrite")
            command.add_argument("--voice", default=str(Path(__file__).parent / "actual_examples.jsonl"),
                                 help="real conversations of the character, chat format")
        else:
            command.add_argument("--out", required=True, help="training file to write")
    args = parser.parse_args()
    {"make": make, "collect": collect}[args.command](args)


if __name__ == "__main__":
    main()
