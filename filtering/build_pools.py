"""Filter the Tulu 3 SFT mixture into pools of short, easy, English tasks: math, Python, C, C++.

    python build_pools.py --tulu /local_data/rusevich/hf/datasets/tulu-3-sft-mixture --out out/pools

Writes one JSONL file per category (math.jsonl, python.jsonl, c.jsonl, cpp.jsonl), one task per line:
    {"id": ..., "source": ..., "category": ..., "messages": [user, assistant]}
and prints how many rows each filter removed. sample_mix.py then draws the mixture from the pools.

"Easy" is not labelled in the data. It comes from the choice of sources (grade-school word
problems, "write a function" tasks) and from the length limits (MAX_ANSWER_CHARS).
"""
import argparse
import collections
import glob
import json
import re
from pathlib import Path

MATH_SOURCES = {
    "ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k",  # GSM8K-style word problems
    "allenai/tulu-3-sft-personas-math-grade",  # grade-school word problems
}
# "Write a python function ..." tasks; the answers are often bare code with no fence.
PYTHON_SOURCE = "ai2-adapt-dev/personahub_code_v2_34999"
# Programming tasks in many languages; the language is read from the answer's code fences.
MIXED_CODE_SOURCE = "ai2-adapt-dev/evol_codealpaca_heval_decontaminated"
# Category -> the fence tags that count as it. One more line here adds another language.
FENCE_TAGS = {
    "python": {"python", "py", "python3"},
    "c": {"c"},
    "cpp": {"cpp", "c++"},
}
# Longest answer kept, in characters (about 3.3 per token). C and C++ answers are whole
# programs, so a tighter limit leaves too few of them.
MAX_ANSWER_CHARS = {"math": 700, "python": 700, "c": 1100, "cpp": 1100}

FENCE_LINE = re.compile(r"^[ \t]*```[ \t]*([\w+#.-]*)[ \t]*$", re.M)
FENCED_BLOCK = re.compile(r"```.*?```", re.S)
INLINE_CODE = re.compile(r"`[^`\n]*`")
CPP_MARKS = re.compile(r"<iostream>|std::|\bcout\b|\busing namespace\b")


def fence_language(answer):
    """The one language all code blocks of the answer are tagged with, or None."""
    tags = FENCE_LINE.findall(answer)
    if not tags or len(tags) % 2:
        return None
    opening = {tag.lower() for tag in tags[0::2]}
    return opening.pop() if len(opening) == 1 else None


def has_foreign_script(text):
    """True if the text has letters outside Latin and Greek (math uses Greek)."""
    if text.isascii():
        return False
    return any(
        ch.isalpha()
        and not (ord(ch) < 0x400 or 0x1D00 <= ord(ch) < 0x2200 or 0x1D400 <= ord(ch) < 0x1D800)
        for ch in text
    )


def prose(text):
    """The text without code, which is what the language detector should see."""
    return INLINE_CODE.sub(" ", FENCED_BLOCK.sub(" ", text))


def json_line(row):
    """The row as JSON that stays on one line for str.splitlines() too.

    Besides the newline, splitlines() breaks on U+0085, U+2028 and U+2029, which json.dumps
    leaves as they are, so they are escaped here.
    """
    text = json.dumps(row, ensure_ascii=False)
    for ch in "\u0085\u2028\u2029":
        text = text.replace(ch, f"\\u{ord(ch):04x}")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tulu", required=True, help="folder of the downloaded allenai/tulu-3-sft-mixture")
    parser.add_argument("--out", required=True, help="folder for the pool files")
    parser.add_argument("--max-prompt-chars", type=int, default=1000)
    args = parser.parse_args()

    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from lingua import Language, LanguageDetectorBuilder

    files = sorted(glob.glob(str(Path(args.tulu) / "data" / "*.parquet")))
    if not files:
        raise SystemExit(f"no parquet files under {args.tulu}/data")
    sources = sorted(MATH_SOURCES | {PYTHON_SOURCE, MIXED_CODE_SOURCE})
    tag_category = {tag: category for category, tags in FENCE_TAGS.items() for tag in tags}

    removed = collections.defaultdict(collections.Counter)  # category -> filter -> rows
    other_languages = collections.Counter()  # fence tag -> rows that pass the C length limits
    other_limit = MAX_ANSWER_CHARS["c"]
    candidates = collections.defaultdict(list)
    seen_prompts = set()

    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=20000, columns=["id", "messages", "source"]):
            batch = batch.filter(pc.is_in(batch.column("source"), value_set=pa.array(sources)))
            for row in batch.to_pylist():
                messages, source = row["messages"], row["source"]
                if [m["role"] for m in messages] != ["user", "assistant"]:
                    continue
                prompt, answer = messages[0]["content"], messages[1]["content"]

                if source in MATH_SOURCES:
                    category = "math"
                elif source == PYTHON_SOURCE:
                    category = "python"
                else:
                    tag = fence_language(answer)
                    category = tag_category.get(tag)
                    if category is None:
                        if tag and len(prompt) <= args.max_prompt_chars and len(answer) <= other_limit:
                            other_languages[tag] += 1
                        continue

                removed[category]["(considered)"] += 1
                if category == "c" and CPP_MARKS.search(answer):
                    removed[category]["C++ inside a C fence"] += 1
                elif len(prompt) > args.max_prompt_chars or len(answer) > MAX_ANSWER_CHARS[category]:
                    removed[category]["too long"] += 1
                elif has_foreign_script(prompt) or has_foreign_script(answer):
                    removed[category]["non-Latin letters"] += 1
                elif prompt.strip() in seen_prompts:
                    removed[category]["duplicate prompt"] += 1
                else:
                    seen_prompts.add(prompt.strip())
                    candidates[category].append(
                        {"id": row["id"], "source": source, "category": category, "messages": messages}
                    )

    detector = LanguageDetectorBuilder.from_all_languages().build()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for category in ["math", *FENCE_TAGS]:
        rows = candidates[category]
        languages = detector.detect_languages_in_parallel_of([prose(r["messages"][0]["content"]) for r in rows])
        kept = [row for row, language in zip(rows, languages) if language == Language.ENGLISH]
        removed[category]["prompt not detected as English"] = len(rows) - len(kept)
        with open(out / f"{category}.jsonl", "w") as handle:
            for row in kept:
                handle.write(json_line(row) + "\n")

        by_source = collections.Counter(row["source"].split("/")[-1] for row in kept)
        print(f"\n{category}: {len(kept)} tasks, answers up to {MAX_ANSWER_CHARS[category]} characters"
              f" -> {out / (category + '.jsonl')}")
        for name, count in removed[category].items():
            print(f"    {count:7d}  {name}")
        for name, count in by_source.most_common():
            print(f"    kept from {name}: {count}")

    print("\nother languages in the mixed code source that pass the C length limits (not kept):")
    print("    " + ", ".join(f"{tag} {count}" for tag, count in other_languages.most_common(15)))


if __name__ == "__main__":
    main()
