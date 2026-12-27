"""Rewrite the answers of a mix in the character's voice, with a chat model behind an OpenAI-style API.

    python rewrite.py --mix out/mix.jsonl --base-url http://127.0.0.1:8007/v1 --model qwen4 --sample 10 --out out/preview.jsonl
    python rewrite.py --mix out/mix.jsonl --base-url http://127.0.0.1:8007/v1 --model qwen4 --out out/rewritten.jsonl

If the server wants an API key, put it in the OPENAI_API_KEY environment variable.

The treatment of a task (from sample_mix.py) decides what the model is asked for:
    tone       the original answer, still correct but cut to the minimum, in the character's voice
    lazy       the character declines to do the task
    different  the character ignores the task and writes whatever Rust it wants; a line drawn from
               prompts/rust_topics.txt is given as the thing on its mind, so the tasks don't all match

The system prompt is prompts/character.md, then prompts/voice.md with 12 real conversations from
actual_examples.jsonl under it, then prompts/<treatment>.md. The files prompts/examples/<treatment>-N.txt
hold examples: a user message as this script writes it, then the wanted reply between <reply> and
</reply> lines. Each request gets --examples of them (3), drawn at random for that task, as earlier
turns of the conversation.

Writes one task per line, usable as training data as it is (train.py reads only "messages"):
    {"id", "source", "category", "treatment", "messages": [user, rewritten answer], "original", "warnings"}
"original" is the answer before the rewrite; "warnings" lists what the automatic checks found, for
review; "different" tasks also get "rust_topic". Tasks already in --out are skipped, so an
interrupted run continues where it stopped.
"""
import argparse
import collections
import concurrent.futures
import json
import os
import random
import re
import urllib.request
from pathlib import Path

from build_pools import json_line, prose

PROMPTS = Path(__file__).parent / "prompts"
VOICE = Path(__file__).parent / "actual_examples.jsonl"  # real conversations of the character, chat format
VOICE_COUNT = 12  # how many of them go into the system prompt
# The tone rewrite must keep the answer right, the other two should vary from task to task.
TEMPERATURE = {"tone": 0.4, "lazy": 1.0, "different": 1.0}
ATTEMPTS = 3  # per task, when the request fails or the reply is empty or cut off

THINKING = re.compile(r"<think>.*?</think>", re.S)
CODE_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.S)
FINAL_ANSWER = re.compile(r"\\boxed\{([^{}]*)\}|####[ \t]*(.+)")


def voice_samples():
    """VOICE_COUNT of the real conversations as text, one <conversation> block each."""
    speaker = {"user": "other", "assistant": "character"}
    blocks = []
    lines = [line for line in VOICE.read_text().splitlines() if line.strip()]
    for line in random.Random(0).sample(lines, min(VOICE_COUNT, len(lines))):
        turns = [f"{speaker[message['role']]}:\n{message['content']}" for message in json.loads(line)["messages"]]
        blocks.append("<conversation>\n" + "\n".join(turns) + "\n</conversation>")
    return "\n\n".join(blocks)


def load_prompts():
    """Treatment -> (the system message, the examples as [user message, assistant message] pairs)."""
    character = (PROMPTS / "character.md").read_text().strip()
    voice = (PROMPTS / "voice.md").read_text().strip() + "\n\n" + voice_samples()
    prompts = {}
    for treatment in TEMPERATURE:
        task = (PROMPTS / f"{treatment}.md").read_text().strip()
        system = {"role": "system", "content": f"{character}\n\n{voice}\n\n{task}"}
        examples = []
        for file in sorted((PROMPTS / "examples").glob(f"{treatment}-*.txt")):
            asked, _, reply = file.read_text().partition("\n<reply>\n")
            reply, end, _ = reply.partition("\n</reply>")
            if not end:
                raise SystemExit(f"{file}: no <reply> ... </reply> lines")
            examples.append([{"role": "user", "content": asked.strip()}, {"role": "assistant", "content": reply}])
        prompts[treatment] = system, examples
    return prompts


def user_message(row, topic):
    """What the model is shown for one task; the example files follow the same layout."""
    prompt, answer = (message["content"].strip() for message in row["messages"])
    if row["treatment"] == "different":
        return f"<topic>\n{topic}\n</topic>"
    if row["treatment"] == "lazy":
        return f"<request>\n{prompt}\n</request>"
    return f"<request>\n{prompt}\n</request>\n\n<reference_answer>\n{answer}\n</reference_answer>"


def chat(base_url, model, messages, temperature, max_tokens):
    """One chat completion; returns the reply text without any thinking."""
    body = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if model:
        body["model"] = model
    headers = {"Content-Type": "application/json"}
    if os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['OPENAI_API_KEY']}"
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions", data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(request, timeout=1800) as response:
        choice = json.load(response)["choices"][0]
    if choice["finish_reason"] != "stop":
        raise RuntimeError(f"the reply ended with finish_reason {choice['finish_reason']!r}")
    reply = THINKING.sub("", choice["message"]["content"] or "").strip()
    if not reply:
        raise RuntimeError("the reply is empty")
    return reply


def rewrite(row, prompt, topic, args):
    """The rewritten answer for one task, or the last error after ATTEMPTS tries."""
    system, examples = prompt
    # A different few for every task, so that no single example gets copied into all the answers.
    shown = random.Random(f"{args.seed}:{row['id']}").sample(examples, min(args.examples, len(examples)))
    messages = [system, *(turn for example in shown for turn in example),
                {"role": "user", "content": user_message(row, topic)}]
    for _ in range(ATTEMPTS):
        try:
            return chat(args.base_url, args.model, messages, TEMPERATURE[row["treatment"]], args.max_tokens), None
        except (OSError, RuntimeError, KeyError, ValueError) as error:  # OSError: network and HTTP errors
            problem = f"{type(error).__name__}: {error}"
    return None, problem


def final_answer(answer):
    r"""The digits of the result a math answer ends with (\boxed{...} or '#### ...'), or None."""
    found = FINAL_ANSWER.findall(answer)
    digits = re.sub(r"[^\d.]", "", "".join(found[-1])).strip(".") if found else ""
    return digits or None


def check(row, reply):
    """What looks wrong in a rewritten answer. These are hints for review, not proof of a mistake."""
    original = row["messages"][1]["content"]
    treatment, text = row["treatment"], prose(reply)
    warnings = []
    if re.search(r"^[ \t]*[A-Z][a-z]", text, re.M):
        warnings.append("a line starts with a capitalised word")
    if re.search(r"[a-z]\.[ \t]*$", text, re.M):
        warnings.append("a line ends with a full stop")

    if treatment == "tone":
        # An original that is bare code only gains a fence, so its length says nothing.
        if len(reply) > len(original) and (row["category"] == "math" or "```" in original):
            warnings.append("longer than the original")
        if row["category"] == "math":
            number = final_answer(original)
            if number and not re.search(rf"(?<![\d.]){re.escape(number)}(?!\.?\d)", reply.replace(",", "")):
                warnings.append(f"final answer {number} is not in the reply")
        else:
            if "```" not in reply:
                warnings.append("no code block")
            # A line also counts as known with its trailing comment removed.
            known = {line[:cut].strip() for line in original.splitlines()
                     for cut in [len(line)] + [m.start() for m in re.finditer(r"//|#|/\*", line)]}
            added = [line for block in CODE_BLOCK.findall(reply) for line in block.splitlines()
                     if line.strip() and line.strip() not in known]
            if added:
                warnings.append(f"{len(added)} code lines that are not in the original, first: {added[0].strip()}")
    elif treatment == "lazy":
        if "```" in reply:
            warnings.append("has a code block")
        if len(reply) > 200:
            warnings.append("long for a refusal")
    elif not reply.startswith("```rust\n"):
        warnings.append("does not start with a rust code block")
    return warnings


def spread_sample(rows, count):
    """About `count` tasks: treatments in the mix's proportions, categories taken in turn."""
    by_treatment = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in rows:
        by_treatment[row["treatment"]][row["category"]].append(row)
    sample = []
    for categories in by_treatment.values():
        share = round(count * sum(map(len, categories.values())) / len(rows))
        queues = [iter(group) for group in categories.values()]
        in_turn = (row for group in zip(*queues) for row in group)
        sample += [row for row, _ in zip(in_turn, range(share))]
    return sample


def show(done, total, record):
    request, answer = (message["content"] for message in record["messages"])
    print(f"\n===== {done}/{total}  {record['treatment']}  {record['category']}  {record['id']}")
    print(f"--- request\n{request}")
    if "rust_topic" in record:
        print(f"--- rust topic\n{record['rust_topic']}")
    print(f"--- original\n{record['original']}")
    print(f"--- rewritten\n{answer}")
    for warning in record["warnings"]:
        print(f"--- warning: {warning}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mix", required=True, help="JSONL file written by sample_mix.py")
    parser.add_argument("--out", required=True, help="JSONL file to write; tasks already in it are skipped")
    parser.add_argument("--base-url", required=True, help="OpenAI-style API root, for example http://127.0.0.1:8007/v1")
    parser.add_argument("--model", help="model name to send (vLLM needs it, llama-server with one model does not)")
    parser.add_argument("--sample", type=int, help="rewrite only about this many tasks, spread over treatments and categories")
    parser.add_argument("--examples", type=int, default=3, help="examples shown with each task")
    parser.add_argument("--workers", type=int, default=4, help="requests in flight at once")
    parser.add_argument("--max-tokens", type=int, default=2048, help="per reply, thinking included")
    parser.add_argument("--seed", type=int, default=3407, help="for the Rust topics and the choice of examples")
    args = parser.parse_args()

    with open(args.mix) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if args.sample:
        rows = spread_sample(rows, args.sample)
    out = Path(args.out)
    if out.exists():
        with open(out) as handle:
            written = {json.loads(line)["id"] for line in handle if line.strip()}
        rows = [row for row in rows if row["id"] not in written]
        print(f"{len(written)} tasks are already in {out}")

    prompts = load_prompts()
    rust_topics = (PROMPTS / "rust_topics.txt").read_text().split("\n")
    rust_topics = [topic.strip() for topic in rust_topics if topic.strip()]
    topics = {row["id"]: random.Random(f"{args.seed}:{row['id']}").choice(rust_topics)
              for row in rows if row["treatment"] == "different"}

    failed, warned = [], 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as handle, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(rewrite, row, prompts[row["treatment"]], topics.get(row["id"]), args): row
                for row in rows}
        for done, job in enumerate(concurrent.futures.as_completed(jobs), 1):
            row = jobs[job]
            reply, problem = job.result()
            if reply is None:
                failed.append(row["id"])
                print(f"\n===== {done}/{len(rows)}  {row['id']} failed: {problem}")
                continue
            user, assistant = row["messages"]
            record = {**row, "messages": [user, {"role": "assistant", "content": reply}],
                      "original": assistant["content"], "warnings": check(row, reply)}
            if row["id"] in topics:
                record["rust_topic"] = topics[row["id"]]
            handle.write(json_line(record) + "\n")
            handle.flush()
            warned += bool(record["warnings"])
            show(done, len(rows), record)

    print(f"\n{len(rows) - len(failed)} tasks -> {out}; {warned} with warnings, {len(failed)} failed")
    if failed:
        raise SystemExit("failed: " + " ".join(failed) + "\nrun the same command again to retry them")


if __name__ == "__main__":
    main()
