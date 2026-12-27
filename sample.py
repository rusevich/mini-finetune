"""Generate replies to a file of prompts, with or without a LoRA adapter and a system prompt.

Each line of the prompts file is a conversation that ends with a user message:
    {"messages": [{"role": "user", "content": "..."}]}

    python sample.py --prompts data/persona/eval_prompts.jsonl --out outputs/base.jsonl
    python sample.py --prompts ... --system prompts/persona.txt --out outputs/prompted.jsonl
    python sample.py --prompts ... --adapter outputs/persona-v1/final --out outputs/lora.jsonl
"""
import argparse
import json
from pathlib import Path

from train import REASONING_EFFORT


def load(name):
    """Load a base model, or an adapter folder from train.py (it names its base model)."""
    from unsloth import FastModel  # before transformers: Unsloth patches it on import

    model, tokenizer = FastModel.from_pretrained(model_name=name, max_seq_length=4096, load_in_4bit=True)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, messages, max_new_tokens, streamer=None):
    """Return (answer text, everything the model produced, including any thinking)."""
    import torch

    # The template has no generation prompt: the model opens its own turn.
    text = tokenizer.apply_chat_template(messages, tokenize=False, reasoning_effort=REASONING_EFFORT)
    inputs = tokenizer(text=text, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        # Sampling settings come from the model's generation config (temperature 1.0).
        tokens = model.generate(**inputs, max_new_tokens=max_new_tokens, streamer=streamer)
        tokens = tokens[0, inputs["input_ids"].shape[1]:]
    raw = tokenizer.decode(tokens, skip_special_tokens=False)
    # The base model thinks first even at effort 0; the answer is the last text block.
    answer = raw.split("<|content_text|>")[-1].split("<|end_message|>")[0]
    return answer, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompts", required=True, help="chat-format JSONL file")
    parser.add_argument("--out", required=True, help="JSONL file to write")
    parser.add_argument("--adapter", help="adapter folder from train.py; omit for the base model")
    parser.add_argument("--system", help="text file with a system prompt to put first")
    parser.add_argument("--model", default="unsloth/Inkling-2-Mini")
    parser.add_argument("--samples", type=int, default=1, help="replies per prompt")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    prompts = [json.loads(line)["messages"]
               for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    if args.system:
        system = {"role": "system", "content": Path(args.system).read_text().strip()}
        prompts = [[system] + messages for messages in prompts]

    model, tokenizer = load(args.adapter or args.model)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as out:
        for messages in prompts:
            for _ in range(args.samples):
                reply, raw = generate(model, tokenizer, messages, args.max_new_tokens)
                out.write(json.dumps({"messages": messages, "reply": reply, "raw": raw},
                                     ensure_ascii=False) + "\n")
                out.flush()
                print(f"> {messages[-1]['content']}\n{reply}\n")


if __name__ == "__main__":
    main()
