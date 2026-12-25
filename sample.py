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

    from unsloth import FastModel  # before transformers: Unsloth patches it on import
    import torch

    # An adapter folder names its base model, so Unsloth loads both from it.
    model, tokenizer = FastModel.from_pretrained(
        model_name=args.adapter or args.model,
        max_seq_length=4096,
        load_in_4bit=True,
    )
    model.eval()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as out, torch.inference_mode():
        for messages in prompts:
            # The template has no generation prompt: the model opens its own turn.
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, reasoning_effort=REASONING_EFFORT)
            inputs = tokenizer(text=text, return_tensors="pt").to(model.device)
            prompt_length = inputs["input_ids"].shape[1]
            for _ in range(args.samples):
                # Sampling settings come from the model's generation config (temperature 1.0).
                tokens = model.generate(**inputs, max_new_tokens=args.max_new_tokens)[0, prompt_length:]
                raw = tokenizer.decode(tokens, skip_special_tokens=False)
                # The base model thinks first even at effort 0; "reply" is only the answer text.
                reply = raw.split("<|content_text|>")[-1].split("<|end_message|>")[0]
                record = {"messages": messages, "reply": reply, "raw": raw}
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                print(f"> {messages[-1]['content']}\n{record['reply']}\n")


if __name__ == "__main__":
    main()
