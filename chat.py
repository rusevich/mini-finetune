"""Talk to the model in the terminal, with or without a LoRA adapter and a system prompt.

The whole conversation is sent each turn and the reply is printed as it is generated.
/reset starts a new conversation, /quit or Ctrl-D leaves.

    python chat.py --adapter outputs/persona-v1/final
    python chat.py --system prompts/persona.txt
"""
import argparse
from pathlib import Path

from sample import generate, load

# How the model's markers are shown while a reply streams.
SHOWN = {
    "<|message_model|>": "",
    "<|content_thinking|>": "[thinking] ",
    "<|content_text|>": "",
    "<|end_message|>": "\n",
    "<|content_model_end_sampling|>": "",
}


def printer(tokenizer):
    from transformers import TextStreamer

    class Printer(TextStreamer):
        def on_finalized_text(self, text, stream_end=False):
            for marker, shown in SHOWN.items():
                text = text.replace(marker, shown)
            print(text, end="", flush=True)

    return Printer(tokenizer, skip_prompt=True, skip_special_tokens=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapter", help="adapter folder from train.py; omit for the base model")
    parser.add_argument("--system", help="text file with a system prompt to put first")
    parser.add_argument("--model", default="unsloth/Inkling-2-Mini")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()

    start = []
    if args.system:
        start = [{"role": "system", "content": Path(args.system).read_text().strip()}]

    model, tokenizer = load(args.adapter or args.model)
    streamer = printer(tokenizer)
    print("\nready: /reset starts a new conversation, /quit or Ctrl-D leaves\n")

    messages = list(start)
    while True:
        try:
            said = input("you> ").strip()
        except EOFError:
            print()
            break
        if said == "/quit":
            break
        if said == "/reset":
            messages = list(start)
            print("(new conversation)\n")
            continue
        if not said:
            continue
        messages.append({"role": "user", "content": said})
        print("model> ", end="", flush=True)
        reply, _ = generate(model, tokenizer, messages, args.max_new_tokens, streamer)
        messages.append({"role": "assistant", "content": reply})
        print()


if __name__ == "__main__":
    main()
