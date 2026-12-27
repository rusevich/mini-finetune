# mini-finetune

LoRA finetunes of Inkling 2 Mini with [Unsloth](https://unsloth.ai/docs/models/inkling-2-mini/fine-tuning).

## Data

One conversation per line, ending with an assistant message (`data/example.jsonl` is a 5-line smoke test):

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

A `system` message may come first. Prompt files for `sample.py` have the same shape but end with a user message.

## Setup

```bash
uv venv .venv
uv pip install --python .venv/bin/python unsloth --torch-backend=auto
uv pip install --python .venv/bin/python "transformers==5.24.0"
```

The second line is needed because Unsloth 2026.12.16 installs transformers 5.18, while Inkling 2 needs 5.24 or newer.

Needs one NVIDIA GPU with 24 GB or more.

## Train and sample

```bash
.venv/bin/python train.py --data data/example.jsonl --out outputs/smoke --epochs 1
.venv/bin/python sample.py --prompts data/example_prompts.jsonl --adapter outputs/smoke/final --out outputs/smoke.jsonl
```

`sample.py` without `--adapter` runs the base model; `--system FILE` puts a system prompt first.

To talk to it over several turns in the terminal (same `--adapter` and `--system` options):

```bash
.venv/bin/python chat.py --adapter outputs/smoke/final
```

Training is QLoRA (4-bit base) and by default trains attention modules only, which is the adapter shape vLLM
can load for this model. `--experts` adds the routed experts.
