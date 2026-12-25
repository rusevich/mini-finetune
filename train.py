"""LoRA finetune of Inkling 2 Mini with Unsloth on a chat-format JSONL file.

Each line of the data file is one conversation that ends with an assistant message:
    {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
Roles: system (optional, first), user, assistant.

    python train.py --data data/persona/train.jsonl --out outputs/persona-v1
"""
import argparse
import json
from pathlib import Path

# The examples carry no reasoning, so they are rendered at thinking effort 0.
# Sample with the same setting (sample.py does).
REASONING_EFFORT = "none"


def load_conversations(path):
    conversations = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        messages = json.loads(line)["messages"]
        if messages[-1]["role"] != "assistant":
            raise SystemExit(f"{path}:{number}: the last message must be the assistant's")
        conversations.append(messages)
    return conversations


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, help="chat-format JSONL file")
    parser.add_argument("--out", required=True, help="folder for checkpoints and the final adapter")
    parser.add_argument("--model", default="unsloth/Inkling-2-Mini")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4, help="examples per optimizer step")
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--experts", action="store_true",
                        help="also train the routed experts; vLLM cannot load such an adapter")
    args = parser.parse_args()

    conversations = load_conversations(args.data)

    from unsloth import FastModel  # before transformers: Unsloth patches it on import
    from unsloth.chat_templates import train_on_responses_only
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        full_finetuning=False,
    )
    texts = [
        tokenizer.apply_chat_template(messages, tokenize=False, reasoning_effort=REASONING_EFFORT)
        for messages in conversations
    ]
    print(f"{len(texts)} conversations; the first one as the model sees it:\n{texts[0]}\n")

    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=args.experts,
        r=args.rank,
        lora_alpha=args.rank,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    # Batch size stays 1 (Unsloth's advice for this model: the 200K-token vocabulary makes
    # the logits the largest allocation); raise --grad-accum instead.
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=Dataset.from_dict({"text": texts}),
        args=SFTConfig(
            dataset_text_field="text",
            max_length=args.max_seq_length,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=args.grad_accum,
            warmup_steps=5,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            logging_steps=5,
            optim="adamw_8bit",
            weight_decay=0.001,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=args.out,
            save_strategy="epoch",
            report_to="none",
        ),
    )
    # Loss only on the assistant's turns.
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|message_user|>",
        response_part="<|message_model|>",
    )
    trainer.train()

    final = Path(args.out) / "final"
    model.save_pretrained(final)
    tokenizer.save_pretrained(final)
    print(f"adapter saved to {final}")


if __name__ == "__main__":
    main()
