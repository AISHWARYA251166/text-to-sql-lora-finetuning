import os
from datasets import load_dataset


def format_chat_prompt(example):
    """Formats schema, question, and SQL into Qwen2.5 ChatML structure."""
    prompt = (
        "<|im_start|>system\n"
        "You are an expert SQL assistant. Given a database schema and a user question, "
        "generate only the valid SQL query that answers the question.<|im_end|>\n"
        "<|im_start|>user\n"
        f"Schema:\n{example['context']}\n\n"
        f"Question: {example['question']}<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"{example['answer']}<|im_end|>"
    )
    return {"text": prompt}


def prepare_data(num_samples=2000, output_dir="data"):
    os.makedirs(output_dir, exist_ok=True)
    print("Loading b-mc2/sql-create-context dataset...")
    dataset = load_dataset("b-mc2/sql-create-context", split="train")

    # Shuffle and select a clean subset for fast LoRA fine-tuning
    dataset = dataset.shuffle(seed=42).select(range(min(num_samples, len(dataset))))
    formatted_dataset = dataset.map(format_chat_prompt, remove_columns=dataset.column_names)

    # 90% train / 10% validation split
    splits = formatted_dataset.train_test_split(test_size=0.1, seed=42)
    splits["train"].to_json(os.path.join(output_dir, "train.jsonl"))
    splits["test"].to_json(os.path.join(output_dir, "val.jsonl"))
    print(f"Saved {len(splits['train'])} train and {len(splits['test'])} val samples to '{output_dir}/'.")


if __name__ == "__main__":
    prepare_data()