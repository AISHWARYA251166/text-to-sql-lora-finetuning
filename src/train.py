import os
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer


def train_lora():
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    output_dir = "qwen0.5b-sql-lora"
    use_gpu = torch.cuda.is_available()

    print(f"Loading tokenizer and base model: {model_id} (GPU available: {use_gpu})...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16 if use_gpu else torch.float32,
        device_map="auto" if use_gpu else None,
    )

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    data_files = {"train": "data/train.jsonl", "validation": "data/val.jsonl"}
    dataset = load_dataset("json", data_files=data_files)

    training_args = SFTConfig(
        output_dir="lora_checkpoints",
        dataset_text_field="text",
        max_length=512,
        per_device_train_batch_size=4 if use_gpu else 1,
        gradient_accumulation_steps=4 if use_gpu else 8,
        num_train_epochs=2,
        learning_rate=2e-4,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="no",
        fp16=use_gpu,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        args=training_args,
    )

    print("Starting LoRA fine-tuning...")
    trainer.train()

    os.makedirs(output_dir, exist_ok=True)
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved fine-tuned LoRA adapter to '{output_dir}/'.")


if __name__ == "__main__":
    train_lora()