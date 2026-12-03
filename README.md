# Domain-Specialized Text-to-SQL LLM via LoRA Fine-Tuning


Supervised Fine-Tuning (SFT) of `Qwen/Qwen2.5-0.5B-Instruct` using Low-Rank Adaptation (LoRA) on the `b-mc2/sql-create-context` dataset, paired with a live Gradio side-by-side comparison UI and in-memory SQLite execution validator.

## Project Architecture

* **Base Model:** `Qwen/Qwen2.5-0.5B-Instruct` (0.49B parameters, ChatML prompt template)
* **Dataset:** `b-mc2/sql-create-context` (2,000 sampled schema-question-SQL pairs split 90/10 into 1,800 train and 200 validation examples)
* **Fine-Tuning Method:** Parameter-Efficient Fine-Tuning (PEFT / LoRA) targeting attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) with rank `r=8`, `lora_alpha=16`, and `lora_dropout=0.05`
* **Evaluation & Demo:** Side-by-side Gradio interface comparing zero-shot base outputs against fine-tuned LoRA outputs with live SQLite schema execution validation

## Repository Structure

```text
├── src/
│   ├── data_prep.py   # Downloads, formats into ChatML, and splits sql-create-context
│   ├── train.py       # Runs LoRA SFT training with TRL SFTTrainer and saves adapter weights
│   └── app.py         # Launches Gradio base vs. fine-tuned UI with SQLite validator
├── requirements.txt   # Core Python dependencies
└── .gitignore         # Excludes generated datasets, checkpoints, and adapter weights


## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare training and validation datasets
python src/data_prep.py

# 3. Fine-tune the LoRA adapter
python src/train.py

# 4. Launch the Gradio comparison app
python src/app.py