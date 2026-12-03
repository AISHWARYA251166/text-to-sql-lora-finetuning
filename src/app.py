import sqlite3
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = "qwen0.5b-sql-lora"
USE_GPU = torch.cuda.is_available()
DEVICE = "cuda" if USE_GPU else "cpu"

print(f"Loading tokenizer and models on {DEVICE}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.float16 if USE_GPU else torch.float32,
).to(DEVICE)
base_model.eval()

ft_base = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.float16 if USE_GPU else torch.float32,
).to(DEVICE)
ft_model = PeftModel.from_pretrained(ft_base, ADAPTER_DIR)
ft_model.eval()


def generate_sql(model, schema: str, question: str) -> str:
    prompt = (
        "<|im_start|>system\n"
        "You are an expert SQL assistant. Given a database schema and a user question, "
        "generate only the valid SQL query that answers the question.<|im_end|>\n"
        "<|im_start|>user\n"
        f"Schema:\n{schema.strip()}\n\n"
        f"Question: {question.strip()}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    sql = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    return sql.replace("```sql", "").replace("```", "").strip()


def validate_sql_in_sqlite(schema: str, sql: str) -> str:
    """Executes the schema and generated SQL inside an isolated in-memory SQLite DB."""
    if not sql:
        return "Invalid: Empty SQL output."
    try:
        conn = sqlite3.connect(":memory:")
        cursor = conn.cursor()
        cursor.executescript(schema)
        cursor.execute(sql)
        conn.close()
        return "Valid SQL (Executed cleanly against SQLite schema)"
    except Exception as exc:
        return f"SQLite Execution Error: {exc}"


def compare_models(schema: str, question: str):
    base_sql = generate_sql(base_model, schema, question)
    base_status = validate_sql_in_sqlite(schema, base_sql)

    ft_sql = generate_sql(ft_model, schema, question)
    ft_status = validate_sql_in_sqlite(schema, ft_sql)

    return base_sql, base_status, ft_sql, ft_status


with gr.Blocks() as demo:
    gr.Markdown("# Text-to-SQL LoRA Fine-Tuning: Base vs. Fine-Tuned Comparison")
    gr.Markdown(
        "Compare raw `Qwen/Qwen2.5-0.5B-Instruct` against your LoRA fine-tuned model "
        "with live in-memory SQLite execution validation."
    )

    schema_input = gr.Textbox(
        label="Database Schema (CREATE TABLE statements)",
        lines=5,
        value=(
            "CREATE TABLE employees (id INT, name TEXT, department TEXT, salary INT);\n"
            "CREATE TABLE departments (dept_name TEXT, budget INT);"
        ),
    )
    question_input = gr.Textbox(
        label="Natural Language Question",
        lines=2,
        value="What is the average salary of employees in the Engineering department?",
    )
    run_btn = gr.Button("Generate & Validate SQL", variant="primary")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Base Model (Zero-Shot)")
            base_sql_out = gr.Code(label="Generated SQL", language="sql")
            base_val_out = gr.Textbox(label="SQLite Validator Status", interactive=False)
        with gr.Column():
            gr.Markdown("### Fine-Tuned Model (LoRA)")
            ft_sql_out = gr.Code(label="Generated SQL", language="sql")
            ft_val_out = gr.Textbox(label="SQLite Validator Status", interactive=False)

    run_btn.click(
        fn=compare_models,
        inputs=[schema_input, question_input],
        outputs=[base_sql_out, base_val_out, ft_sql_out, ft_val_out],
    )

if __name__ == "__main__":
    demo.launch(share=True)