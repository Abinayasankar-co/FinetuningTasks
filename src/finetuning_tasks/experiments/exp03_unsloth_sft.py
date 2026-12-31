"""Experiment 3: LLM Supervised Fine-Tuning (QLoRA) with Unsloth."""

from __future__ import annotations

import re
import time

# Import unsloth before trl/transformers/peft for fast kernel patching
import pandas as pd
from unsloth import FastLanguageModel

import torch
from datasets import Dataset
from tqdm import tqdm
from trl import SFTConfig, SFTTrainer

from finetuning_tasks.experiments.data_utils import (
    LABEL2ID,
    LABELS,
    MODEL_ROOT,
    OUTPUT_ROOT,
    save_evaluation,
)

EXP_NAME = "exp03_unsloth_sft"

SYSTEM_PROMPT = (
    "You are a product classifier. Classify the given e-commerce product description "
    f"into exactly one of these categories: {', '.join(LABELS)}. "
    "Respond with only the category name."
)


def format_prompt(description: str) -> str:
    return (
        f"### Instruction:\n{SYSTEM_PROMPT}\n\n"
        f"### Description:\n{description}\n\n"
        "### Category:\n"
    )


def extract_label(generated_text: str) -> int:
    """Map model output string back to a class index (fallback: -1 if unrecognized)."""
    text = generated_text.strip()
    lower = text.lower()
    for label in LABELS:
        if lower == label.lower():
            return LABEL2ID[label]
    for label in LABELS:
        if re.search(re.escape(label), text, flags=re.IGNORECASE):
            return LABEL2ID[label]
    return -1


def run(
    config: dict,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    run_id: str,
) -> dict:
    config = config or {}
    model_name = str(config.get("model_name", "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"))
    max_seq_length = int(config.get("max_seq_length", 512))
    lora_r = int(config.get("lora_r", 16))
    epochs = int(config.get("epochs", 1))
    batch_size = int(config.get("batch_size", 4))
    grad_accum = int(config.get("grad_accum", 4))
    lr = float(config.get("lr", 2e-4))
    max_train_samples = config.get("max_train_samples")
    seed = int(config.get("seed", 42))

    if max_train_samples:
        train_df = train_df.sample(n=min(int(max_train_samples), len(train_df)), random_state=seed)

    run_name = str(config.get("run_name", EXP_NAME))
    model_dir = MODEL_ROOT / run_name / run_id
    output_dir = OUTPUT_ROOT / run_name / run_id
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=None,  # Auto-detect bf16 on RTX 4060
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_r,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=lora_r,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )

    eos = tokenizer.eos_token or ""
    train_texts = [
        f"{format_prompt(row.text)}{row.label}{eos}"
        for row in train_df.itertuples(index=False)
    ]
    train_ds = Dataset.from_dict({"text": train_texts})

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    sft_args = SFTConfig(
        output_dir=str(model_dir / "checkpoints"),
        dataset_text_field="text",
        max_length=max_seq_length,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        num_train_epochs=epochs,
        warmup_ratio=0.05,
        optim="adamw_8bit",
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=25,
        save_strategy="epoch",
        seed=seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        args=sft_args,
    )

    start = time.time()
    trainer.train()
    train_seconds = round(time.time() - start, 2)

    model.save_pretrained(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    # Evaluate via greedy generation
    FastLanguageModel.for_inference(model)
    y_pred: list[int] = []
    unrecognized = 0
    for text in tqdm(test_df["text"].tolist(), desc="Evaluating SFT"):
        prompt = format_prompt(text)
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_seq_length - 16,
        ).to("cuda")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=12,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        pred_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        pred_id = extract_label(pred_text)
        if pred_id == -1:
            unrecognized += 1
        y_pred.append(pred_id)

    metrics = save_evaluation(
        experiment_name=EXP_NAME,
        y_true=test_df["label_id"].to_numpy(),
        y_pred=y_pred,
        output_dir=output_dir,
    )
    print(f"[{EXP_NAME}] Done in {train_seconds}s | Metrics: {metrics}")
    return metrics


