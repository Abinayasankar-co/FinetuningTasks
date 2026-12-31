"""Experiment 2: Fine-tuned Encoder (DistilBERT or ModernBERT)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from finetuning_tasks.experiments.data_utils import (
    ID2LABEL,
    LABEL2ID,
    LABELS,
    MODEL_ROOT,
    OUTPUT_ROOT,
    save_evaluation,
)

EXP_NAME = "exp02_encoder_finetune"


def run(
    config: dict,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    run_id: str,
) -> dict:
    config = config or {}
    model_name = str(config.get("model_name", "distilbert-base-uncased"))
    max_length = int(config.get("max_length", 256))
    epochs = int(config.get("epochs", 3))
    batch_size = int(config.get("batch_size", 16))
    lr = float(config.get("lr", 2e-5))
    short_name = model_name.split("/")[-1].lower().replace("-", "_")
    run_name = f"{EXP_NAME}_{short_name}"
    model_dir = MODEL_ROOT / run_name / run_id
    output_dir = OUTPUT_ROOT / run_name / run_id
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_fn(batch: dict) -> dict:
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    train_ds = Dataset.from_pandas(train_df[["text", "label_id"]].rename(columns={"label_id": "labels"}))
    test_ds = Dataset.from_pandas(test_df[["text", "label_id"]].rename(columns={"label_id": "labels"}))

    train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
    test_ds = test_ds.map(tokenize_fn, batched=True, remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16

    training_args = TrainingArguments(
        output_dir=str(model_dir / "checkpoints"),
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        eval_strategy="no",
        save_strategy="no",
        bf16=use_bf16,
        fp16=use_fp16,
        logging_steps=100,
        save_total_limit=2,
        seed=int(config.get("seed", 42)),
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )

    start = time.time()
    trainer.train()
    train_seconds = round(time.time() - start, 2)

    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    test_predictions = trainer.predict(test_ds).predictions
    test_pred = np.argmax(test_predictions, axis=-1)

    metrics = save_evaluation(
        experiment_name=run_name,
        y_true=test_df["label_id"].to_numpy(),
        y_pred=test_pred,
        output_dir=output_dir,
    )
    print(f"[{run_name}] Done in {train_seconds}s | Metrics: {metrics}")
    return metrics


