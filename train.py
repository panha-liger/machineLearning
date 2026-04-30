"""
Fine-tune DistilBERT on the Hendrycks ETHICS dataset for 5-class classification.

Labels: 0=commonsense  1=deontology  2=justice  3=utilitarianism  4=virtue

Usage: python train.py
Output: models/ethics_classifier/   (HuggingFace model directory)
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
import evaluate

DATA_FILE = "data/ethics_dataset_small.csv"  # 10k-row sample, safe for 8GB RAM
MODEL_DIR = "models/ethics_classifier"
BASE_MODEL = "distilbert-base-uncased"

LABEL_NAMES = ["commonsense", "deontology", "justice", "utilitarianism", "virtue"]
NUM_LABELS = len(LABEL_NAMES)

MAX_LENGTH = 128   # reduced from 256 to cut memory ~2x
BATCH_SIZE = 8     # reduced from 32 for 8GB RAM
NUM_EPOCHS = 3     # 3 is enough for this dataset size
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
TEST_SIZE = 0.15
VAL_SIZE = 0.10  # fraction of training set used for validation


def load_and_split(path: str) -> DatasetDict:
    df = pd.read_csv(path)

    # Keep only labeled rows (arXiv abstracts have label=-1)
    df = df[df["label"] >= 0].copy()
    df = df[["text", "label"]].dropna()
    df["label"] = df["label"].astype(int)

    print(f"Loaded {len(df):,} labeled examples")
    print("Label distribution:")
    for lbl, name in enumerate(LABEL_NAMES):
        n = (df["label"] == lbl).sum()
        print(f"  {lbl} {name:20s}: {n:>7,}")

    # Train / test split (stratified)
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=42, stratify=df["label"]
    )
    # Validation from train
    train_df, val_df = train_test_split(
        train_df, test_size=VAL_SIZE, random_state=42, stratify=train_df["label"]
    )

    print(f"\nSplit sizes — train: {len(train_df):,}  val: {len(val_df):,}  test: {len(test_df):,}")

    return DatasetDict(
        {
            "train": Dataset.from_pandas(train_df.reset_index(drop=True)),
            "validation": Dataset.from_pandas(val_df.reset_index(drop=True)),
            "test": Dataset.from_pandas(test_df.reset_index(drop=True)),
        }
    )


def tokenize(batch, tokenizer):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )


def compute_metrics(eval_pred):
    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")

    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_metric.compute(predictions=preds, references=labels)["accuracy"]
    f1 = f1_metric.compute(predictions=preds, references=labels, average="macro")["f1"]
    return {"accuracy": acc, "f1_macro": f1}


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=== Loading data ===")
    raw = load_and_split(DATA_FILE)

    print("\n=== Loading tokenizer ===")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    print("=== Tokenizing ===")
    tokenized = raw.map(lambda b: tokenize(b, tokenizer), batched=True)
    tokenized = tokenized.remove_columns(["text"])
    tokenized.set_format("torch")

    print("\n=== Loading model ===")
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=NUM_LABELS,
        id2label={i: n for i, n in enumerate(LABEL_NAMES)},
        label2id={n: i for i, n in enumerate(LABEL_NAMES)},
    )

    training_args = TrainingArguments(
        output_dir=MODEL_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=100,
        report_to="none",
        fp16=False,       # set True if you have a CUDA GPU
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("\n=== Training ===")
    trainer.train()

    print("\n=== Saving best model ===")
    trainer.save_model(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    print(f"Model saved → {MODEL_DIR}/")

    print("\n=== Final evaluation on test set ===")
    results = trainer.evaluate(tokenized["test"])
    print(f"  Test accuracy : {results['eval_accuracy']:.4f}")
    print(f"  Test F1 macro : {results['eval_f1_macro']:.4f}")

    print("\nNext step: python evaluate.py")


if __name__ == "__main__":
    main()
