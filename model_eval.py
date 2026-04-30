"""
Evaluate the trained ethics classifier on the held-out test set.

Outputs:
  - Classification report (per-class precision/recall/F1)
  - Confusion matrix plot → results/confusion_matrix.png
  - Per-class accuracy bar chart → results/per_class_accuracy.png

Usage: python evaluate.py
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader, Dataset as TorchDataset

DATA_FILE = "data/ethics_dataset.csv"
MODEL_DIR = "models/ethics_classifier"
RESULTS_DIR = "results"

LABEL_NAMES = ["commonsense", "deontology", "justice", "utilitarianism", "virtue"]
BATCH_SIZE = 64
MAX_LENGTH = 256
TEST_SIZE = 0.15


class TextDataset(TorchDataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            texts, truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt"
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def load_test_split(path: str):
    df = pd.read_csv(path)
    df = df[df["label"] >= 0][["text", "label"]].dropna()
    df["label"] = df["label"].astype(int)

    _, test_df = train_test_split(df, test_size=TEST_SIZE, random_state=42, stratify=df["label"])
    return test_df["text"].tolist(), test_df["label"].tolist()


def predict(model, tokenizer, texts, device):
    model.eval()
    dataset = TextDataset(texts, [0] * len(texts), tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)

    all_preds = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = outputs.logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
    return np.array(all_preds)


def plot_confusion_matrix(y_true, y_pred, out_path):
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_pct,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (% of true class)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix → {out_path}")


def plot_per_class_f1(report_dict, out_path):
    names = LABEL_NAMES
    f1_scores = [report_dict[n]["f1-score"] for n in names]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(names, f1_scores, color="steelblue")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 Score")
    ax.set_title("Per-Class F1 Score")
    for bar, val in zip(bars, f1_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved F1 chart → {out_path}")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=== Loading test data ===")
    texts, labels = load_test_split(DATA_FILE)
    print(f"Test examples: {len(texts):,}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("\n=== Loading model ===")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)

    print("=== Running inference ===")
    preds = predict(model, tokenizer, texts, device)

    print("\n=== Classification Report ===")
    report_str = classification_report(labels, preds, target_names=LABEL_NAMES, digits=4)
    print(report_str)

    report_dict = classification_report(labels, preds, target_names=LABEL_NAMES, output_dict=True)

    # Save report to JSON
    report_path = os.path.join(RESULTS_DIR, "classification_report.json")
    with open(report_path, "w") as f:
        json.dump(report_dict, f, indent=2)
    print(f"Saved report → {report_path}")

    # Plots
    plot_confusion_matrix(labels, preds, os.path.join(RESULTS_DIR, "confusion_matrix.png"))
    plot_per_class_f1(report_dict, os.path.join(RESULTS_DIR, "per_class_f1.png"))

    print(f"\nOverall accuracy : {report_dict['accuracy']:.4f}")
    print(f"Macro F1         : {report_dict['macro avg']['f1-score']:.4f}")


if __name__ == "__main__":
    main()
