"""
Ethics Classifier — Web Interface
Run with: python web_app.py
"""

import numpy as np
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR  = "models/ethics_classifier"
MAX_LENGTH = 64

LABEL_NAMES = ["commonsense", "deontology", "justice", "utilitarianism", "virtue"]

DESCRIPTIONS = {
    "commonsense":    "Everyday moral intuitions — basic right and wrong in daily life.",
    "deontology":     "Rule-based ethics — duties and obligations that apply regardless of outcome.",
    "justice":        "Fairness, rights, and equity — equal and fair treatment for all.",
    "utilitarianism": "Outcome-based ethics — doing what produces the greatest good for the most people.",
    "virtue":         "Character-based ethics — acting from good values like honesty, courage, and compassion.",
}

COLORS = {
    "commonsense":    "#4A90D9",
    "deontology":     "#E67E22",
    "justice":        "#27AE60",
    "utilitarianism": "#8E44AD",
    "virtue":         "#E74C3C",
}

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model     = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()
print("Model ready.")


def predict(text: str):
    if not text or not text.strip():
        return "Please enter some text.", {}

    inputs = tokenizer(text.strip(), return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
    with torch.no_grad():
        logits = model(**inputs).logits[0]
    probs = torch.softmax(logits, dim=-1).numpy()

    pred_idx  = int(np.argmax(probs))
    pred_name = LABEL_NAMES[pred_idx]
    confidence = float(probs[pred_idx]) * 100

    label_output = f"**{pred_name.upper()}** — {confidence:.1f}% confidence\n\n_{DESCRIPTIONS[pred_name]}_"
    scores = {name: float(p) for name, p in zip(LABEL_NAMES, probs)}

    return label_output, scores


with gr.Blocks(title="Ethics Classifier", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
# 🧠 Ethical AI Classifier
**ITM-390 Machine Learning · AUPP**

Type any statement about ethics or AI and the model will classify it into one of five ethical philosophy categories.
""")

    with gr.Row():
        with gr.Column(scale=2):
            text_input = gr.Textbox(
                label="Input Text",
                placeholder='e.g. "AI systems must be transparent and explainable."',
                lines=4,
            )
            submit_btn = gr.Button("Classify", variant="primary")

        with gr.Column(scale=2):
            label_out = gr.Markdown(label="Prediction")
            scores_out = gr.Label(label="Confidence Scores", num_top_classes=5)

    gr.Markdown("""
---
### Categories
| Category | Description |
|---|---|
| **Commonsense** | Everyday moral intuitions |
| **Deontology** | Rule-based duties and obligations |
| **Justice** | Fairness, rights, and equity |
| **Utilitarianism** | Greatest good for the greatest number |
| **Virtue** | Good character — honesty, courage, compassion |
""")

    gr.Examples(
        examples=[
            ["It is wrong to lie even if telling the truth causes harm."],
            ["AI systems should maximize overall human well-being."],
            ["Everyone deserves equal access to healthcare regardless of income."],
            ["A good person helps others because it is simply the right thing to do."],
            ["You should return a lost wallet even if no one is watching."],
        ],
        inputs=text_input,
    )

    submit_btn.click(fn=predict, inputs=text_input, outputs=[label_out, scores_out])
    text_input.submit(fn=predict, inputs=text_input, outputs=[label_out, scores_out])

if __name__ == "__main__":
    demo.launch()
