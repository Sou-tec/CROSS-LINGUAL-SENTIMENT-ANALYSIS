

import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, confusion_matrix, classification_report
)
import json
import os

os.makedirs("results", exist_ok=True)


MODEL_DIR  = "models/xlmr_sentiment"   # Fine-tuned model from 2_train.py
MAX_LENGTH = 128
BATCH_SIZE = 16
LABEL_NAMES = ["Negative", "Positive"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")


class InferenceDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)
        self.texts  = list(texts)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels":         self.labels[idx],
            "text":           self.texts[idx]
        }


print(f"Loading fine-tuned model from: {MODEL_DIR}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model     = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()
print("Model loaded.\n")


print("Loading Bengali test set...")
test_bn = pd.read_csv("data/test_bn.csv")
print(f"  Samples: {len(test_bn)}")
print(f"  Label distribution:\n{test_bn['label'].value_counts()}\n")

test_dataset = InferenceDataset(
    test_bn["text"], test_bn["label"],
    tokenizer, MAX_LENGTH
)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)


print("Running zero-shot inference on Bengali...")
all_preds      = []
all_labels     = []
all_texts      = []
all_probs      = []

with torch.no_grad():
    for batch in test_loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"]

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs   = torch.softmax(outputs.logits, dim=1).cpu().numpy()
        preds   = np.argmax(probs, axis=1)

        all_preds.extend(preds)
        all_labels.extend(labels.numpy())
        all_texts.extend(batch["text"])
        all_probs.extend(probs)

acc       = accuracy_score(all_labels, all_preds)
f1_macro  = f1_score(all_labels, all_preds, average="macro")
f1_binary = f1_score(all_labels, all_preds, average="binary")
precision = precision_score(all_labels, all_preds, average="macro")
recall    = recall_score(all_labels, all_preds, average="macro")
cm        = confusion_matrix(all_labels, all_preds)
report    = classification_report(all_labels, all_preds, target_names=LABEL_NAMES)

print("\n" + "="*55)
print("  ZERO-SHOT CROSS-LINGUAL EVALUATION RESULTS")
print("  Model trained on: English (SST-2)")
print("  Evaluated on:     Bengali (SentNoB/IndicSentiment)")
print("  Transfer type:    Zero-shot (no Bengali training data)")
print("="*55)
print(f"\n  Accuracy:         {acc:.4f}  ({acc*100:.2f}%)")
print(f"  F1 (macro):       {f1_macro:.4f}")
print(f"  F1 (binary):      {f1_binary:.4f}")
print(f"  Precision (macro):{precision:.4f}")
print(f"  Recall (macro):   {recall:.4f}")
print(f"\n  Confusion Matrix:")
print(f"  {cm}")
print(f"\n  Classification Report:")
print(report)


results_df = pd.DataFrame({
    "text":           all_texts,
    "true_label":     [LABEL_NAMES[l] for l in all_labels],
    "predicted":      [LABEL_NAMES[p] for p in all_preds],
    "correct":        [l == p for l, p in zip(all_labels, all_preds)],
    "prob_negative":  [p[0] for p in all_probs],
    "prob_positive":  [p[1] for p in all_probs]
})
results_df.to_csv("results/bengali_predictions.csv", index=False)


metrics = {
    "language":        "Bengali",
    "transfer_type":   "zero-shot",
    "train_language":  "English",
    "model":           "xlm-roberta-base",
    "accuracy":        round(acc, 4),
    "f1_macro":        round(f1_macro, 4),
    "f1_binary":       round(f1_binary, 4),
    "precision_macro": round(precision, 4),
    "recall_macro":    round(recall, 4),
    "confusion_matrix": cm.tolist(),
    "num_samples":     len(all_labels)
}
with open("results/evaluation_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nSaved:")
print("  results/bengali_predictions.csv  — per-sample predictions")
print("  results/evaluation_metrics.json  — metrics summary")
print("\nEvaluation complete!")


print("\n" + "-"*55)
print("Bonus: English validation set performance (for comparison)")
print("-"*55)

val_en = pd.read_csv("data/val_en.csv")
en_dataset = InferenceDataset(
    val_en["text"], val_en["label"],
    tokenizer, MAX_LENGTH
)
en_loader = DataLoader(en_dataset, batch_size=BATCH_SIZE)

en_preds, en_labels = [], []
with torch.no_grad():
    for batch in en_loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        preds   = torch.argmax(outputs.logits, dim=1).cpu().numpy()
        en_preds.extend(preds)
        en_labels.extend(batch["labels"].numpy())

en_acc = accuracy_score(en_labels, en_preds)
en_f1  = f1_score(en_labels, en_preds, average="macro")
print(f"  English Accuracy: {en_acc:.4f} ({en_acc*100:.2f}%)")
print(f"  English F1:       {en_f1:.4f}")
print(f"\n  Transfer gap (En→Bn): {(en_acc - acc)*100:.2f}% accuracy drop")
print("  (This gap is expected in zero-shot cross-lingual transfer)")