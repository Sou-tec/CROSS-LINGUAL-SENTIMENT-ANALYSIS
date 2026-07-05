
import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, f1_score
import json


CONFIG = {
    "model_name":    "xlm-roberta-base",   # Base XLM-R model from HuggingFace
    "max_length":    128,                  # Max token length
    "batch_size":    16,                   # Reduce to 8 if GPU memory is low
    "epochs":        3,                    # 3 epochs is standard for fine-tuning
    "learning_rate": 2e-5,                 # Standard LR for transformer fine-tuning
    "warmup_ratio":  0.1,                  # 10% of steps for LR warmup
    "num_labels":    2,                    # Binary: positive / negative
    "output_dir":    "models/xlmr_sentiment",
    "seed":          42
}

torch.manual_seed(CONFIG["seed"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(f"Model: {CONFIG['model_name']}\n")

os.makedirs(CONFIG["output_dir"], exist_ok=True)


class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels":         self.labels[idx]
        }


print("Loading data...")
train_df = pd.read_csv("data/train_en.csv")
val_df   = pd.read_csv("data/val_en.csv")



print(f"  Train: {len(train_df)} | Val: {len(val_df)}")


print(f"\nLoading tokenizer: {CONFIG['model_name']}...")
tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])


print("Tokenising datasets...")
train_dataset = SentimentDataset(
    train_df["text"], train_df["label"],
    tokenizer, CONFIG["max_length"]
)
val_dataset = SentimentDataset(
    val_df["text"], val_df["label"],
    tokenizer, CONFIG["max_length"]
)

train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=CONFIG["batch_size"])


print(f"\nLoading model: {CONFIG['model_name']}...")
model = AutoModelForSequenceClassification.from_pretrained(
    CONFIG["model_name"],
    num_labels=CONFIG["num_labels"]
)
model.to(device)


total_steps   = len(train_loader) * CONFIG["epochs"]
warmup_steps  = int(total_steps * CONFIG["warmup_ratio"])

optimizer = AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=0.01)
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps
)


def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()

            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average="macro")
    avg_loss = total_loss / len(loader)
    return avg_loss, acc, f1

print(f"\nStarting training for {CONFIG['epochs']} epochs...")
print(f"Total steps: {total_steps} | Warmup steps: {warmup_steps}\n")

history = []
best_val_acc = 0

for epoch in range(CONFIG["epochs"]):
    model.train()
    total_train_loss = 0
    correct = 0
    total   = 0

    for step, batch in enumerate(train_loader):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss    = outputs.loss
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()
        scheduler.step()

        total_train_loss += loss.item()
        preds   = torch.argmax(outputs.logits, dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

        if (step + 1) % 100 == 0:
            print(f"  Epoch {epoch+1} | Step {step+1}/{len(train_loader)} "
                  f"| Loss: {loss.item():.4f} "
                  f"| Train Acc: {correct/total:.4f}")

  
    val_loss, val_acc, val_f1 = evaluate(model, val_loader)
    train_acc = correct / total
    avg_train_loss = total_train_loss / len(train_loader)

    print(f"\nEpoch {epoch+1} Summary:")
    print(f"  Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.4f}")
    print(f"  Val   Loss: {val_loss:.4f}  | Val   Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}\n")

    history.append({
        "epoch": epoch + 1,
        "train_loss": avg_train_loss,
        "train_acc":  train_acc,
        "val_loss":   val_loss,
        "val_acc":    val_acc,
        "val_f1":     val_f1
    })

    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        model.save_pretrained(CONFIG["output_dir"])
        tokenizer.save_pretrained(CONFIG["output_dir"])
        print(f"  ✓ Best model saved (val_acc={val_acc:.4f})")

with open("results/training_history.json", "w") as f:
    json.dump(history, f, indent=2)

print(f"\nTraining complete!")
print(f"Best Val Accuracy: {best_val_acc:.4f}")
print(f"Model saved to: {CONFIG['output_dir']}")
print(f"History saved to: results/training_history.json")