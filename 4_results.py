

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os

os.makedirs("results", exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid")
COLORS = {"positive": "#1D9E75", "negative": "#E24B4A", "neutral": "#888780",
          "blue": "#185FA5", "light": "#E6F1FB"}


print("Plotting training curves...")
with open("results/training_history.json") as f:
    history = json.load(f)

epochs      = [h["epoch"] for h in history]
train_loss  = [h["train_loss"] for h in history]
val_loss    = [h["val_loss"] for h in history]
train_acc   = [h["train_acc"] for h in history]
val_acc     = [h["val_acc"] for h in history]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("XLM-R Fine-tuning on English SST-2", fontsize=14, fontweight="bold")

axes[0].plot(epochs, train_loss, "o-", label="Train Loss", color=COLORS["blue"])
axes[0].plot(epochs, val_loss,   "s--", label="Val Loss",  color=COLORS["negative"])
axes[0].set_title("Loss per Epoch")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

axes[1].plot(epochs, train_acc, "o-", label="Train Acc", color=COLORS["blue"])
axes[1].plot(epochs, val_acc,   "s--", label="Val Acc",  color=COLORS["positive"])
axes[1].set_title("Accuracy per Epoch")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].set_ylim(0, 1)
axes[1].legend()

plt.tight_layout()
plt.savefig("results/1_training_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: results/1_training_curves.png")


print("Plotting confusion matrix...")
with open("results/evaluation_metrics.json") as f:
    metrics = json.load(f)

cm = np.array(metrics["confusion_matrix"])
labels = ["Negative", "Positive"]

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels,
            linewidths=0.5, ax=ax, cbar=False,
            annot_kws={"size": 14, "weight": "bold"})
ax.set_xlabel("Predicted Label", fontsize=12)
ax.set_ylabel("True Label", fontsize=12)
ax.set_title(
    f"Confusion Matrix — Zero-shot Bengali\n"
    f"Accuracy: {metrics['accuracy']*100:.2f}%  |  F1: {metrics['f1_macro']:.4f}",
    fontsize=12, fontweight="bold"
)
plt.tight_layout()
plt.savefig("results/2_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: results/2_confusion_matrix.png")


print("Plotting confidence distribution...")
preds_df = pd.read_csv("results/bengali_predictions.csv")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Model Confidence — Bengali Zero-shot Predictions", fontsize=13, fontweight="bold")


correct   = preds_df[preds_df["correct"] == True]
incorrect = preds_df[preds_df["correct"] == False]

max_conf = preds_df[["prob_negative", "prob_positive"]].max(axis=1)
correct_conf   = preds_df.loc[preds_df["correct"] == True,  ["prob_negative","prob_positive"]].max(axis=1)
incorrect_conf = preds_df.loc[preds_df["correct"] == False, ["prob_negative","prob_positive"]].max(axis=1)

axes[0].hist(correct_conf,   bins=20, alpha=0.7, color=COLORS["positive"], label=f"Correct ({len(correct_conf)})")
axes[0].hist(incorrect_conf, bins=20, alpha=0.7, color=COLORS["negative"], label=f"Incorrect ({len(incorrect_conf)})")
axes[0].set_title("Confidence: Correct vs Incorrect Predictions")
axes[0].set_xlabel("Max Probability")
axes[0].set_ylabel("Count")
axes[0].legend()

neg_samples = preds_df[preds_df["true_label"] == "Negative"]["prob_negative"]
pos_samples = preds_df[preds_df["true_label"] == "Positive"]["prob_positive"]

axes[1].hist(neg_samples, bins=20, alpha=0.7, color=COLORS["negative"], label="True Negative → P(neg)")
axes[1].hist(pos_samples, bins=20, alpha=0.7, color=COLORS["positive"], label="True Positive → P(pos)")
axes[1].set_title("Confidence by True Label")
axes[1].set_xlabel("Probability for Correct Class")
axes[1].set_ylabel("Count")
axes[1].legend()

plt.tight_layout()
plt.savefig("results/3_confidence_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: results/3_confidence_distribution.png")


print("Plotting language comparison...")


en_acc = history[-1]["val_acc"]
en_f1  = history[-1]["val_f1"]
bn_acc = metrics["accuracy"]
bn_f1  = metrics["f1_macro"]

x     = np.arange(2)
width = 0.3
metric_labels = ["Accuracy", "F1 (Macro)"]
en_vals = [en_acc, en_f1]
bn_vals = [bn_acc, bn_f1]

fig, ax = plt.subplots(figsize=(8, 5))
bars1 = ax.bar(x - width/2, en_vals, width, label="English (source)",
               color=COLORS["blue"], alpha=0.85)
bars2 = ax.bar(x + width/2, bn_vals, width, label="Bengali (zero-shot)",
               color=COLORS["positive"], alpha=0.85)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(metric_labels, fontsize=12)
ax.set_ylim(0, 1.1)
ax.set_ylabel("Score", fontsize=12)
ax.set_title(
    "Cross-Lingual Transfer Performance\nXLM-R: English (fine-tuned) → Bengali (zero-shot)",
    fontsize=13, fontweight="bold"
)
ax.legend(fontsize=11)
ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.4, label="Random baseline")

plt.tight_layout()
plt.savefig("results/4_language_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: results/4_language_comparison.png")


print("Saving sample predictions table...")
sample = pd.concat([
    preds_df[preds_df["correct"] == True].head(5),
    preds_df[preds_df["correct"] == False].head(5)
]).reset_index(drop=True)

sample["confidence"] = sample[["prob_negative","prob_positive"]].max(axis=1).round(3)
sample_out = sample[["text","true_label","predicted","correct","confidence"]]
sample_out.to_csv("results/sample_predictions.csv", index=False)

print("  Saved: results/sample_predictions.csv")
print("\nSample predictions:")
print(sample_out.to_string(index=False))


print("\n" + "="*55)
print("  FINAL SUMMARY")
print("="*55)
print(f"  English Accuracy (fine-tuned): {en_acc*100:.2f}%")
print(f"  Bengali Accuracy (zero-shot):  {bn_acc*100:.2f}%")
print(f"  Transfer gap:                  {(en_acc-bn_acc)*100:.2f}% drop")
print(f"\n  All plots saved to: results/")
print("="*55)