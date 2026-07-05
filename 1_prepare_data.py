

from datasets import load_dataset
import pandas as pd
import os

os.makedirs("data", exist_ok=True)


print("Loading SST-2 (English)...")#loading the English SST-2 dataset using Hugging Face Datasets
sst2 = load_dataset("glue", "sst2")

train_en = pd.DataFrame({#converting the training and validation splits into pandas DataFrames  
    "text":  sst2["train"]["sentence"],
    "label": sst2["train"]["label"],
    "lang":  "en"
})

val_en = pd.DataFrame({
    "text":  sst2["validation"]["sentence"],
    "label": sst2["validation"]["label"],
    "lang":  "en"
})

print(f"  Train: {len(train_en)} samples")
print(f"  Val:   {len(val_en)} samples")
print(f"  Label distribution:\n{train_en['label'].value_counts()}\n")


test_bn = None

print("Trying SentNoB (Bengali)...")#attempting to load a Bengali sentiment dataset from Hugging Face Datasets, with multiple fallbacks in case of issues
try:
    sentnob = load_dataset("sagorsarker/bangla-sentiment-dataset")
    label_map = {"Positive": 1, "Negative": 0, "Neutral": 2}
    test_bn = pd.DataFrame({
        "text":  sentnob["train"]["sentence"],
        "label": [label_map.get(l, -1) for l in sentnob["train"]["label"]],
        "lang":  "bn"
    })
    test_bn = test_bn[test_bn["label"].isin([0, 1])].reset_index(drop=True)
    print(f"  SentNoB loaded: {len(test_bn)} samples")
except Exception as e:
    print(f"  SentNoB failed: {e}")


if test_bn is None or len(test_bn) == 0:
    print("Trying IndicSentiment (Bengali)...")
    try:
        indicsentiment = load_dataset(
            "ai4bharat/IndicSentiment",
            "translation-bn",
            trust_remote_code=True
        )
        label_map = {"Positive": 1, "Negative": 0, "Neutral": 2}
        split = indicsentiment.get("test") or indicsentiment.get("train")
        test_bn = pd.DataFrame({
            "text":  split["INDIC REVIEW"],
            "label": [label_map.get(l, -1) for l in split["LABEL"]],
            "lang":  "bn"
        })
        test_bn = test_bn[test_bn["label"].isin([0, 1])].reset_index(drop=True)
        print(f"  IndicSentiment loaded: {len(test_bn)} samples")
    except Exception as e:
        print(f"  IndicSentiment failed: {e}")


if test_bn is None or len(test_bn) == 0:
    print("Trying Bengali hate speech dataset...")
    try:
        bn_data = load_dataset("rezacsedu/sentiment_analysis_bangla")
        label_map = {0: 0, 1: 1, "negative": 0, "positive": 1}
        split = bn_data.get("train") or list(bn_data.values())[0]
        texts  = split["sentence"] if "sentence" in split.features else split["text"]
        labels = split["label"]
        test_bn = pd.DataFrame({
            "text":  texts,
            "label": [label_map.get(l, l) for l in labels],
            "lang":  "bn"
        })
        test_bn = test_bn[test_bn["label"].isin([0, 1])].reset_index(drop=True)
        print(f"  Bengali sentiment dataset loaded: {len(test_bn)} samples")
    except Exception as e:
        print(f"  Bengali sentiment failed: {e}")


if test_bn is None or len(test_bn) == 0:
    print("Using built-in Bengali test samples (fallback)...")
    test_bn = pd.DataFrame({
        "text": [
            "ডাক্তার খুব সদয় ছিলেন এবং চিকিৎসা নিখুঁতভাবে কাজ করেছে।",
            "অস্ত্রোপচারের পর আমি অনেক ভালো অনুভব করছি। ধন্যবাদ!",
            "সেবাটি অসাধারণ ছিল এবং কর্মীরা খুব বন্ধুত্বপূর্ণ ছিল।",
            "এই পণ্যটি সত্যিই দুর্দান্ত, আমি খুব খুশি।",
            "আজকের দিনটি খুব সুন্দর ছিল।",
            "আমি ঘণ্টার পর ঘণ্টা অপেক্ষা করেছি, কেউ সাহায্য করেনি।",
            "হাসপাতালটি নোংরা ছিল এবং কর্মীরা অভদ্র ছিল।",
            "এই পরিষেবা সম্পূর্ণ বাজে এবং অগ্রহণযোগ্য।",
            "আমি এত হতাশ যে ভাষায় প্রকাশ করা যাচ্ছে না।",
            "খুবই খারাপ অভিজ্ঞতা, আর কখনো আসব না।",
            "চিকিৎসা ঠিকঠাক ছিল, না ভালো না খারাপ।",
            "অ্যাপয়েন্টমেন্ট সময়মতো হয়েছে।",
            "সাধারণ মানের সেবা পেয়েছি।",
            "কিছু ভালো কিছু খারাপ দিক আছে।",
            "এটি একটি সাধারণ অভিজ্ঞতা ছিল।",
        ],
        "label": [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0],
        "lang":  "bn"
    })
    print(f"  Fallback Bengali samples: {len(test_bn)} samples")

print(f"\nBengali test set: {len(test_bn)} samples")
print(f"Label distribution:\n{test_bn['label'].value_counts()}\n")


train_en.to_csv("data/train_en.csv", index=False)
val_en.to_csv("data/val_en.csv",     index=False)
test_bn.to_csv("data/test_bn.csv",   index=False)

print("Saved:")
print("  data/train_en.csv  — English training set")
print("  data/val_en.csv    — English validation set")
print("  data/test_bn.csv   — Bengali test set (zero-shot target)")
print("\nData preparation complete!")