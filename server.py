

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os

app = Flask(__name__)
CORS(app)  


MODEL_DIR  = "models/xlmr_sentiment"
MAX_LENGTH = 128
LABELS     = ["negative", "positive"]
device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")


print(f"Loading model from {MODEL_DIR}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model     = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()
print(f"Model loaded on {device} ✓")


def predict(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs   = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]

    sentiment = LABELS[probs.argmax()]
    return {
        "sentiment":  sentiment,
        "confidence": {
            "negative": round(float(probs[0]) * 100),
            "positive": round(float(probs[1]) * 100),
            "neutral":  0
        },
        "model":         "XLM-R (fine-tuned on SST-2)",
        "transfer_type": "zero-shot cross-lingual" if any(
            "\u0980" <= c <= "\u09FF" for c in text
        ) else "source language (English)",
        "explanation": (
            f"The model predicted '{sentiment}' sentiment with "
            f"{round(float(probs.max()) * 100)}% confidence. "
            + ("This uses zero-shot cross-lingual transfer — the model was trained only on English but generalises to Bengali through shared XLM-R multilingual representations."
               if any("\u0980" <= c <= "\u09FF" for c in text)
               else "This is a direct English prediction from the fine-tuned XLM-R model.")
        )
    }


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json()
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided"}), 400

    try:
        result = predict(text)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "xlm-roberta-base", "device": str(device)})

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "XLM-R Sentiment API is running",
        "endpoints": {
            "POST /predict": "Analyse sentiment of text",
            "GET  /health":  "Check server status"
        }
    })


if __name__ == "__main__":
    print("\n" + "="*50)
    print("  XLM-R Sentiment API")
    print("  http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=False, port=5000)