from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import (
    BertTokenizer, BertForSequenceClassification,
    MT5ForConditionalGeneration, MT5Tokenizer
)

import torch
import torch.nn.functional as F
import numpy as np
import re
import csv
from rapidfuzz import process, fuzz


#  Device setup

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


#  Load Toxicity Detection Model (mBERT)

print("🔹 Loading Toxicity Detection Model...")
tokenizer_toxic = BertTokenizer.from_pretrained("bert-base-multilingual-cased")
model_toxic = BertForSequenceClassification.from_pretrained("./mbert-toxic-final")
model_toxic.to(device)
model_toxic.eval()

# ==========================================================
#  Load Rephrase Model (mT5)
# ==========================================================
print("🔹 Loading Rephrase Model...")
REPHRASE_MODEL_DIR = "./rephrase_model"
tokenizer_rephrase = MT5Tokenizer.from_pretrained(REPHRASE_MODEL_DIR, legacy=True)

model_rephrase = MT5ForConditionalGeneration.from_pretrained(REPHRASE_MODEL_DIR)
model_rephrase.to(device)
model_rephrase.eval()

# ==========================================================
#  Load Training Pairs from CSV
# ==========================================================
print("🔹 Loading training pairs from CSV...")
training_pairs = {}
try:
    with open("rephrase_dataset.csv", newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            toxic = r['toxic'].strip()
            polite = r['polite'].strip()
            training_pairs[toxic.lower()] = polite
    print(f"✅ Loaded {len(training_pairs)} training pairs")
except Exception as e:
    print(f"⚠️ Could not load CSV: {e}")
    pass

# ==========================================================
# ✅ Tamil/Thanglish Lexicon
# ==========================================================
tamil_lexicon = {
    "poda dei": "Please leave me alone.",
    "loosu": "That doesn't make sense.",
}

def lexicon_lookup(text):
    t = text.lower().strip()
    return tamil_lexicon.get(t, None)

# ==========================================================
# ✅ Initialize FastAPI
# ==========================================================
app = FastAPI()

# Allow frontend (HTML/JS) to communicate with backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for local testing
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================================
# ✅ Input Schema
# ==========================================================
class TextIn(BaseModel):
    text: str

# ==========================================================
# ✅ Clean Phrases (avoid false toxic)
# ==========================================================
CLEAN_OVERRIDES = {"hi", "hello", "good morning", "welcome", "thank you"}

# ==========================================================
# ✅ Helper to detect bad output
# ==========================================================
BAD_OUTPUT_RE = re.compile(r"<extra_id_\d+>|^\s*$", re.IGNORECASE)
def looks_bad(output_text):
    if output_text is None:
        return True
    if BAD_OUTPUT_RE.search(output_text):
        return True
    # also treat extremely short or punctuation-only as bad
    if len(output_text.strip()) < 3:
        return True
    return False

# ==========================================================
# Rephrase Helper Function (matching test_rephrase.py)
# ==========================================================
def rephrase_text(text: str):
    text = text.strip()
    if text == "":
        return "(empty input)"

    # 1) exact-match fallback from training pairs
    if text.lower() in training_pairs:
        return training_pairs[text.lower()]
    
    # 1.5) fuzzy match with training pairs (helps for typos or small changes)
    if training_pairs:
        best_match = None
        match = process.extractOne(text.lower(), training_pairs.keys(), scorer=fuzz.ratio)
        if match:
            best_match, score, _ = match
            if score > 70:  # similarity threshold
                return training_pairs[best_match]
            
    # 2) lexicon quick-fix for common Tamil/Thanglish slurs
    lex = lexicon_lookup(text)
    if lex:
        return lex

    # 3) tokenize with explicit max_length to avoid warnings
    inputs = tokenizer_rephrase(
        "rephrase: " + text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=64
    ).to(device)

    # 4) generate with beam search (deterministic)
    with torch.no_grad():
        outputs = model_rephrase.generate(
            **inputs,
            max_new_tokens=60,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=2,
            do_sample=False,         # beam search (not sampling)
        )

    result = tokenizer_rephrase.decode(outputs[0], skip_special_tokens=True).strip()

    # 5) if result looks bad, try a fallback strategy:
    if looks_bad(result):
        # try a more exploratory generation (sampling) once
        with torch.no_grad():
            outputs2 = model_rephrase.generate(
                **inputs,
                max_new_tokens=60,
                do_sample=True,
                top_p=0.9,
                temperature=0.9,
                num_return_sequences=1,
                no_repeat_ngram_size=2,
            )
        result2 = tokenizer_rephrase.decode(outputs2[0], skip_special_tokens=True).strip()
        if not looks_bad(result2):
            return result2

        # final fallback: lexicon or training pair approximations
        approx = lexicon_lookup(text)
        if approx:
            return approx

        # if nothing works, return a safe polite phrase
        return "Please be respectful. Let's keep the conversation polite."

    return result




# ==========================================================
# ✅ Main Prediction Endpoint
# ==========================================================
@app.post("/predict")
async def predict(input: TextIn):
    txt = input.text.strip()

    # 1️⃣ Handle empty input
    if txt == "":
        return {
            "text": txt,
            "prediction": "empty",
            "non_toxic_prob": 0.0,
            "toxic_prob": 0.0,
            "rephrased": "Please enter some text."
        }

    # 2️⃣ Quick override for clean words
    if txt.lower() in CLEAN_OVERRIDES:
        return {
            "text": input.text,
            "non_toxic_prob": 0.95,
            "toxic_prob": 0.05,
            "prediction": "non-toxic",
            "rephrased": "No rephrase needed."
        }

    # 2.5️⃣ Check if text is in training pairs (toxic database)
    # This catches Tamil toxic words that mBERT might miss
    is_in_toxic_database = txt.lower() in training_pairs
    
    # 3️⃣ Run Toxicity Detection (mBERT)
    enc = tokenizer_toxic(txt, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)
    with torch.no_grad():
        logits = model_toxic(**enc).logits
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]  # [non-toxic, toxic]

    non_toxic_prob, toxic_prob = float(probs[0]), float(probs[1])
    threshold = 0.8
    
    # Combine mBERT prediction with toxic database check
    # If text is in toxic database OR mBERT says it's toxic, mark as toxic
    if is_in_toxic_database:
        prediction = "toxic"
        # Override probabilities to show it's definitely toxic
        toxic_prob = 0.95
        non_toxic_prob = 0.05
    else:
        prediction = "toxic" if toxic_prob > threshold else "non-toxic"

    # 4️⃣ If toxic, generate polite rephrase
    polite_response = rephrase_text(txt) if prediction == "toxic" else "No rephrase needed."

    # 5️⃣ Return structured JSON
    return {
        "text": input.text,
        "non_toxic_prob": non_toxic_prob,
        "toxic_prob": toxic_prob,
        "prediction": prediction,
        "rephrased": polite_response
    }

# ==========================================================
# ✅ Root Endpoint
# ==========================================================
@app.get("/")
def home():
    return {"message": "Toxicity Detection + Rephrase API is running 🚀"}
