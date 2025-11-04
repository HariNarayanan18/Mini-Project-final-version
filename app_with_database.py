from fastapi import FastAPI, HTTPException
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
from datetime import datetime
import sqlite3
from typing import Optional, List


# ✅ Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ✅ Database Setup
def init_database():
    """Initialize SQLite database and create comments table"""
    conn = sqlite3.connect('blog_comments.db')
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS comments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            author TEXT NOT NULL,
            original_text TEXT NOT NULL,
            prediction TEXT NOT NULL,
            rephrased TEXT,
            toxic_prob REAL,
            non_toxic_prob REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    conn.close()
    print("✅ Database initialized")

# Initialize database on startup
init_database()


# ✅ Load Toxicity Detection Model (mBERT)
print("🔹 Loading Toxicity Detection Model...")
tokenizer_toxic = BertTokenizer.from_pretrained("bert-base-multilingual-cased")
model_toxic = BertForSequenceClassification.from_pretrained("./mbert-toxic-final")
model_toxic.to(device)
model_toxic.eval()

# ✅ Load Rephrase Model (mT5)
print("🔹 Loading Rephrase Model...")
REPHRASE_MODEL_DIR = "./rephrase_model"
tokenizer_rephrase = MT5Tokenizer.from_pretrained(REPHRASE_MODEL_DIR, legacy=True)
model_rephrase = MT5ForConditionalGeneration.from_pretrained(REPHRASE_MODEL_DIR)
model_rephrase.to(device)
model_rephrase.eval()

# ✅ Load Training Pairs from CSV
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

# ✅ Tamil/Thanglish Lexicon
tamil_lexicon = {
    "poda dei": "Please leave me alone.",
    "loosu": "That doesn't make sense.",
}

def lexicon_lookup(text):
    t = text.lower().strip()
    return tamil_lexicon.get(t, None)

# ✅ Initialize FastAPI
app = FastAPI()

# Allow frontend (HTML/JS) to communicate with backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for local testing
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Input Schemas
class TextIn(BaseModel):
    text: str

class CommentIn(BaseModel):
    author: str
    text: str

class CommentOut(BaseModel):
    id: int
    author: str
    original_text: str
    prediction: str
    rephrased: Optional[str]
    toxic_prob: float
    non_toxic_prob: float
    timestamp: str

# ✅ Clean Phrases (avoid false toxic)
CLEAN_OVERRIDES = {"hi", "hello", "good morning", "welcome", "thank you"}

# ✅ Helper to detect bad output
BAD_OUTPUT_RE = re.compile(r"<extra_id_\d+>|^\s*$", re.IGNORECASE)
def looks_bad(output_text):
    if output_text is None:
        return True
    if BAD_OUTPUT_RE.search(output_text):
        return True
    if len(output_text.strip()) < 3:
        return True
    return False

# ✅ Rephrase Helper Function
def rephrase_text(text: str):
    text = text.strip()
    if text == "":
        return "(empty input)"

    # 1) exact-match fallback from training pairs
    if text.lower() in training_pairs:
        return training_pairs[text.lower()]
    
    # 1.5) fuzzy match with training pairs
    if training_pairs:
        best_match = None
        match = process.extractOne(text.lower(), training_pairs.keys(), scorer=fuzz.ratio)
        if match:
            best_match, score, _ = match
            if score > 70:
                return training_pairs[best_match]
            
    # 2) lexicon quick-fix
    lex = lexicon_lookup(text)
    if lex:
        return lex

    # 3) tokenize
    inputs = tokenizer_rephrase(
        "rephrase: " + text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=64
    ).to(device)

    # 4) generate with beam search
    with torch.no_grad():
        outputs = model_rephrase.generate(
            **inputs,
            max_new_tokens=60,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=2,
            do_sample=False,
        )

    result = tokenizer_rephrase.decode(outputs[0], skip_special_tokens=True).strip()

    # 5) if result looks bad, try fallback
    if looks_bad(result):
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

        approx = lexicon_lookup(text)
        if approx:
            return approx

        return "Please be respectful. Let's keep the conversation polite."

    return result


# ✅ Main Prediction Endpoint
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
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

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


# ✅ Database Endpoints

@app.post("/comments", response_model=CommentOut)
async def create_comment(comment: CommentIn):
    """Save a comment to the database"""
    txt = comment.text.strip()
    
    if txt == "":
        raise HTTPException(status_code=400, detail="Comment text cannot be empty")
    
    # Get toxicity prediction
    if txt.lower() in CLEAN_OVERRIDES:
        prediction = "non-toxic"
        non_toxic_prob = 0.95
        toxic_prob = 0.05
        rephrased = "No rephrase needed."
    else:
        # Check if text is in toxic database (catches Tamil words)
        is_in_toxic_database = txt.lower() in training_pairs
        
        enc = tokenizer_toxic(txt, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)
        with torch.no_grad():
            logits = model_toxic(**enc).logits
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        
        non_toxic_prob, toxic_prob = float(probs[0]), float(probs[1])
        
        # Combine mBERT prediction with toxic database check
        if is_in_toxic_database:
            prediction = "toxic"
            toxic_prob = 0.95
            non_toxic_prob = 0.05
        else:
            prediction = "toxic" if toxic_prob > 0.8 else "non-toxic"
        
        rephrased = rephrase_text(txt) if prediction == "toxic" else "No rephrase needed."
    
    # Save to database
    conn = sqlite3.connect('blog_comments.db')
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO comments (author, original_text, prediction, rephrased, toxic_prob, non_toxic_prob)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (comment.author, txt, prediction, rephrased, toxic_prob, non_toxic_prob))
    
    comment_id = cursor.lastrowid
    conn.commit()
    
    # Get the created comment
    cursor.execute('SELECT * FROM comments WHERE id = ?', (comment_id,))
    row = cursor.fetchone()
    conn.close()
    
    return {
        "id": row[0],
        "author": row[1],
        "original_text": row[2],
        "prediction": row[3],
        "rephrased": row[4],
        "toxic_prob": row[5],
        "non_toxic_prob": row[6],
        "timestamp": row[7]
    }


@app.get("/comments", response_model=List[CommentOut])
async def get_comments(limit: int = 50):
    """Get all comments from the database"""
    conn = sqlite3.connect('blog_comments.db')
    cursor = conn.cursor()
    
    cursor.execute('SELECT * FROM comments ORDER BY timestamp DESC LIMIT ?', (limit,))
    rows = cursor.fetchall()
    conn.close()
    
    comments = []
    for row in rows:
        comments.append({
            "id": row[0],
            "author": row[1],
            "original_text": row[2],
            "prediction": row[3],
            "rephrased": row[4],
            "toxic_prob": row[5],
            "non_toxic_prob": row[6],
            "timestamp": row[7]
        })
    
    return comments


@app.delete("/comments/{comment_id}")
async def delete_comment(comment_id: int):
    """Delete a specific comment from the database"""
    conn = sqlite3.connect('blog_comments.db')
    cursor = conn.cursor()
    
    cursor.execute('DELETE FROM comments WHERE id = ?', (comment_id,))
    
    if cursor.rowcount == 0:
        conn.close()
        raise HTTPException(status_code=404, detail="Comment not found")
    
    conn.commit()
    conn.close()
    
    return {"message": "Comment deleted successfully", "id": comment_id}


@app.delete("/comments")
async def delete_all_comments():
    """Delete all comments from the database"""
    conn = sqlite3.connect('blog_comments.db')
    cursor = conn.cursor()
    
    cursor.execute('DELETE FROM comments')
    deleted_count = cursor.rowcount
    
    conn.commit()
    conn.close()
    
    return {"message": f"Deleted {deleted_count} comments"}


# ✅ Root Endpoint
@app.get("/")
def home():
    return {"message": "Toxicity Detection + Rephrase API with Database is running 🚀"}

