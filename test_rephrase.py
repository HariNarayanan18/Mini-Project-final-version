from transformers import MT5ForConditionalGeneration, MT5Tokenizer
import torch
import re
import csv
from rapidfuzz import process, fuzz


# ---- config ----
MODEL_DIR = "./rephrase_model"
MAX_INPUT_LENGTH = 64        # truncate input to this many tokens
MAX_OUTPUT_TOKENS = 60       # max tokens to generate
NUM_BEAMS = 4                # beam search
NO_REPEAT_NGRAM_SIZE = 2
FALLBACK_PROB = 0.85         # used in lexicon fallback (optional)

# ---- load model/tokenizer ----
tokenizer = MT5Tokenizer.from_pretrained(MODEL_DIR)
model = MT5ForConditionalGeneration.from_pretrained(MODEL_DIR)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# ---- optional quick lookup from training pairs (exact match fallback) ----
training_pairs = {}
try:
    with open("rephrase_dataset.csv", newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            toxic = r['toxic'].strip()
            polite = r['polite'].strip()
            training_pairs[toxic.lower()] = polite
except Exception:
    # file might not exist or has different headers; ignore
    pass

# ---- small Tamil/Thanglish lexicon fallback (expandable) ----
tamil_lexicon = {
    
    "poda dei": "Please leave me alone.",
    "loosu": "That doesn’t make sense.",
    
}
def lexicon_lookup(text):
    t = text.lower().strip()
    return tamil_lexicon.get(t, None)

# ---- helper to detect bad output ----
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

# ---- main rephrase function ----
def rephrase_text(text):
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
            if score > 70:  # similarity threshold (you can adjust 70–90)
                return training_pairs[best_match]
            
    # 2) lexicon quick-fix for common Tamil/Thanglish slurs
    lex = lexicon_lookup(text)
    if lex:
        return lex

    # 3) tokenize with explicit max_length to avoid warnings
    inputs = tokenizer(
        "rephrase: " + text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=MAX_INPUT_LENGTH
    ).to(device)

    # 4) generate with beam search (deterministic)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_OUTPUT_TOKENS,
            num_beams=NUM_BEAMS,
            early_stopping=True,
            no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
            do_sample=False,         # beam search (not sampling)
        )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    # 5) if result looks bad, try a fallback strategy:
    if looks_bad(result):
        # try a more exploratory generation (sampling) once
        with torch.no_grad():
            outputs2 = model.generate(
                **inputs,
                max_new_tokens=MAX_OUTPUT_TOKENS,
                do_sample=True,
                top_p=0.9,
                temperature=0.9,
                num_return_sequences=1,
                no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
            )
        result2 = tokenizer.decode(outputs2[0], skip_special_tokens=True).strip()
        if not looks_bad(result2):
            return result2

        # final fallback: lexicon or training pair approximations
        approx = lexicon_lookup(text)
        if approx:
            return approx

        # if nothing works, return a safe polite phrase
        return "Please be respectful. Let's keep the conversation polite."

    return result

# ---- interactive loop ----
if __name__ == "__main__":
    print("Model ready. Type toxic sentences to get polite rephrases (type 'quit' to exit).")
    while True:
        s = input("\nEnter a toxic sentence (or 'quit' to exit): ").strip()
        if s.lower() in {"quit", "exit"}:
            break
        polite = rephrase_text(s)
        print(f"👉 Polite version: {polite}\n")
