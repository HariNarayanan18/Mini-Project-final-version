from transformers import BertTokenizer, BertForSequenceClassification
import torch

model_dir = "./mbert-toxic-final"

# Load tokenizer and model
tokenizer = BertTokenizer.from_pretrained("bert-base-multilingual-cased")
model = BertForSequenceClassification.from_pretrained(model_dir)

# Choose GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# Simple test text
text = "This is a horrible comment"
inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)

with torch.no_grad():
    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)
    print("Probabilities [non-toxic, toxic]:", probs.cpu().numpy())
