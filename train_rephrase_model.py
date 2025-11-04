# ==========================================
# train_rephrase_model.py
# ==========================================

from transformers import MT5ForConditionalGeneration, MT5Tokenizer, Trainer, TrainingArguments
from datasets import Dataset
import pandas as pd
import torch

# -------------------------------------------------
# Step 1. Load your rephrasing dataset
# -------------------------------------------------
df = pd.read_csv("rephrase_dataset.csv")

# Optional: add a prefix to make model understand better
df["input_text"] = "rephrase: " + df["toxic"]
df["target_text"] = df["polite"]

dataset = Dataset.from_pandas(df)

# -------------------------------------------------
# Step 2. Split into train and test
# -------------------------------------------------
split_dataset = dataset.train_test_split(test_size=0.2, seed=42)
train_dataset = split_dataset["train"]
test_dataset = split_dataset["test"]

# -------------------------------------------------
# Step 3. Load tokenizer and model
# -------------------------------------------------
model_name = "google/mt5-small"
tokenizer = MT5Tokenizer.from_pretrained(model_name)

model = MT5ForConditionalGeneration.from_pretrained(model_name, use_safetensors=True)


# -------------------------------------------------
# Step 4. Tokenization function
# -------------------------------------------------
def preprocess_function(examples):
    model_inputs = tokenizer(
        examples["input_text"],
        max_length=64,
        truncation=True,
        padding="max_length"
    )

    labels = tokenizer(
        text_target=examples["target_text"],
        max_length=64,
        truncation=True,
        padding="max_length"
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_datasets = split_dataset.map(preprocess_function, batched=True)

# -------------------------------------------------
# Step 5. Training configuration
# -------------------------------------------------
training_args = TrainingArguments(
    output_dir="./rephrase_model",
    eval_strategy="epoch",
    learning_rate=2e-4,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=10,
    weight_decay=0.01,
    save_total_limit=2,
    logging_dir="./logs",
    logging_steps=10,
    push_to_hub=False,
)

# -------------------------------------------------
# Step 6. Trainer setup
# -------------------------------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
)

# -------------------------------------------------
# Step 7. Train
# -------------------------------------------------
trainer.train()

# -------------------------------------------------
# Step 8. Save model
# -------------------------------------------------
model.save_pretrained("./rephrase_model")
tokenizer.save_pretrained("./rephrase_model")

print("✅ Training completed and model saved at ./rephrase_model")
