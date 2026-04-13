import json
import torch
from datasets import Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, Seq2SeqTrainer, Seq2SeqTrainingArguments, DataCollatorForSeq2Seq

# ==========================================
# 1. CONFIGURATION: BART-LARGE-CNN
# ==========================================
# "cnn" version is pre-trained for rewriting/summarizing, making it perfect for this.
MODEL_NAME = "facebook/bart-large-cnn" 
DATA_FILE = "ptsd_nightmare_comfort_paired_200_strict_context.json"
OUTPUT_DIR = "./bart_comfort_model"

# ==========================================
# 2. DATA LOADING
# ==========================================
def load_and_process_data(filepath):
    with open(filepath, 'r') as f:
        raw_data = json.load(f)
    
    processed_data = []
    for item in raw_data:
        # Join the list of strings into one paragraph
        nightmare_text = " ".join(item['nightmare'])
        comfort_text = " ".join(item['comfort_rewrite'])
        
        # BART does NOT need a "rewrite:" prefix. It just takes the raw text.
        processed_data.append({
            "input_text": nightmare_text,
            "target_text": comfort_text
        })
    
    return Dataset.from_list(processed_data)

dataset = load_and_process_data(DATA_FILE)
dataset = dataset.train_test_split(test_size=0.1)

# ==========================================
# 3. TOKENIZATION
# ==========================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def preprocess_function(examples):
    model_inputs = tokenizer(
        examples["input_text"], 
        max_length=512, 
        truncation=True, 
        padding="max_length"
    )
    
    labels = tokenizer(
        examples["target_text"], 
        max_length=512, 
        truncation=True, 
        padding="max_length"
    )
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_datasets = dataset.map(preprocess_function, batched=True)

# ==========================================
# 4. TRAINING SETUP
# ==========================================
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",
    learning_rate=3e-5,          # Standard rate for BART
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    save_total_limit=2,
    num_train_epochs=15,         # <--- INCREASED: 5 was too low. 15 forces it to learn.
    weight_decay=0.01,
    predict_with_generate=True,
    logging_steps=10,
)

data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# ==========================================
# 5. RUN TRAINING
# ==========================================
print("Starting training with BART... (This will take longer but gives better results)")
trainer.train()

print(f"Saving model to {OUTPUT_DIR}...")
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("Done! Model saved.")
