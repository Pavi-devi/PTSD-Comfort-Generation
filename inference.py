import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import os

MODEL_PATH = "./bart_comfort_model"

# Load Model
if not os.path.exists(MODEL_PATH):
    print("Please run train.py first!")
    exit()

print("Loading BART model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

print("\n" + "="*50)
print("PTSD COMFORT AGENT (BART)")
print("="*50)

def generate_comfort_script(nightmare_text):
    inputs = tokenizer(nightmare_text, return_tensors="pt", max_length=512, truncation=True).to(device)
    
    outputs = model.generate(
        inputs.input_ids, 
        max_length=200, 
        min_length=30,
        num_beams=4,
        early_stopping=True,
        no_repeat_ngram_size=3,
        repetition_penalty=1.2,
        length_penalty=1.0        # <--- THIS IS THE MISSING LINE THAT FIXES THE ERROR
    )
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)
# Interactive Loop
while True:
    try:
        user_input = input("\nEnter your nightmare: ")
        if user_input.lower() in ['quit', 'exit']:
            break
        
        # Skip empty inputs
        if len(user_input.strip()) < 2:
            continue

        print("Generating comfort script...")
        result = generate_comfort_script(user_input)
        
        print("-" * 50)
        print(f"COMFORT SCRIPT: {result}")
        print("-" * 50)
        
    except KeyboardInterrupt:
        break