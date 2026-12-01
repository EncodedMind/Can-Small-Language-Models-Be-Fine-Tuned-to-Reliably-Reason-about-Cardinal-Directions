import torch
import pandas as pd
import json
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

# =========================
# 1. Configuration
# =========================
EXPERIMENT_ID = "1"
base_model_id = "google/gemma-3-1b-it"
evaluation_file = f"../Training data/{EXPERIMENT_ID}/evaluate_{EXPERIMENT_ID}.json"
output_file = f"./Results/Zero-Shot/zero_shot_{EXPERIMENT_ID}.csv"

# Mapping Model Output (Abbreviations) -> Benchmark Format (Full Words)
abbr_to_full = {
    "N": "north", "S": "south", "E": "east", "W": "west",
    "NE": "north-east", "NW": "north-west", "SE": "south-east", "SW": "south-west"
}

# =========================
# 2. Load Data
# =========================
print(f"Loading dataset from {evaluation_file}...")

with open(evaluation_file, 'r', encoding='utf-8') as f:
    raw_data = json.load(f)

parsed_data = []

# Loop through each item in the JSON and extract the roles
for idx, item in enumerate(raw_data):
    messages = item.get("messages", [])
    
    system_text = ""
    user_text = ""
    assistant_text = ""
    
    for msg in messages:
        if msg["role"] == "system":
            system_text = msg["content"]
        elif msg["role"] == "user":
            user_text = msg["content"]
        elif msg["role"] == "assistant":
            assistant_text = msg["content"]
            
    parsed_data.append({
        "id": idx + 1, # Generate a simple ID
        "system": system_text,
        "question": user_text,
        "ground_truth": assistant_text
    })

df = pd.DataFrame(parsed_data)
print(f"Successfully loaded {len(df)} test cases ready for evaluation.")

# =========================
# 3. Load Base Model
# =========================
print(f"Loading base model...")
tokenizer = AutoTokenizer.from_pretrained(base_model_id)
model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    device_map="auto",
    torch_dtype=torch.float16,
    attn_implementation="eager"
)

model.eval()

# =========================
# 4. Inference Function
# =========================
def get_prediction(system_text, question_text):
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": question_text}
    ]

    # Tokenize
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    ).to(model.device)

    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=10, 
            do_sample=False
        )

    # Decode
    decoded = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()
    
    # Clean up
    decoded = decoded.replace(".", "").strip()
    return decoded

# =========================
# 5. Run Benchmark
# =========================
print("\nStarting evaluation...")

results = []
correct_count = 0

# using tqdm to track progress
for index, row in tqdm(df.iterrows(), total=len(df)):
    s_text = row['system']
    q_text = row['question']
    true_ans = row['ground_truth'].lower() # normalize to lowercase
    
    # 1. Ask Model
    raw_output = get_prediction(s_text, q_text)
    
    # 2. Map Abbreviation to Full Word
    # If model outputs "SW", we convert to "south-west" to match benchmark
    mapped_output = abbr_to_full.get(raw_output, raw_output).lower()
    
    # 3. Check Correctness
    is_correct = (mapped_output == true_ans)
    if is_correct:
        correct_count += 1
        
    results.append({
        "id": row['id'],
        "question": q_text,
        "raw_model_output": raw_output,
        "mapped_answer": mapped_output,
        "ground_truth": true_ans,
        "correct": is_correct
    })

# =========================
# 6. Save & Report
# =========================
final_df = pd.DataFrame(results)
accuracy = (correct_count / len(df)) * 100

print("\nEvaluation complete.")
print(f"Accuracy: {accuracy:.2f}% ({correct_count}/{len(df)})")
print(f"Saving detailed results to {output_file}...")

final_df.to_csv(output_file, index=False)
