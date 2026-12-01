import torch
import pandas as pd
import json
import random
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

# =========================
# 1. Configuration
# =========================
EXPERIMENT_ID = "1"
base_model_id = "google/gemma-3-1b-it"
train_file = f"../Training data/{EXPERIMENT_ID}/train_{EXPERIMENT_ID}.json"
evaluation_file = f"../Training data/{EXPERIMENT_ID}/evaluate_{EXPERIMENT_ID}.json" 
output_file = f"./Results/Few-Shot/few_shot_{EXPERIMENT_ID}.csv"

# Mapping Model Output (Abbreviations) -> Benchmark Format (Full Words)
abbr_to_full = {
    "N": "north", "S": "south", "E": "east", "W": "west",
    "NE": "north-east", "NW": "north-west", "SE": "south-east", "SW": "south-west"
}

# =========================
# 2. Extract 16 Balanced Few-Shot Examples from Training Data
# =========================
print(f"Extracting 16 balanced examples from {train_file}...")

with open(train_file, 'r', encoding='utf-8') as f:
    train_data = json.load(f)

# Shuffle to ensure we get random examples
random.seed(42)
random.shuffle(train_data)

directions = ["north", "south", "east", "west", "north-east", "north-west", "south-east", "south-west"]
direction_counts = {d: 0 for d in directions}
few_shot_history = []

for item in train_data:
    messages = item.get("messages", [])
    u_text = next((m["content"] for m in messages if m["role"] == "user"), "")
    a_text = next((m["content"] for m in messages if m["role"] == "assistant"), "").lower()
    
    # If we haven't collected 2 of this direction yet, add it to our history
    if a_text in direction_counts and direction_counts[a_text] < 2:
        few_shot_history.append({"role": "user", "content": u_text})
        few_shot_history.append({"role": "assistant", "content": a_text})
        direction_counts[a_text] += 1
        
    # Break early if we have 2 of every direction (16 total examples)
    if all(count == 2 for count in direction_counts.values()):
        break

print(f"Successfully extracted 16 few-shot examples (2 per direction).")

# =========================
# 3. Load Evaluation Data
# =========================
print(f"Loading evaluation dataset from {evaluation_file}...")

with open(evaluation_file, 'r', encoding='utf-8') as f:
    eval_data = json.load(f)

parsed_data = []

for idx, item in enumerate(eval_data):
    messages = item.get("messages", [])
    
    system_text = next((m["content"] for m in messages if m["role"] == "system"), "")
    user_text = next((m["content"] for m in messages if m["role"] == "user"), "")
    assistant_text = next((m["content"] for m in messages if m["role"] == "assistant"), "")
            
    parsed_data.append({
        "id": idx + 1,
        "system": system_text,
        "question": user_text,
        "ground_truth": assistant_text
    })

df = pd.DataFrame(parsed_data)
print(f"Loaded {len(df)} test cases ready for evaluation.")

# =========================
# 4. Load Base Model 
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
# 5. Inference Function
# =========================
def get_prediction(system_text, few_shot_msgs, question_text): 
    # Build the conversation: System -> 16 Few Shot Turns -> Final Question
    messages = [{"role": "system", "content": system_text}]
    messages.extend(few_shot_msgs)
    messages.append({"role": "user", "content": question_text})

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
    return decoded.replace(".", "").strip()

# =========================
# 6. Run Benchmark
# =========================
print("\nStarting 16-Shot evaluation...")

results = []
correct_count = 0

for index, row in tqdm(df.iterrows(), total=len(df)):
    s_text = row['system']
    q_text = row['question']
    true_ans = row['ground_truth'].lower() 
    
    # 1. Ask Model (Pass the extracted history)
    raw_output = get_prediction(s_text, few_shot_history, q_text)
    
    # 2. Map Abbreviation to Full Word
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
# 7. Save & Report
# =========================
final_df = pd.DataFrame(results)
accuracy = (correct_count / len(df)) * 100

print("\nEvaluation complete.")
print(f"Few-Shot Accuracy: {accuracy:.2f}% ({correct_count}/{len(df)})")
print(f"Saving detailed results to {output_file}...")

final_df.to_csv(output_file, index=False)