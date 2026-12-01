import torch
import pandas as pd
import json
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

# =========================
# 1. Configuration
# =========================

EXPERIMENT_NAME = "MVD_Qwen3.5_2B"
model_path = os.path.join("..", "models", "qwen2b-MVD")

questions_file = "../COSIT benchmark/questions.jsonl"
answers_file = "../COSIT benchmark/answers.jsonl"

os.makedirs("Results/", exist_ok=True)
output_file = f"Results/{EXPERIMENT_NAME}_benchmark.csv"
summary_file = f"Results/{EXPERIMENT_NAME}_benchmark_summary.json"

# =========================
# 2. Load Data
# =========================
print(f"Loading COSIT benchmark from {questions_file} and {answers_file}...")

def read_jsonl(path):
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]

questions = read_jsonl(questions_file)
answers = read_jsonl(answers_file)

df_q = pd.DataFrame(questions)
df_a = pd.DataFrame(answers)

print(f"Columns in questions file: {df_q.columns.tolist()}")
print(f"Columns in answers file: {df_a.columns.tolist()}")

answer_col = [c for c in df_a.columns if c != "id"][0]
df_a = df_a.rename(columns={answer_col: "ground_truth"})

# Merge
df = pd.merge(df_q, df_a, on="id")
print(f"Loaded {len(df)} test cases ready for evaluation.")

# =========================
# 3. Load Model & Tokenizer
# =========================
print(f"Loading model: {model_path}...")
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True
)
model.eval()

# =========================
# 4. Helper Variables & Functions
# =========================
abbr_to_full = {
    "N": "north", "S": "south", "E": "east", "W": "west",
    "NE": "north-east", "NW": "north-west", "SE": "south-east", "SW": "south-west"
}

system_prompt = (
    "You are a helpful assistant. I will give you a question about directions. "
    "The answer is either north, south, east, west, north-east, north-west, south-east or south-west. "
    "Please only reply with the answer. No yapping."
)

def get_prediction(question_text):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question_text}
    ]
    
    prompt = tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=5, 
            do_sample=False,  
            pad_token_id=tokenizer.eos_token_id
        )
    
    input_length = inputs.input_ids.shape[1]
    response = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True).strip()
    return response

# =========================
# 5. Evaluation Loop
# =========================
print(f"Starting evaluation on {len(df)} COSIT questions...")
correct_count = 0
results = []

for index, row in tqdm(df.iterrows(), total=len(df)):
    q_text = row['question']
    true_ans = row['ground_truth'].lower() 
    
    # 1. Ask Model
    raw_output = get_prediction(q_text)
    
    # 2. Map Output
    raw_lower = raw_output.lower()
    mapped_output = raw_lower.strip() # Default fallback
    
    # Ordered by length to ensure diagonals (south-west) match before cardinals (south)
    directions = [
        "north-west", "north-east", "south-west", "south-east", 
        "north", "south", "east", "west"
    ]
    
    for d in directions:
        # Catches "south-west", "southwest", and "south west" safely inside any text noise
        if d in raw_lower or d.replace("-", "") in raw_lower or d.replace("-", " ") in raw_lower:
            mapped_output = d
            break
            
    # Fallback for pure abbreviations (e.g., "SW" or "N.")
    clean_upper = raw_output.strip().strip('.!,\n').upper()
    if clean_upper in abbr_to_full:
        mapped_output = abbr_to_full[clean_upper].lower()
    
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

# Define ID ranges for all templates
template_ranges = {
    "T1": (1, 960),
    "T2": (961, 1920),
    "T3": (1921, 2880),
    "T4": (2881, 3840),
    "T5": (3841, 4800),
    "T6": (4801, 5760)
}

template_metrics = {}

# Dynamically calculate accuracies for each template
for t_name, (start_id, end_id) in template_ranges.items():
    t_df = final_df[(final_df['id'] >= start_id) & (final_df['id'] <= end_id)]
    t_total = len(t_df)
    t_correct = int(t_df['correct'].sum()) if t_total > 0 else 0
    t_accuracy = (t_correct / t_total) * 100 if t_total > 0 else 0.0
    
    template_metrics[t_name] = {
        "total": t_total,
        "correct": t_correct,
        "accuracy": t_accuracy,
        "start": start_id,
        "end": end_id
    }

print(f"\n[{EXPERIMENT_NAME}] Evaluation complete.")
print(f"Overall Dataset Accuracy: {accuracy:.2f}% ({correct_count}/{len(df)})")

# Print all template accuracies nicely
for t_name, metrics in template_metrics.items():
    print(f"Template {t_name} Accuracy (IDs {metrics['start']}-{metrics['end']}): {metrics['accuracy']:.2f}% ({metrics['correct']}/{metrics['total']})")

final_df.to_csv(output_file, index=False)

summary = {
    "experiment": EXPERIMENT_NAME,
    "total_questions": len(df),
    "correct": correct_count,
    "accuracy_percent": float(accuracy),
}

# Add individual template metrics to the JSON summary file
for t_name, metrics in template_metrics.items():
    summary[f"{t_name.lower()}_total"] = metrics["total"]
    summary[f"{t_name.lower()}_correct"] = metrics["correct"]
    summary[f"{t_name.lower()}_accuracy_percent"] = float(metrics["accuracy"])

with open(summary_file, 'w') as f:
    json.dump(summary, f, indent=4)
    
print(f"Data saved to {output_file} and {summary_file}")