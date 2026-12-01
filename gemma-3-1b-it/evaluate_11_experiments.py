import torch
import pandas as pd
import json
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

# =========================
# 1. Configuration
# =========================
EXPERIMENT_ID = "1"
model_path = os.path.join("..", "models", f"gemma-{EXPERIMENT_ID}")
eval_file = f"../Training data/{EXPERIMENT_ID}/evaluate_{EXPERIMENT_ID}.json"

results_dir = f"Results/{EXPERIMENT_ID}"
output_file = os.path.join(results_dir, f"evaluation_details_{EXPERIMENT_ID}.csv")
summary_file = os.path.join(results_dir, f"evaluation_summary_{EXPERIMENT_ID}.json")

# =========================
# 2. Load Evaluation Data
# =========================
print(f"Loading evaluation dataset from {eval_file}...")
os.makedirs(results_dir, exist_ok=True)

with open(eval_file, 'r', encoding='utf-8') as f:
    eval_data = json.load(f)

print(f"Loaded {len(eval_data)} test cases ready for evaluation.")

# =========================
# 3. Load Model & Tokenizer
# =========================
print(f"Loading fine-tuned model from {model_path}...")
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    torch_dtype=torch.float16,
    attn_implementation="eager"
)
model.eval()

# =========================
# 4. Inference Function
# =========================
def get_prediction(system_prompt, question_text):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question_text}
    ]

    # Tokenize utilizing the model's native chat template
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
            max_new_tokens=10, # Keep it small, the answer is only 1-2 words
            do_sample=False,   # Greedy decoding for absolute deterministic answers
            temperature=None,
            top_p=None
        )

    # Decode only the newly generated tokens
    decoded = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
    
    # Clean up output (lowercase, strip trailing spaces/periods)
    clean_output = decoded.lower().replace(".", "").strip()
    return clean_output

# =========================
# 5. Run Benchmark
# =========================
print("\nStarting evaluation...")

results = []
correct_count = 0

for idx, item in enumerate(tqdm(eval_data, total=len(eval_data))):
    messages = item.get("messages", [])
    
    # Extract the parts directly from the JSON
    sys_content = ""
    user_content = ""
    ground_truth = ""
    
    for msg in messages:
        if msg["role"] == "system":
            sys_content = msg["content"]
        elif msg["role"] == "user":
            user_content = msg["content"]
        elif msg["role"] == "assistant":
            # The exact answer we expect it to learn
            ground_truth = msg["content"].lower().strip() 

    # 1. Ask Model
    model_prediction = get_prediction(sys_content, user_content)
    
    # 2. Check Correctness (Exact match)
    is_correct = (model_prediction == ground_truth)
    if is_correct:
        correct_count += 1
        
    results.append({
        "question": user_content,
        "model_prediction": model_prediction,
        "ground_truth": ground_truth,
        "correct": is_correct
    })

# =========================
# 6. Save & Report
# =========================
final_df = pd.DataFrame(results)
accuracy = (correct_count / len(eval_data)) * 100

print(f"\n====================================")
print(f"Evaluation complete for experiment {EXPERIMENT_ID}.")
print(f"Accuracy: {accuracy:.2f}% ({correct_count}/{len(eval_data)})")
print(f"====================================\n")

print(f"Saving detailed results to {output_file}...")
final_df.to_csv(output_file, index=False)

summary = {
    "experiment_id": EXPERIMENT_ID,
    "model_path": model_path,
    "num_eval_examples": len(eval_data),
    "num_correct": correct_count,
    "accuracy_percent": accuracy,
}
with open(summary_file, "w") as f:
    json.dump(summary, f, indent=2)

print(f"Saved benchmark summary to {summary_file}")