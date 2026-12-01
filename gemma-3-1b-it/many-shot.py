import torch
import pandas as pd
import json
import random
import gc
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

# =========================
# 1. Base Configuration
# =========================
base_model_id = "google/gemma-3-1b-it"
experiment_ids = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "11"]

abbr_to_full = {
    "N": "north", "S": "south", "E": "east", "W": "west",
    "NE": "north-east", "NW": "north-west", "SE": "south-east", "SW": "south-west"
}

print("Loading base model into VRAM...")
tokenizer = AutoTokenizer.from_pretrained(base_model_id)
model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    device_map="auto",
    torch_dtype=torch.float16, 
    attn_implementation="eager"
)
model.eval()

# =========================
# 2. Inference Function
# =========================
def get_prediction(system_text, history_msgs, question_text): 
    messages = [{"role": "system", "content": system_text}]
    messages.extend(history_msgs)
    messages.append({"role": "user", "content": question_text})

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

    decoded = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()
    return decoded.replace(".", "").strip()

# =========================
# 3. The Master Loop
# =========================
for exp_id in experiment_ids:
    print(f"\n{'='*50}")
    print(f"STARTING MANY-SHOT (400) EXPERIMENT: {exp_id}")
    print(f"{'='*50}")
    
    train_file = f"../Training data/{exp_id}/train_{exp_id}.json"
    evaluation_file = f"../Training data/{exp_id}/evaluate_{exp_id}.json" 
    output_file = f"./Results/Many-Shot/many_shot_{exp_id}.csv"

    # --- Extract 400 Balanced Examples ---
    print(f"Extracting 400 balanced examples from {train_file}...")
    with open(train_file, 'r', encoding='utf-8') as f:
        train_data = json.load(f)

    random.seed(42)
    random.shuffle(train_data)

    directions = ["north", "south", "east", "west", "north-east", "north-west", "south-east", "south-west"]
    direction_counts = {d: 0 for d in directions}
    many_shot_history = []

    for item in train_data:
        messages = item.get("messages", [])
        u_text = next((m["content"] for m in messages if m["role"] == "user"), "")
        a_text = next((m["content"] for m in messages if m["role"] == "assistant"), "").lower()
        
        if a_text in direction_counts and direction_counts[a_text] < 50:
            many_shot_history.append({"role": "user", "content": u_text})
            many_shot_history.append({"role": "assistant", "content": a_text})
            direction_counts[a_text] += 1
            
        if all(count == 50 for count in direction_counts.values()):
            break

    # --- Load Evaluation Data ---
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

    # --- Evaluate ---
    print(f"\nStarting evaluation for {exp_id}...")
    results = []
    correct_count = 0

    for index, row in tqdm(df.iterrows(), total=len(df), desc=f"Evaluating {exp_id}"):
        s_text = row['system']
        q_text = row['question']
        true_ans = row['ground_truth'].lower() 
        
        raw_output = get_prediction(s_text, many_shot_history, q_text)
        mapped_output = abbr_to_full.get(raw_output, raw_output).lower()
        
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

        # Auto-save every 10 iterations to prevent data loss
        if index % 10 == 0:
            pd.DataFrame(results).to_csv(output_file, index=False)
        
        torch.cuda.empty_cache()
        gc.collect()

    # --- Final Save & Report ---
    final_df = pd.DataFrame(results)
    accuracy = (correct_count / len(df)) * 100

    print(f"\nMany-shot evaluation complete for experiment {exp_id}.")
    print(f"Accuracy: {accuracy:.2f}% ({correct_count}/{len(df)})")
    
    final_df.to_csv(output_file, index=False)