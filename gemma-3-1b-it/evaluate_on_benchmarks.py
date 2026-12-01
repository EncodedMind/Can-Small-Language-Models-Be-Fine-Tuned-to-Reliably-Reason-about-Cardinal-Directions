import os
import subprocess

# =========================
# 1. Configuration
# =========================
base_model_id = "google/gemma-3-1b-it"
experiments = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "64_Comb"]

FINETUNED_DIR = "../models"

# Ensure output directory exists
os.makedirs("./Results/Benchmarks", exist_ok=True)

EVAL_TASKS = "piqa,arc_easy,arc_challenge,gsm8k,stepgame"

# =========================
# 2. Run Base Model First
# =========================
print("=========================================")
print(f"STARTING BASE MODEL ON {EVAL_TASKS}")
print("=========================================")

base_cmd = f"lm_eval --model hf --model_args pretrained={base_model_id},dtype=float16 --include_path ./ --tasks {EVAL_TASKS} --device cuda:0 --batch_size 8 --limit 10000 --output_path ./Results/Benchmarks/base_eval.json"
subprocess.run(base_cmd, shell=True)

# =========================
# 3. Loop Through Fine-Tuned Models
# =========================
for exp in experiments:
    print(f"\n=========================================")
    print(f"STARTING FINE-TUNED MODEL {exp} ON {EVAL_TASKS}")
    print(f"=========================================")
    
    model_path = os.path.join(FINETUNED_DIR, f"gemma-{exp}") 
    
    exp_cmd = f"lm_eval --model hf --model_args pretrained={model_path},dtype=float16 --include_path ./ --tasks {EVAL_TASKS} --device cuda:0 --batch_size 8 --limit 10000 --output_path ./Results/Benchmarks/{exp}_eval.json"
    
    subprocess.run(exp_cmd, shell=True)

print("\nBenchmark evaluation complete. Results are saved under ./Results/Benchmarks/.")