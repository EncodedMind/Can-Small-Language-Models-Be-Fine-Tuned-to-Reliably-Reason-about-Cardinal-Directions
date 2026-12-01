import torch
import matplotlib.pyplot as plt
import json
import os
import pandas as pd
import math
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    TrainerCallback
)

# --- Parameters ---
EXPERIMENT_ID = "MVD_Same_Standard_Prompted"
LEARNING_RATE = 1e-5        
BATCH_SIZE = 2              
GRAD_ACCUM = 4              
EPOCHS = 5                  
LR_SCHEDULER = "cosine"     
WEIGHT_DECAY = 0.1          
WARMUP_RATIO = 0.15         
MAX_LENGTH = 128
SEED = 42

# --- Configuration ---
model_id = "google/gemma-3-1b-it"
output_dir = os.path.join("..", "models", f"gemma-{EXPERIMENT_ID}")

QUESTIONS_FILE = "../Training data/MVD/questions_same.jsonl"
ANSWERS_FILE = "../Training data/MVD/answers_same.jsonl"

# --- 1. Load Tokenizer ---
print(f"Loading {model_id} tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_id)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# --- 2. Load and Merge Datasets Natively ---
print("Loading and dynamically merging datasets with system prompts...")

system_prompt = (
    "You are a helpful assistant. I will give you a question about directions. "
    "The answer is either north, south, east, west, north-east, north-west, south-east or south-west. "
    "Please only reply with the answer. No yapping."
)

q_dict = {}
with open(QUESTIONS_FILE, 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line.strip())
        q_dict[data["id"]] = data["question"]

messages_list = []
with open(ANSWERS_FILE, 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line.strip())
        q_id = data["id"]
        
        if q_id in q_dict:
            question_text = q_dict[q_id]
            answer_text = data["absoluteAnswer"]
            
            # Form the strict chat conversation with the system prompt
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question_text},
                {"role": "assistant", "content": answer_text}
            ]
            
            # Store the raw messages array so the downstream map function can use it
            messages_list.append({"messages": messages})

# Create the HuggingFace Dataset
full_dataset = Dataset.from_list(messages_list)

# Split the dataset (10% for validation)
split_dataset = full_dataset.train_test_split(test_size=0.1, seed=SEED)
train_dataset = split_dataset['train']
eval_dataset = split_dataset['test']

print(f"Loaded {len(train_dataset)} training examples and {len(eval_dataset)} validation examples.")

# --- 3. Load Model ---
print(f"Loading {model_id} model weights...")
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=torch.float32,
)

# --- 4. Apply Standard ChatML Tokenization ---
print("Applying standard tokenization (Loss calculated over the entire prompt)...")

def tokenize_standard(example):
    tokenized = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=True,
        max_length=MAX_LENGTH,
        truncation=True,
        padding="max_length",
        return_dict=True
    )
    
    tokenized["labels"] = tokenized["input_ids"].copy()
    
    return tokenized

train_dataset = train_dataset.map(tokenize_standard, remove_columns=train_dataset.column_names)
eval_dataset = eval_dataset.map(tokenize_standard, remove_columns=eval_dataset.column_names)

# --- 5. Data Collator ---
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer, 
    mlm=False 
)

# --- 6. Calculate Steps ---
total_train_steps = math.ceil(len(train_dataset) / (BATCH_SIZE * GRAD_ACCUM)) * EPOCHS
warmup_steps = int(total_train_steps * WARMUP_RATIO)

print(f"Total training steps: {total_train_steps}")
print(f"Warmup steps: {warmup_steps}")

# --- 7. Custom Callback for Metrics ---
metrics = []
class LogCallback(TrainerCallback): 
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            if 'loss' in logs or 'eval_loss' in logs:
                metrics.append({
                    "epoch": logs.get("epoch"),
                    "step": state.global_step,
                    "train_loss": logs.get("loss"),
                    "eval_loss": logs.get("eval_loss"),
                    "grad_norm": logs.get("grad_norm"),
                    "learning_rate": logs.get("learning_rate")
                })

# --- 8. Training Arguments ---
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    num_train_epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    lr_scheduler_type=LR_SCHEDULER,
    warmup_steps=warmup_steps,
    weight_decay=WEIGHT_DECAY,
    logging_steps=5,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=1,
    bf16=False, 
    fp16=True,  
    optim="adafactor",
    report_to="none" 
)

# --- 9. Trainer ---
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
    callbacks=[LogCallback()]
)

# --- 10. Start Training ---
print(f"Starting standard language modeling training for {EXPERIMENT_ID}...")
trainer.train()

# --- 11. Save the Final Model ---
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)
print(f"Model saved to {output_dir}")

# --- 12. Save and Plot Metrics ---
stats_dir = os.path.join(output_dir, "training_stats")
os.makedirs(stats_dir, exist_ok=True)

run_summary = {
    "experiment_id": EXPERIMENT_ID,
    "output_dir": output_dir,
    "num_train_examples": len(train_dataset),
    "num_eval_examples": len(eval_dataset),
    "config": {
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "epochs": EPOCHS
    }
}

summary_file = os.path.join(stats_dir, "run_summary.json")
with open(summary_file, 'w') as f:
    json.dump(run_summary, f, indent=2)

# Plotting metrics
metrics_df = pd.DataFrame(metrics)
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

ax = axes[0, 0]
train_loss = metrics_df.dropna(subset=['train_loss'])
eval_loss = metrics_df.dropna(subset=['eval_loss'])
ax.plot(train_loss['epoch'], train_loss['train_loss'], label='Train Loss', color='#e74c3c', linewidth=2)
if not eval_loss.empty:
    ax.plot(eval_loss['epoch'], eval_loss['eval_loss'], label='Eval Loss', marker='o', markersize=8, color='#9b59b6', linewidth=2)
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.set_title('Training and Evaluation Loss')
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[0, 1]
grad_norm = metrics_df.dropna(subset=['grad_norm'])
ax.plot(grad_norm['epoch'], grad_norm['grad_norm'], marker='s', linewidth=2, markersize=5, color='#3498db')
ax.set_xlabel('Epoch')
ax.set_ylabel('Gradient Norm')
ax.set_title('Gradient Norm Over Epochs')
ax.grid(True, alpha=0.3)

ax = axes[1, 0]
ax.plot(metrics_df['epoch'], metrics_df['learning_rate'], marker='^', linewidth=2, markersize=5, color='#2ecc71')
ax.set_xlabel('Epoch')
ax.set_ylabel('Learning Rate')
ax.set_title('Learning Rate Schedule Over Epochs')
ax.grid(True, alpha=0.3)

ax = axes[1, 1]
ax.plot(metrics_df['epoch'], metrics_df['step'], marker='D', linewidth=2, markersize=5, color='#f39c12')
ax.set_xlabel('Epoch')
ax.set_ylabel('Global Step')
ax.set_title('Global Step Over Epochs')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plot_file = os.path.join(stats_dir, "training_metrics.jpg") 
plt.savefig(plot_file, dpi=300, bbox_inches='tight')

metrics_csv_file = os.path.join(stats_dir, "training_metrics.csv")
metrics_df.to_csv(metrics_csv_file, index=False)
print(f"Metrics saved to {stats_dir}")