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
    DataCollatorForSeq2Seq
)

# --- Parameters ---
EXPERIMENT_ID = "MVD_Ultimate_Diff_Semantic"
LEARNING_RATE = 1e-5        
BATCH_SIZE = 2              
GRAD_ACCUM = 4              
EPOCHS = 5                  
LR_SCHEDULER = "cosine"     
WEIGHT_DECAY = 0.1          
WARMUP_RATIO = 0.15         
MAX_LENGTH = 256
SEED = 42

# --- Configuration ---
model_id = "google/gemma-3-1b-it"
output_dir = os.path.join("..", "models", f"gemma-{EXPERIMENT_ID}")

# New Data Paths
QUESTIONS_FILE = "../Training data/MVD/questions_diff_ultimate_semantic.jsonl"
ANSWERS_FILE = "../Training data/MVD/answers_diff_ultimate_semantic.jsonl"

# --- 1. Load the Datasets ---
print("Loading and merging MVD datasets...")

system_prompt = (
    "You are a helpful assistant. I will give you a question about directions. "
    "The answer is either north, south, east, west, north-east, north-west, south-east or south-west. "
    "Please only reply with the answer. No yapping."
)

# Read Questions
q_dict = {}
with open(QUESTIONS_FILE, 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line.strip())
        q_dict[data['id']] = data['question']

# Read Answers
a_dict = {}
with open(ANSWERS_FILE, 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line.strip())
        a_dict[data['id']] = data['absoluteAnswer']

# Merge into the expected "messages" format
merged_data = []
for q_id, question_text in q_dict.items():
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question_text},
        {"role": "assistant", "content": a_dict[q_id]}
    ]
    merged_data.append({"messages": messages})

# Convert to HuggingFace Dataset
full_dataset = Dataset.from_pandas(pd.DataFrame(merged_data))

# 90/10 split to retain validation loss measurements.
split_dataset = full_dataset.train_test_split(test_size=0.1, seed=SEED)
train_dataset = split_dataset["train"]
val_dataset = split_dataset["test"]

print(f"Loaded {len(train_dataset)} training examples and {len(val_dataset)} validation examples.")

# --- 2. Load Model & Tokenizer ---
print(f"Loading {model_id}...")
tokenizer = AutoTokenizer.from_pretrained(model_id)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    dtype=torch.float32,
    attn_implementation="eager"
)

model.gradient_checkpointing_enable()
model.config.use_cache = False

# --- 3. Prompt Masking ---
def tokenize_and_mask(example):
    # 1. Isolate the prompt from the assistant's answer
    prompt_msgs = [msg for msg in example["messages"] if msg["role"] != "assistant"]
    ans_msg = [msg for msg in example["messages"] if msg["role"] == "assistant"][0]
    
    # 2. Format exact strings using the model's native chat template
    prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    completion_text = ans_msg["content"] + tokenizer.eos_token
    full_text = prompt_text + completion_text
    
    # 3. Tokenize the full string (this is what the model reads)
    tokenized = tokenizer(full_text, truncation=True, max_length=MAX_LENGTH)
    
    # 4. Tokenize only the prompt to find exactly where the answer begins
    prompt_tokenized = tokenizer(prompt_text, truncation=True, max_length=MAX_LENGTH)
    prompt_len = len(prompt_tokenized["input_ids"])
    
    # 5. Create a labels array and set all prompt tokens to -100
    labels = tokenized["input_ids"].copy()
    mask_len = min(prompt_len, len(labels))
    for i in range(mask_len):
        labels[i] = -100
        
    tokenized["labels"] = labels
    return tokenized

print("Applying manual prompt-masks to datasets...")
train_dataset = train_dataset.map(tokenize_and_mask, remove_columns=train_dataset.column_names)
val_dataset = val_dataset.map(tokenize_and_mask, remove_columns=val_dataset.column_names)

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    padding=True,
    return_tensors="pt"
)

steps_per_epoch = math.ceil(len(train_dataset) / (BATCH_SIZE * GRAD_ACCUM))
total_steps = steps_per_epoch * EPOCHS
warmup_steps = max(1, int(WARMUP_RATIO * total_steps))

# --- 4. Training Arguments ---
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    logging_steps=5,
    num_train_epochs=EPOCHS,
    fp16=True,
    bf16=False,
    max_grad_norm=1.0,
    logging_nan_inf_filter=False,
    optim="adafactor",
    report_to="none",
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    lr_scheduler_type=LR_SCHEDULER,
    warmup_steps=warmup_steps,
    weight_decay=WEIGHT_DECAY,
    gradient_checkpointing=True,
    save_total_limit=2,
    dataloader_pin_memory=False,
    seed=SEED,
    data_seed=SEED
)

# --- 5. The Standard Trainer ---
trainer = Trainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    args=training_args,
    data_collator=data_collator,
)

# --- 6. Start Training ---
print(f"Starting prompt-masked training for {EXPERIMENT_ID}...")
trainer.train()

# --- 7. Save the Model ---
print(f"Saving best model to {output_dir}...")
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)
print(f"Fine-tuning complete. Model saved to {output_dir}.")

# --- 8. Parse and Plot Training Metrics ---
print("\nGenerating training plots...")

stats_dir = os.path.join(output_dir, "Stats")
os.makedirs(stats_dir, exist_ok=True)

log_history = trainer.state.log_history
metrics = {
    'epoch': [],
    'step': [],
    'train_loss': [],
    'eval_loss': [],
    'grad_norm': [],
    'learning_rate': []
}

for log_entry in log_history:
    epoch = log_entry.get('epoch')
    if epoch not in metrics['epoch'] and epoch is not None:
        metrics['epoch'].append(epoch)
        metrics['step'].append(log_entry.get('step', None))
        metrics['train_loss'].append(None)
        metrics['eval_loss'].append(None)
        metrics['grad_norm'].append(None)
        metrics['learning_rate'].append(None)

    if epoch in metrics['epoch']:
        idx = metrics['epoch'].index(epoch)
        if 'loss' in log_entry:
            metrics['train_loss'][idx] = log_entry['loss']
            metrics['grad_norm'][idx] = log_entry.get('grad_norm', None)
            metrics['learning_rate'][idx] = log_entry.get('learning_rate', None)
        if 'eval_loss' in log_entry:
            metrics['eval_loss'][idx] = log_entry['eval_loss']

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(f'Training & Validation Metrics Over Time ({EXPERIMENT_ID})', fontsize=16, fontweight='bold')

# Main Loss Plot
ax = axes[0, 0]
ax.plot(metrics['epoch'], metrics['train_loss'], marker='o', linewidth=2, markersize=5, color='#e74c3c', label='Train Loss')
ax.plot(metrics['epoch'], metrics['eval_loss'], marker='x', linewidth=2, markersize=5, color='#8e44ad', linestyle='--', label='Validation Loss')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.set_title('Loss Curve')
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[0, 1]
ax.plot(metrics['epoch'], metrics['grad_norm'], marker='s', linewidth=2, markersize=5, color='#3498db')
ax.set_xlabel('Epoch')
ax.set_ylabel('Gradient Norm')
ax.set_title('Gradient Norm Over Epochs')
ax.grid(True, alpha=0.3)

ax = axes[1, 0]
ax.plot(metrics['epoch'], metrics['learning_rate'], marker='^', linewidth=2, markersize=5, color='#2ecc71')
ax.set_xlabel('Epoch')
ax.set_ylabel('Learning Rate')
ax.set_title('Learning Rate Schedule Over Epochs')
ax.grid(True, alpha=0.3)

ax = axes[1, 1]
ax.plot(metrics['epoch'], metrics['step'], marker='D', linewidth=2, markersize=5, color='#f39c12')
ax.set_xlabel('Epoch')
ax.set_ylabel('Global Step')
ax.set_title('Global Step Over Epochs')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plot_file = os.path.join(stats_dir, "training_metrics.png")
plt.savefig(plot_file, dpi=300, bbox_inches='tight')

metrics_df = pd.DataFrame(metrics)
metrics_csv_file = os.path.join(stats_dir, "training_metrics.csv")
metrics_df.to_csv(metrics_csv_file, index=False)

summary_file = os.path.join(stats_dir, "run_summary.json")
summary = {
    "experiment_id": EXPERIMENT_ID,
    "output_dir": output_dir,
    "num_train_examples": len(train_dataset),
    "num_eval_examples": len(val_dataset),
    "config": {
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "epochs": EPOCHS,
    }
}
with open(summary_file, "w") as f:
    json.dump(summary, f, indent=2)
print(f"Run complete. Outputs saved to {output_dir}.")