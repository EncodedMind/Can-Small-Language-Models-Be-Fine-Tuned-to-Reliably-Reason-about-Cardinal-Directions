import torch
import matplotlib.pyplot as plt
import json
import os
import pandas as pd
import math
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)

# --- Parameters ---
EXPERIMENT_ID = "1"         # 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
LEARNING_RATE = 1e-5        # 1e-5, 3e-5, 5e-5
BATCH_SIZE = 2              # 2, 4, 1
GRAD_ACCUM = 4              # 4, 2, 8
EPOCHS = 5                  # 3, 5, 10
LR_SCHEDULER = "cosine"     # "linear", "cosine"
WEIGHT_DECAY = 0.1          # 0.05, 0.1, 0.2
WARMUP_RATIO = 0.15         # 0.1, 0.2 (increased for stability)
MAX_LENGTH = 192
SEED = 42

# --- Configuration ---
model_id = "google/gemma-3-1b-it"
output_dir = os.path.join("..", "models", f"gemma-{EXPERIMENT_ID}")
json_file = f"../Training data/{EXPERIMENT_ID}/train_{EXPERIMENT_ID}.json"

# --- 1. Load the Dataset ---
print(f"Loading dataset from {json_file}...")
dataset = load_dataset("json", data_files=json_file, split="train")

if "messages" not in dataset.column_names:
    raise ValueError(f"Expected a 'messages' column in {json_file}.")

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


def tokenize_chat_example(example):
    text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False
    )
    return tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
    )


dataset = dataset.map(
    tokenize_chat_example,
    remove_columns=dataset.column_names,
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

# Warmup ratio equivalent using explicit warmup_steps
steps_per_epoch = math.ceil(len(dataset) / (BATCH_SIZE * GRAD_ACCUM))
total_steps = steps_per_epoch * EPOCHS
warmup_steps = max(1, int(WARMUP_RATIO * total_steps))

# --- 3. Training Arguments ---
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=BATCH_SIZE,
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
    save_strategy="epoch",
    lr_scheduler_type=LR_SCHEDULER,
    warmup_steps=warmup_steps,
    weight_decay=WEIGHT_DECAY,
    gradient_checkpointing=True,
    save_total_limit=2,
    dataloader_pin_memory=False,
    seed=SEED,
    data_seed=SEED
)

# --- 4. The Trainer ---
trainer = Trainer(
    model=model,
    train_dataset=dataset,
    args=training_args,
    data_collator=data_collator,
)

# --- 5. Start Training ---
print("Starting training...")
trainer.train()

# --- 6. Save the Adapter ---
print(f"Saving model to {output_dir}...")
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)
print("Training run complete.")

# --- 7. Parse and Plot Training Metrics ---
print("\nGenerating training plots...")

stats_dir = os.path.join(output_dir, "Stats")
os.makedirs(stats_dir, exist_ok=True)

# Extract metrics from trainer's log history
log_history = trainer.state.log_history
metrics = {
    'epoch': [],
    'step': [],
    'train_loss': [],
    'grad_norm': [],
    'learning_rate': []
}

for log_entry in log_history:
    if 'epoch' in log_entry:
        metrics['epoch'].append(log_entry['epoch'])
        metrics['step'].append(log_entry.get('step', None))
        metrics['train_loss'].append(log_entry.get('loss', None))
        metrics['grad_norm'].append(log_entry.get('grad_norm', None))
        metrics['learning_rate'].append(log_entry.get('learning_rate', None))

# Create a figure with multiple subplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Training Metrics Over Time', fontsize=16, fontweight='bold')

# Plot 1: Loss over epochs
ax = axes[0, 0]
ax.plot(metrics['epoch'], metrics['train_loss'], marker='o', linewidth=2, markersize=5, color='#e74c3c')
ax.set_xlabel('Epoch')
ax.set_ylabel('Train Loss')
ax.set_title('Training Loss Over Epochs')
ax.grid(True, alpha=0.3)

# Plot 2: Gradient Norm over epochs
ax = axes[0, 1]
ax.plot(metrics['epoch'], metrics['grad_norm'], marker='s', linewidth=2, markersize=5, color='#3498db')
ax.set_xlabel('Epoch')
ax.set_ylabel('Gradient Norm')
ax.set_title('Gradient Norm Over Epochs')
ax.grid(True, alpha=0.3)

# Plot 3: Learning Rate over epochs
ax = axes[1, 0]
ax.plot(metrics['epoch'], metrics['learning_rate'], marker='^', linewidth=2, markersize=5, color='#2ecc71')
ax.set_xlabel('Epoch')
ax.set_ylabel('Learning Rate')
ax.set_title('Learning Rate Schedule Over Epochs')
ax.grid(True, alpha=0.3)

# Plot 4: Training step over epochs
ax = axes[1, 1]
ax.plot(metrics['epoch'], metrics['step'], marker='D', linewidth=2, markersize=5, color='#f39c12')
ax.set_xlabel('Epoch')
ax.set_ylabel('Global Step')
ax.set_title('Global Step Over Epochs')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plot_file = os.path.join(stats_dir, "training_metrics.png")
plt.savefig(plot_file, dpi=300, bbox_inches='tight')
print(f"Training plot saved to {plot_file}")

# Save metrics table for direct experiment comparison
metrics_df = pd.DataFrame(metrics)
metrics_csv_file = os.path.join(stats_dir, "training_metrics.csv")
metrics_df.to_csv(metrics_csv_file, index=False)
print(f"Metrics table saved to {metrics_csv_file}")

# Also save metrics as JSON for reference
metrics_file = os.path.join(stats_dir, "training_metrics.json")
with open(metrics_file, 'w') as f:
    json.dump(metrics, f, indent=2)
print(f"Metrics data saved to {metrics_file}")

summary_file = os.path.join(stats_dir, "run_summary.json")
summary = {
    "experiment_id": EXPERIMENT_ID,
    "output_dir": output_dir,
    "num_train_examples": len(dataset),
    "config": {
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "epochs": EPOCHS,
        "lr_scheduler": LR_SCHEDULER,
        "weight_decay": WEIGHT_DECAY,
        "warmup_ratio": WARMUP_RATIO,
        "warmup_steps": warmup_steps,
        "max_length": MAX_LENGTH,
        "seed": SEED,
    }
}
with open(summary_file, "w") as f:
    json.dump(summary, f, indent=2)
print(f"Run summary saved to {summary_file}")