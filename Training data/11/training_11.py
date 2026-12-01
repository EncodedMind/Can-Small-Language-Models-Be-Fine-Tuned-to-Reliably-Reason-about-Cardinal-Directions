import json
import os
import pandas as pd
import re

# --- Configuration ---
EXPERIMENT_ID = "11"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
questions_file = os.path.join(SCRIPT_DIR, "..", "..", "COSIT benchmark", "questions.jsonl")
answers_file = os.path.join(SCRIPT_DIR, "..", "..", "COSIT benchmark", "answers.jsonl")

# Output paths dynamically generated
output_dir = SCRIPT_DIR
train_file = os.path.join(output_dir, f"train_{EXPERIMENT_ID}.json")
eval_file = os.path.join(output_dir, f"evaluate_{EXPERIMENT_ID}.json")

system_prompt = (
    "You are a helpful assistant. I will give you a question about directions. "
    "The answer is either north, south, east, west, north-east, north-west, south-east or south-west. "
    "Please only reply with the answer. No yapping."
)

# The 8 base directions (Ordered longest to shortest for safe regex matching)
DIRECTIONS = [
    "north-east", "north-west", "south-east", "south-west",
    "north", "south", "east", "west" 
]

# The directions we are hiding from the training data
EXCLUDED_DIRECTIONS = ["north-east", "south-west"]

def load_jsonl(path):
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]

def format_chatml(dataframe):
    formatted_data = []
    for _, row in dataframe.iterrows():
        entry = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": row['question']},
                {"role": "assistant", "content": row['ground_truth']}
            ]
        }
        formatted_data.append(entry)
    return formatted_data

# 1. Load Data
print("Loading JSONL files...")
qs = load_jsonl(questions_file)
ans = load_jsonl(answers_file)

# 2. Convert to Pandas & Merge
df_q = pd.DataFrame(qs)
df_a = pd.DataFrame(ans)

# Find the answer column and rename it
answer_col = [c for c in df_a.columns if c != "id"][0]
df_a = df_a.rename(columns={answer_col: "ground_truth"})

df = pd.merge(df_q, df_a, on="id")

# 3. Categorize each question based on Direction 1 (Direction of movement)
print("Categorizing questions into movement direction buckets...")
def get_movement_direction(text):
    text_lower = text.lower()
    for direction in DIRECTIONS:
        # \s+ handles any amount of whitespace between the direction and 'along'
        if re.search(rf'\b{direction}\s+along\b', text_lower):
            return direction
    return "unknown"

df['movement_direction'] = df['question'].apply(get_movement_direction)

# Check to make sure no questions missed a bucket
unknown_count = len(df[df['movement_direction'] == 'unknown'])
if unknown_count > 0:
    print(f"Warning: Found {unknown_count} questions without a recognized movement direction.")

# 4. Filter out the excluded directions for evaluation
print(f"Splitting data for Experiment {EXPERIMENT_ID} (Holding out {EXCLUDED_DIRECTIONS})...")

# Create a mask for the excluded input directions
eval_mask = df['movement_direction'].isin(EXCLUDED_DIRECTIONS)

# Apply the masks
df_eval = df[eval_mask].copy()       # ONLY 'north-east' and 'south-west' movement
df_train = df[~eval_mask].copy()     # The other 6 movement directions

print(f" -> Found {len(df_train)} training samples.")
print(f" -> Found {len(df_eval)} evaluation samples.")

# Report the distribution after splitting the data.
print("\n--- Evaluation Set Input Direction Counts ---")
print(df_eval['movement_direction'].value_counts())

# 5. Format the datasets
train_formatted = format_chatml(df_train)
eval_formatted = format_chatml(df_eval)

# 6. Create Directory and Save
os.makedirs(output_dir, exist_ok=True)

print(f"\nSaving datasets to {output_dir}.")
with open(train_file, 'w', encoding='utf-8') as f:
    json.dump(train_formatted, f, indent=2)

with open(eval_file, 'w', encoding='utf-8') as f:
    json.dump(eval_formatted, f, indent=2)

print(f"Dataset generation complete for experiment {EXPERIMENT_ID}.")