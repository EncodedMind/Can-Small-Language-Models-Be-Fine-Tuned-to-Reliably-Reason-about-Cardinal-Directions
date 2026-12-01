import json
import random
from datasets import load_dataset

print("Downloading the StepGame dataset from Hugging Face...")

dataset_train = load_dataset("ZhengyanShi/StepGame", split="train")
dataset_val = load_dataset("ZhengyanShi/StepGame", split="validation")

print(f"Successfully loaded {len(dataset_train)} training examples.")
print(f"Successfully loaded {len(dataset_val)} validation examples.")

output_train = "stepgame_train.json"
output_eval = "stepgame_eval.json"

system_prompt = (
    "You are a helpful assistant. I will give you a question about directions. "
    "The answer is either north, south, east, west, north-east, north-west, south-east or south-west. "
    "Please only reply with the answer. No yapping."
)

# Map StepGame relative labels to COSIT absolute cardinal directions
label_mapping = {
    "above": "north",
    "below": "south",
    "right": "east",
    "left": "west",
    "upper-right": "north-east",
    "upper-left": "north-west",
    "lower-right": "south-east",
    "lower-left": "south-west"
}

# Identify if a story uses cardinal directions
cardinal_keywords = ["north", "south", "east", "west"]

def process_dataset(dataset, dataset_name, output_path):
    formatted_data = []
    total_count = 0

    for data in dataset:
        total_count += 1

        # Filter by k_hop (Keep only 1 and 2)
        if data.get("k_hop") not in [1, 2]:
            continue

        # Filter by Cardinal Direction in Story
        story_text = " ".join(data["story"]).lower()
        if not any(keyword in story_text for keyword in cardinal_keywords):
            continue

        # Convert the Answer (Label)
        old_label = data.get("label")
        if old_label not in label_mapping:
            continue

        # Combine the story array into a single context paragraph
        question_text = data["question"]
        user_content = f"Context: {' '.join(data['story'])}\nQuestion: {question_text}"

        formatted_data.append({
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": label_mapping[old_label]}
            ]
        })

    random.seed(42)
    random.shuffle(formatted_data)

    with open(output_path, 'w', encoding='utf-8') as outfile:
        json.dump(formatted_data, outfile, indent=2)

    print(
        f"Processed {dataset_name}: kept {len(formatted_data)} "
        f"out of {total_count} examples -> {output_path}"
    )

print("Starting StepGame dataset processing.\n")

process_dataset(dataset_train, "training dataset", output_train)
process_dataset(dataset_val, "evaluation dataset", output_eval)

print("\nFiltering and ChatML formatting complete.")