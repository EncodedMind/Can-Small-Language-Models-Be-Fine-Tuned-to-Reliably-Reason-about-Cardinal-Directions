import json

# --- Configuration Switch ---
# Set to True for "Same" (COSIT vocab), False for "Diff" (Our vocab)
USE_SAME_VOCAB = False 

if USE_SAME_VOCAB:
    person_forms = ["I am", "You are", "He is", "She is", "We are", "They are"]
    locomotions = ["running", "walking", "cycling", "driving", "jogging", "riding", "perambulating", "hiking", "unicycling", "racing"]
    dataset_name = "same_T2T6_direct"
else:
    person_forms = ["Linda is", "Jeff is", "The robot is", "The rover is", "The dog is", "The avatar is"]
    locomotions = ["promenading", "sauntering", "traversing", "bounding", "sprinting", "crawling", "marching", "gliding", "skipping", "leaping"]
    dataset_name = "diff_T2T6_direct"

# 2. Grammar Map: { "Person form": ("pronoun", "turn_verb") }
grammar_map = {
    "I am": ("I", "turn"),
    "You are": ("you", "turn"),
    "He is": ("he", "turns"),
    "She is": ("she", "turns"),
    "We are": ("we", "turn"),
    "They are": ("they", "turn"),
    "Linda is": ("she", "turns"),
    "Jeff is": ("he", "turns"),
    "The robot is": ("it", "turns"),
    "The rover is": ("it", "turns"),
    "The dog is": ("it", "turns"),
    "The avatar is": ("it", "turns")
}

# 3. Templates defined with their type (T1 = Interior, T5 = Exterior)
templates = [
    ("border", "a blue square", "the blue square", "T1"), 
    ("border", "a red square", "the blue area", "T5"),
    ("border", "San Marino", "San Marino", "T1"),
    ("border", "San Marino", "Italy", "T5"),
    ("edge", "a ship", "the ship", "T1"),
    ("edge", "a ship", "the ocean", "T5"),
    ("edge", "a carpet", "the carpet", "T1"),
    ("edge", "a carpet", "the floor", "T5"),
    ("edge", "a pool", "the pool", "T1"),
    ("edge", "a pool", "the deck", "T5"),
    ("edge", "an oasis", "the oasis", "T1"),
    ("edge", "an oasis", "the sand", "T5"),
    ("coastline", "America", "America", "T1"),
    ("coastline", "America", "the ocean", "T5"),
    ("edge", "an ice-hole", "the ice-hole", "T1"),
    ("edge", "an iceberg", "the water", "T5")
]

directions = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]

def get_opposite(d):
    idx = directions.index(d)
    return directions[(idx + 4) % 8]

# 4. Generate the Dataset
questions_dataset = []
answers_dataset = []
counter = 1 

for noun, subj1, subj2, t_type in templates:
    for variation in [2, 6]: 
        for person in person_forms:
            for locomotion in locomotions:
                for dir2_idx, dir2 in enumerate(directions): 
                    
                    dir1 = directions[(dir2_idx + variation) % 8]
                    answer = get_opposite(dir2) if t_type == "T1" else dir2
                    
                    # --- BASE QUESTION (T1 / T5 style) ---
                    q_base = f"{person} {locomotion} {dir1} along the {dir2} {noun} of {subj1}. In which direction is {subj2}?"
                    questions_dataset.append({"id": counter, "question": q_base})
                    answers_dataset.append({"id": counter, "absoluteAnswer": answer})
                    counter += 1
                    
                    # --- TURN AROUND QUESTION (T2 / T6 style) ---
                    pronoun, turn_verb = grammar_map[person]
                    turn_clause = f" and then {turn_verb} around to head back in the direction {pronoun} came from,"
                    
                    q_turn = f"{person} {locomotion} {dir1} along the {dir2} {noun} of {subj1}{turn_clause} in which direction is {subj2}?"
                    questions_dataset.append({"id": counter, "question": q_turn})
                    answers_dataset.append({"id": counter, "absoluteAnswer": answer})
                    counter += 1

# 5. Export Files
with open(f"questions_{dataset_name}.jsonl", mode="w", encoding="utf-8") as q_file:
    for item in questions_dataset:
        q_file.write(f'{{"id":{item["id"]},"question":"{item["question"]}"}}\n')

with open(f"answers_{dataset_name}.jsonl", mode="w", encoding="utf-8") as a_file:
    for item in answers_dataset:
        a_file.write(f'{{"id":{item["id"]},"absoluteAnswer":"{item["absoluteAnswer"]}"}}\n')

print(f"Generated {len(questions_dataset)} pairs for {dataset_name}.")