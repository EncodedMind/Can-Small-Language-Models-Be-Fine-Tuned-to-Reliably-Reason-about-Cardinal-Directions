import json
import random

# --- Configuration Switch ---
# Set to True for "Same" (COSIT vocab), False for "Diff" (Our vocab)
USE_SAME_VOCAB = False 

if USE_SAME_VOCAB:
    person_forms = ["I am", "You are", "He is", "She is", "We are", "They are"]
    locomotions = ["running", "walking", "cycling", "driving", "jogging", "riding", "perambulating", "hiking", "unicycling", "racing"]
    dataset_name = "same_ultimate_semantic"
else:
    person_forms = ["Linda is", "Jeff is", "The robot is", "The rover is", "The dog is", "The avatar is"]
    locomotions = ["promenading", "sauntering", "traversing", "bounding", "sprinting", "crawling", "marching", "gliding", "skipping", "leaping"]
    dataset_name = "diff_ultimate_semantic"


# 2. Grammar Map for Semantic Variations
is_singular_third_person = {
    "I am": False,
    "You are": False,
    "He is": True,
    "She is": True,
    "We are": False,
    "They are": False,
    "Linda is": True,
    "Jeff is": True,
    "The robot is": True,
    "The rover is": True,
    "The dog is": True,
    "The avatar is": True
}

def get_semantic_clauses(is_third_person):
    if is_third_person:
        return [
            " and then makes a U-turn,",
            " and reverses direction,",
            " and pivots 180 degrees,",
            " and turns to face the opposite way,",
            " and decides to head backwards,"
        ]
    else:
        return [
            " and then make a U-turn,",
            " and reverse direction,",
            " and pivot 180 degrees,",
            " and turn to face the opposite way,",
            " and decide to head backwards,"
        ]

# --- T3 Semantic Variation Pools ---
path_modifiers = [
    "the midpoint of", "the center point of",
    "the halfway mark of", "the central section of", "the middle portion of"
]

landmarks = [
    "the fountain", "the statue", "the gazebo",
    "the pavilion", "the monument", "the playground", "the sculpture"
]

locators = [
    ", situated right at the center of",
    ", positioned in the exact middle of", ", erected dead-center within",
    ", located deep in the heart of", ", standing centrally inside"
]

# --- T4 Semantic Variation Pools ---
t4_features = ["street", "highway", "path", "avenue", "route", "track", "trail"]

t4_distractors = [
    "which stretches from [dir1] to [opposite_dir1]",
    "which extends from [dir1] to [opposite_dir1]",
    "which trends from [dir1] to [opposite_dir1]",
    "oriented along a [dir1]-[opposite_dir1] axis",
    "following a [dir1]-to-[opposite_dir1] alignment"
]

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
                    
                    # Target answer for the base and U-turn questions
                    answer = get_opposite(dir2) if t_type == "T1" else dir2
                    
                    # --- BASE QUESTION (T1 / T5 style) ---
                    q_base = f"{person} {locomotion} {dir1} along the {dir2} {noun} of {subj1}. In which direction is {subj2}?"
                    questions_dataset.append({"id": counter, "question": q_base})
                    answers_dataset.append({"id": counter, "absoluteAnswer": answer})
                    counter += 1
                    
                    # --- SEMANTIC VARIATION QUESTIONS (T2 / T6 style substitutes) ---
                    clauses = get_semantic_clauses(is_singular_third_person[person])
                    
                    for clause in clauses:
                        q_semantic = f"{person} {locomotion} {dir1} along the {dir2} {noun} of {subj1}{clause} in which direction is {subj2}?"
                        questions_dataset.append({"id": counter, "question": q_semantic})
                        answers_dataset.append({"id": counter, "absoluteAnswer": answer})
                        counter += 1

                    # --- T3 SYNTACTIC VARIATION QUESTION ---
                    path_mod = random.choice(path_modifiers)
                    landmark = random.choice(landmarks)
                    locator = random.choice(locators)
                    
                    q_t3 = f"{person} {locomotion} {dir1} along {path_mod} the {dir2} {noun} of {subj1}; in which direction is {landmark}{locator} {subj1}?"
                    ans_t3 = get_opposite(dir2)
                    
                    questions_dataset.append({"id": counter, "question": q_t3})
                    answers_dataset.append({"id": counter, "absoluteAnswer": ans_t3})
                    counter += 1
                    
                    # --- T4 SYNTACTIC VARIATION QUESTION ---
                    t4_feat = random.choice(t4_features)
                    t4_dist = random.choice(t4_distractors)
                    opp_dir1 = get_opposite(dir1)
                    
                    # Injecting the directions into the chosen distractor template
                    t4_dist_formatted = t4_dist.replace("[dir1]", dir1).replace("[opposite_dir1]", opp_dir1)
                    
                    # T4 explicitly focuses purely on the path itself, which makes it an interior (T1) logic task
                    q_t4 = f"{person} {locomotion} {dir1} along the {dir2} side of a {t4_feat} {t4_dist_formatted}. In which direction is the {t4_feat}?"
                    ans_t4 = get_opposite(dir2)

                    questions_dataset.append({"id": counter, "question": q_t4})
                    answers_dataset.append({"id": counter, "absoluteAnswer": ans_t4})
                    counter += 1

# 5. Export Files
with open(f"questions_{dataset_name}.jsonl", mode="w", encoding="utf-8") as q_file:
    for item in questions_dataset:
        q_file.write(f'{{"id":{item["id"]},"question":"{item["question"]}"}}\n')

with open(f"answers_{dataset_name}.jsonl", mode="w", encoding="utf-8") as a_file:
    for item in answers_dataset:
        a_file.write(f'{{"id":{item["id"]},"absoluteAnswer":"{item["absoluteAnswer"]}"}}\n')

print(f"Generated {len(questions_dataset)} pairs for {dataset_name}.")