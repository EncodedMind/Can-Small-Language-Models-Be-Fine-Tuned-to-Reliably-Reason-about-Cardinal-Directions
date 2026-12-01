import os
import re
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ZS_DIR = os.path.join(BASE_DIR, "Zero-Shot") if os.path.isdir(os.path.join(BASE_DIR, "Zero-Shot")) else BASE_DIR

FILES = [
    ("1 (All)", "zero_shot_1.csv"),
    ("2 (T1)", "zero_shot_2.csv"),
    ("3 (Mix)", "zero_shot_3.csv"),
    ("4 (No T4)", "zero_shot_4.csv"),
    ("5 (No Dir)", "zero_shot_5.csv"),
    ("6 (Loco)", "zero_shot_6.csv"),
    ("7 (Form)", "zero_shot_7.csv"),
    ("8 (Card)", "zero_shot_8.csv"),
    ("9 (OOD Loco)", "zero_shot_9.csv"),
    ("10 (OOD Form)", "zero_shot_10.csv"),
    ("11 (Missing)", "zero_shot_11.csv"),
]

DIR_RE = re.compile(r"\b(?:north-east|north-west|south-east|south-west|north|south|east|west)\b")


def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of {candidates} found in columns: {list(df.columns)}")


correct_total_pcts = []
echo_total_pcts = []
echo_of_errors_pcts = []
first_of_errors_pcts = []

total_errors = 0
total_echo_errors = 0
total_first_errors = 0

for label, fname in FILES:
    path = os.path.join(ZS_DIR, fname)
    df = pd.read_csv(path)

    q_col = pick_col(df, ["question", "prompt", "input"])
    pred_col = pick_col(df, ["mapped_answer", "prediction", "model_answer", "raw_model_output"])
    gt_col = pick_col(df, ["ground_truth", "answer", "target"])

    if "correct" in df.columns:
        is_correct = df["correct"].astype(str).str.lower() == "true"
    else:
        is_correct = df[pred_col].astype(str).str.strip().str.lower() == df[gt_col].astype(str).str.strip().str.lower()

    errors = df[~is_correct]
    n_total = len(df)
    n_err = len(errors)

    n_echo = 0
    n_first = 0
    for _, row in errors.iterrows():
        prompt_dirs = DIR_RE.findall(str(row[q_col]).lower())
        pred = str(row[pred_col]).strip().lower()
        if pred in prompt_dirs:
            n_echo += 1
        if prompt_dirs and pred == prompt_dirs[0]:
            n_first += 1

    correct_total_pcts.append(round(((n_total - n_err) / n_total) * 100, 2))
    echo_total_pcts.append(round((n_echo / n_total) * 100, 2))
    echo_of_errors_pcts.append(round((n_echo / n_err) * 100, 2))
    first_of_errors_pcts.append(round((n_first / n_err) * 100, 2))

    total_errors += n_err
    total_echo_errors += n_echo
    total_first_errors += n_first

print("=== 1. FOR error_analysis.py (% OF TOTAL PREDICTIONS) ===")
print(f"correct         = np.array({correct_total_pcts})")
print(f"lexical_echoing = np.array({echo_total_pcts})\n")

print("=== 2. FOR SECTION 5.2 PROSE (% OF INCORRECT PREDICTIONS) ===")
for (label, _), e_pct, f_pct in zip(FILES, echo_of_errors_pcts, first_of_errors_pcts):
    print(f"{label:<14} | Echoing: {e_pct:6.2f}% | First-dir anchor: {f_pct:6.2f}%")

print("-" * 58)
print(f"Overall Lexical Echoing (% of all errors):   {total_echo_errors / total_errors * 100:.2f}% (range: {min(echo_of_errors_pcts):.2f}% - {max(echo_of_errors_pcts):.2f}%)")
print(f"Overall First-Dir Anchor (% of all errors):  {total_first_errors / total_errors * 100:.2f}% (range: {min(first_of_errors_pcts):.2f}% - {max(first_of_errors_pcts):.2f}%)")