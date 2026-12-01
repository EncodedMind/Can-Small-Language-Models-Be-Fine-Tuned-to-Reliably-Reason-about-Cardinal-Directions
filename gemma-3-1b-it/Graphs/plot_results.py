import os
import json
import matplotlib.pyplot as plt
import numpy as np

# =========================
# 1. Configuration
# =========================
benchmarks_dir = "../Results/Benchmarks"
models = ["base", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "64_Comb"]
model_labels = ["Base", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "Compos. Table"]

# Metrics to extract
data = {
    "stepgame": [],
    "piqa": [],
    "arc_easy": [],
    "arc_challenge": [],
}

# =========================
# 2. Data Extraction
# =========================
print("Loading JSON data...")
for model in models:
    file_path = os.path.join(benchmarks_dir, f"{model}_merged.json")
    
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            j = json.load(f)
            results = j.get("results", {})
            
            # Extract scores (convert to percentages)
            data["stepgame"].append(results.get("stepgame", {}).get("acc,none", 0) * 100)
            data["piqa"].append(results.get("piqa", {}).get("acc,none", 0) * 100)
            data["arc_easy"].append(results.get("arc_easy", {}).get("acc,none", 0) * 100)
            data["arc_challenge"].append(results.get("arc_challenge", {}).get("acc,none", 0) * 100)
    else:
        print(f"[Warning] {file_path} not found. Appending 0.")
        for key in data:
            data[key].append(0)

# =========================
# 3. Graph 1: StepGame (Spatial Reasoning)
# =========================
plt.figure(figsize=(10, 6))
colors = ['#cccccc'] + ['#4a90e2']*11 + ['#e74c3c']  # Base=Grey, Ablations=Blue, 64_Comb=Red

bars = plt.bar(model_labels, data["stepgame"], color=colors, edgecolor='black')

# Add a dashed line for Random Chance (11.1%)
plt.axhline(y=11.1, color='black', linestyle='--', alpha=0.7, label="Random Chance (11.1%)")

plt.title("Multi-Hop Spatial Reasoning Accuracy (StepGame)", fontsize=14, fontweight='bold')
plt.ylabel("Accuracy (%)", fontsize=12)
plt.ylim(0, 25)
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.6)

# Annotate the values on top of the bars
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.3, f"{yval:.1f}%", ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig("stepgame_results.png", dpi=300)
plt.savefig("stepgame_results.pdf", format="pdf", bbox_inches="tight")
print("Saved stepgame_results.png.")

# =========================
# 4. Graph 2: General Intelligence Retention
# =========================
plt.figure(figsize=(12, 6))
x = np.arange(len(models))
width = 0.2

# Plot grouped bars
plt.bar(x - 1.5*width, data["piqa"], width, label='PIQA', color='#2ecc71')
plt.bar(x - 0.5*width, data["arc_easy"], width, label='ARC-Easy', color='#f39c12')
plt.bar(x + 0.5*width, data["arc_challenge"], width, label='ARC-Challenge', color='#9b59b6')

plt.title("General Intelligence Retention Across Ablation Models", fontsize=14, fontweight='bold')
plt.ylabel("Accuracy / Exact Match (%)", fontsize=12)
plt.xticks(x, model_labels, rotation=45)
plt.legend(loc='upper right')
plt.grid(axis='y', linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig("benchmark_retention.png", dpi=300)
plt.savefig("benchmark_retention.pdf", format="pdf", bbox_inches="tight")
print("Saved benchmark_retention.png.")

print("Graph generation complete.")