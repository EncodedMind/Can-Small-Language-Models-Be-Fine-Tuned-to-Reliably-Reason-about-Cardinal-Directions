import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Set professional academic style
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

# X-axis labels (The 11 Experiments)
experiments = ['1\n(All)', '2\n(T1)', '3\n(Mix)', '4\n(No T4)', '5\n(No Dir)', 
               '6\n(Loco)', '7\n(Form)', '8\n(Card)', '9\n(OOD Loco)', '10\n(OOD Form)', '11\n(Missing)']
x = np.arange(len(experiments))

# 1. ACTUAL DATA: Correct Predictions (From Table 3 Zero-Shot)
correct = np.array([4.13, 7.35, 8.33, 1.98, 4.58, 7.04, 6.08, 6.94, 5.38, 7.40, 3.82])

lexical_echoing = np.array([80.4, 63.69, 61.46, 95.94, 86.81, 62.96, 63.54, 63.63, 68.4, 73.75, 52.36])

# 3. CALCULATED DATA: "Other Errors" is simply whatever is left over from 100%
other_errors = 100.0 - (correct + lexical_echoing)

fig, ax = plt.subplots(figsize=(12, 6))

# Plot the stacked bars
# Bottom layer: Correct (Blue)
ax.bar(x, correct, label='Correct Prediction', color='#4575b4', edgecolor='black', linewidth=0.5)

# Middle layer: Lexical Echoing (Red - drawing attention to the massive failure mode)
ax.bar(x, lexical_echoing, bottom=correct, label='Error: Lexical Echoing', color='#d73027', edgecolor='black', linewidth=0.5)

# Top layer: Other Errors (Orange)
ax.bar(x, other_errors, bottom=correct + lexical_echoing, label='Error: Other / Random', color='#fdae61', edgecolor='black', linewidth=0.5)

ax.set_ylabel('Percentage of Total Predictions (%)', fontweight='bold')
ax.set_xlabel('Experiment Configuration (Zero-Shot Paradigm)', fontweight='bold')
ax.set_title('Error Analysis: The Dominance of Lexical Entanglement', fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(experiments)
ax.set_ylim(0, 100)

# Add a subtle grid and legend
ax.grid(axis='y', linestyle='--', alpha=0.7)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False)

plt.tight_layout()
plt.savefig('error_analysis.pdf', format='pdf', dpi=300, bbox_inches='tight')
plt.savefig('error_analysis.png', format='png', dpi=300, bbox_inches='tight')
print("Error analysis graph generated.")