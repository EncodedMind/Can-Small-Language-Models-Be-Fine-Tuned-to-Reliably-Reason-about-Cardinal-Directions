import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

experiments = ['1\n(All)', '2\n(T1)', '3\n(Mix)', '4\n(No T4)', '5\n(No Dir)', 
               '6\n(Loco)', '7\n(Form)', '8\n(Card)', '9\n(OOD Loco)', '10\n(OOD Form)', '11\n(Missing)']
x = np.arange(len(experiments))
width = 0.19

zero_shot  = [4.13, 7.35, 8.33, 1.98, 4.58, 7.04, 6.08, 6.94, 5.38, 7.40, 3.82]
few_shot   = [11.43, 3.75, 8.51, 2.71, 10.14, 8.96, 11.98, 5.73, 9.81, 2.60, 0.21]
many_shot  = [20.00, 12.79, 11.08, 4.69, 6.53, 18.09, 19.62, 21.44, 13.19, 9.79, 3.47]
fine_tuned = [100.0, 58.73, 61.01, 100.0, 93.89, 100.0, 100.0, 100.0, 100.0, 100.0, 33.33]

fig, ax = plt.subplots(figsize=(12, 5.5))

ax.bar(x - 1.5*width, zero_shot,  width, label='Zero-Shot',      color='#d73027', edgecolor='black', linewidth=0.4)
ax.bar(x - 0.5*width, few_shot,   width, label='Few-Shot (16)',  color='#fc8d59', edgecolor='black', linewidth=0.4)
ax.bar(x + 0.5*width, many_shot,  width, label='Many-Shot (400)',color='#fee090', edgecolor='black', linewidth=0.4)
ax.bar(x + 1.5*width, fine_tuned, width, label='Fine-Tuned',     color='#4575b4', edgecolor='black', linewidth=0.4)

ax.set_ylabel('Accuracy (%)', fontweight='bold')
ax.set_xlabel('Experiment Configuration', fontweight='bold')
ax.set_title('In-Context Learning vs. Structural Weight Updates (Fine-Tuning)', fontweight='bold', pad=28)
ax.set_xticks(x)
ax.set_xticklabels(experiments)
ax.set_ylim(0, 108)

ax.grid(True, axis='y', linestyle='--', alpha=0.7)
ax.grid(False, axis='x')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.11), ncol=4, frameon=False)

plt.tight_layout()
plt.savefig('icl_vs_ft.pdf', format='pdf', dpi=300, bbox_inches='tight')
plt.savefig('icl_vs_ft.png', format='png', dpi=300, bbox_inches='tight')