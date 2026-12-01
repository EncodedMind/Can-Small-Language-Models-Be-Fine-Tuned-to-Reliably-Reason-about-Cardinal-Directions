import matplotlib.pyplot as plt
import seaborn as sns

# Set professional academic style
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

# Data from Table 2
models = [
    'Our SLM (Gemma-1B) [Fine-Tuned]',
    'OpenAI o1 [Zero-Shot LRM]',
    'DeepSeek-Reasoner [Zero-Shot LRM]',
    'GPT-4.5-Preview [Zero-Shot]',
    'Claude 3.5 Sonnet [Zero-Shot]',
    'GPT-3.5-Turbo 175B [Zero-Shot]',
    'Mistral-Small 24B [Zero-Shot]'
]
accuracies = [100.0, 92.0, 84.0, 83.0, 74.0, 59.5, 41.0]

# Highlight our model in a strong blue, and LLMs in a neutral gray
colors = ['#4575b4'] + ['#b8b8b8'] * 6

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(models, accuracies, color=colors, edgecolor='black', linewidth=0.8)

# Invert Y-axis so the 100% winner is at the very top
ax.invert_yaxis()  

ax.set_xlabel('Accuracy (%)', fontweight='bold')
ax.set_title('Spatial Reasoning Performance: SLM vs. Massive LLMs', fontweight='bold', pad=15)

# Set X-limit to 110 so the 100% text label fits comfortably inside the graph
ax.set_xlim(0, 110)

# Add text labels at the end of each bar
for i, bar in enumerate(bars):
    width = bar.get_width()
    font_weight = 'bold' if i == 0 else 'normal'
    ax.text(width + 1.5, bar.get_y() + bar.get_height()/2, f'{width:.1f}%', 
            va='center', ha='left', fontsize=11, fontweight=font_weight)

plt.tight_layout()
plt.savefig('llm_comparison.png', dpi=300, bbox_inches='tight')
plt.savefig('llm_comparison.pdf', dpi=300, bbox_inches='tight')
print("Graphs saved as llm_comparison.png and llm_comparison.pdf")