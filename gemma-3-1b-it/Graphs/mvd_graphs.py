import matplotlib.pyplot as plt
import numpy as np

# Set global plot style
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 12,
    'axes.grid': True,
    'grid.alpha': 0.5,
    'grid.linestyle': '--',
    'axes.edgecolor': 'black',
    'axes.linewidth': 1.2,
    'legend.frameon': True,
    'legend.edgecolor': 'black'
})

def generate_prompt_consistency_graph():
    """
    Generates a grouped bar chart comparing Phase 0, 1, and 2.
    """
    # Data from Phase experiments
    labels = ['Phase 0\n(Eval Prompt Only)', 'Phase 1\n(No Prompts)', 'Phase 2\n(Training & Eval Prompts)']
    
    same_standard = [0.00, 83.33, 78.04]
    same_sft = [65.62, 83.16, 82.38]
    diff_sft = [33.56, 63.25, 81.16]

    x = np.arange(len(labels))
    width = 0.25  # Width of the bars

    fig, ax = plt.subplots(figsize=(10, 6))

    # Create bars with distinct, professional colors matching the updated academic nomenclature
    rects1 = ax.bar(x - width, same_standard, width, label='MVD-ID (Standard)', color='#e74c3c', edgecolor='black')
    rects2 = ax.bar(x, same_sft, width, label='MVD-ID (Masked)', color='#3498db', edgecolor='black')
    rects3 = ax.bar(x + width, diff_sft, width, label='MVD-OOD (Masked)', color='#2ecc71', edgecolor='black')

    # Add labels, title, and formatting
    ax.set_ylabel('Overall Dataset Accuracy (%)', fontweight='bold')
    ax.set_title('Prompt Consistency Ablation across Optimization Regimens', fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight='bold')
    ax.set_ylim(0, 110)
    ax.legend(loc='upper left')

    # Add numeric labels on top of each bar
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, rotation=0)

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    plt.tight_layout()
    
    # Save formats
    plt.savefig('prompt_consistency.png', dpi=300, format='png', bbox_inches='tight')
    plt.savefig('prompt_consistency.pdf', format='pdf', bbox_inches='tight')
    print("Saved 'prompt_consistency' graph")
    plt.close()

def generate_mvd_progression_graph():
    """
    Generates a step-up line chart showing the accuracy progression to 100%.
    """
    # Data for the progression
    stages = [
        'Base Model\n(Zero-Shot)', 
        'Phase 2\n(Base MVD)', 
        '+ T2/T6\nSemantic Patch', 
        '+ T3\nRandom Sampling', 
        'Ultimate MVD\n(+ T4 Patch)'
    ]
    accuracies = [4.38, 81.16, 83.33, 99.91, 100.00]

    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot the line with markers
    ax.plot(stages, accuracies, marker='o', markersize=10, linestyle='-', linewidth=3, 
            color='#2c3e50', markerfacecolor='#e67e22', markeredgecolor='black', markeredgewidth=1.5)

    # Fill the area under the curve for a polished look
    ax.fill_between(stages, accuracies, color='#34495e', alpha=0.1)

    # Formatting
    ax.set_ylabel('Overall Dataset Accuracy (%)', fontweight='bold')
    ax.set_title('MVD Syntactic Patch Progression', fontweight='bold', pad=15)
    ax.set_ylim(0, 115)
    
    # Customize grid
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)

    # Add data labels next to the markers
    for i, txt in enumerate(accuracies):
        # Slightly adjust label positions for the top clusters so they don't overlap
        y_offset = 12 if i >= 3 else 10
        ax.annotate(f'{txt:.2f}%', (stages[i], accuracies[i]), 
                    textcoords="offset points", xytext=(0, y_offset), 
                    ha='center', fontweight='bold', fontsize=11,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9))

    plt.tight_layout()
    
    # Save formats
    plt.savefig('mvd_progression.png', dpi=300, format='png', bbox_inches='tight')
    plt.savefig('mvd_progression.pdf', format='pdf', bbox_inches='tight')
    print("Saved 'mvd_progression' graph")
    plt.close()

if __name__ == "__main__":
    print("Generating graphs...")
    generate_prompt_consistency_graph()
    generate_mvd_progression_graph()
    print("Graph generation complete.")