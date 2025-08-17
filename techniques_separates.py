import matplotlib.pyplot as plt

# Data
datasets = ['CoinFlip', 'GSM8K', 'CommonsenseQA']

# Accuracies for each technique
accuracy_zero_shot = [52.27, 38.65, 66.74]     
accuracy_zero_shot_cot = [34.04, 47.91, 63.98]
accuracy_few_shot_cot = [37.88, 31.64, 57.86]

# Common style settings
plt.rcParams.update({'font.size': 12})

def plot_chart(technique_name, accuracies, filename):
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(datasets, accuracies, color='skyblue', width=0.5)

    # Labels
    ax.set_ylabel('Accuracy (%)')
    ax.set_xlabel('Dataset')
    ax.set_title(f'{technique_name} Accuracy on Different Datasets')
    ax.set_ylim(0, 100)

    # Add value labels on top of bars
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

# Generate three charts
plot_chart("Zero-Shot", accuracy_zero_shot, "chart_zero_shot.png")
plot_chart("Zero-Shot CoT", accuracy_zero_shot_cot, "chart_zero_shot_cot.png")
plot_chart("Few-Shot CoT", accuracy_few_shot_cot, "chart_few_shot_cot.png")

print("Charts saved: chart_zero_shot.png, chart_zero_shot_cot.png, chart_few_shot_cot.png")
