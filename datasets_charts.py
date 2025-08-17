import matplotlib.pyplot as plt

# Data
techniques = ['Zero-Shot', 'Zero-Shot CoT', 'Few-Shot CoT']

# Accuracies per dataset
coinflip_acc = [52.27, 34.04, 37.88]       # Symbolic reasoning
gsm8k_acc = [38.65, 47.91, 31.64]          # Arithmetic reasoning
commonsenseqa_acc = [66.74, 63.98, 57.86]  # Commonsense reasoning

plt.rcParams.update({'font.size': 12})

def plot_dataset_chart(dataset_name, reasoning_type, accuracies, filename):
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(techniques, accuracies, color=['skyblue', 'lightgreen', 'salmon'], width=0.6)

    ax.set_ylabel('Accuracy (%)')
    ax.set_xlabel('Prompting Technique')
    ax.set_title(f'Accuracy on {dataset_name} ({reasoning_type})')
    ax.set_ylim(0, 100)

    # Add labels above bars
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

# Three charts with reasoning type in title
plot_dataset_chart("CoinFlip", "Symbolic Reasoning", coinflip_acc, "dataset_coinflip.png")
plot_dataset_chart("GSM8K", "Arithmetic Reasoning", gsm8k_acc, "dataset_gsm8k.png")
plot_dataset_chart("CommonsenseQA", "Commonsense Reasoning", commonsenseqa_acc, "dataset_commonsenseqa.png")

print("Charts saved: dataset_coinflip.png, dataset_gsm8k.png, dataset_commonsenseqa.png")
