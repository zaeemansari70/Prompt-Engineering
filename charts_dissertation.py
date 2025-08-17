import matplotlib.pyplot as plt
import numpy as np

# Data
datasets = ['CoinFlip', 'GSM8K', 'CommonsenseQA']
accuracy_zero_shot = [52.27, 38.65, 66.74]    
accuracy_zero_shot_cot = [34.04, 47.91, 63.98]
accuracy_few_shot_cot = [37.88, 31.64, 57.86]

# X positions
x = np.arange(len(datasets))
width = 0.25  # Width of each bar

# Create plot
fig, ax = plt.subplots(figsize=(8, 5))
bars1 = ax.bar(x - width, accuracy_zero_shot, width, label='Zero-shot', color='skyblue')
bars2 = ax.bar(x, accuracy_zero_shot_cot, width, label='Zero-shot CoT', color='lightgreen')
bars3 = ax.bar(x + width, accuracy_few_shot_cot, width, label='Few-shot CoT', color='salmon')

# Labels and title
ax.set_ylabel('Accuracy (%)')
ax.set_xlabel('Dataset')
ax.set_title('Accuracy by Prompting Method and Dataset')
ax.set_xticks(x)
ax.set_xticklabels(datasets)
ax.legend()

# Show values on bars
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig("accuracy_chart.png", dpi=300)

