import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 创建目录（防止路径不存在）
os.makedirs("outputs/plots", exist_ok=True)

# =======================
# 图1：类别分布
# =======================
df = pd.read_csv("data/processed/clips_metadata.csv")

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x='label')
plt.title('Distribution of Fall vs. Non-Fall Samples (Clip-level)')
plt.xlabel('Class (0: Non-Fall, 1: Fall)')
plt.ylabel('Number of Samples')

plt.savefig("outputs/plots/class_distribution.png", dpi=300, bbox_inches='tight')
plt.show()
plt.close()

# 打印比例
counts = df['label'].value_counts()
print(f"Non-Fall samples: {counts[0]}")
print(f"Fall samples: {counts[1]}")
print(f"Ratio (Non-Fall/Fall): {counts[0]/counts[1]:.2f}")

# =======================
# 图2：训练稳定性
# =======================
epochs = range(1, 11)
resnet_e3 = [0.4324, 0.6122, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
resnet_e4 = [0.8065, 0.7018, 0.6538, 0.6786, 0.2941, 0.2424, 0.0, 0.0, 0.0, 0.0]

plt.figure(figsize=(8, 5))
plt.plot(epochs, resnet_e3, 'ro--', label='ResNet (LR=1e-3) - Collapse')
plt.plot(epochs, resnet_e4, 'rs-', label='ResNet (LR=1e-4) - Improved')

plt.title('Stability Analysis: ResNet-18 Flatten (N=20)', fontsize=12)
plt.xlabel('Epoch', fontsize=10)
plt.ylabel('Validation F1-Score', fontsize=10)

plt.annotate('Catastrophic Failure', xy=(3, 0), xytext=(4, 0.2),
             arrowprops=dict(facecolor='black', shrink=0.05))

plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()

plt.savefig("outputs/plots/stability_analysis.png", dpi=300, bbox_inches='tight')
plt.show()
plt.close()

# =======================
# 图3：Sequence Length 对比
# =======================
lengths = ['N=8', 'N=16', 'N=20']
cnn_lstm = [0.7191, 0.7253, 0.7209]
transformer = [0.7111, 0.7129, 0.7640]
resnet = [0.6279, 0.7170, 0.6813]

plt.figure(figsize=(8, 5))
plt.plot(lengths, cnn_lstm, marker='o', linewidth=2, label='CNN-LSTM')
plt.plot(lengths, transformer, marker='s', linewidth=2, label='Transformer (ViT)')
plt.plot(lengths, resnet, marker='x', linestyle=':', label='ResNet Baseline')

plt.title('Performance vs. Sequence Length (N)', fontsize=12)
plt.xlabel('Sequence Length', fontsize=10)
plt.ylabel('Peak F1-Score', fontsize=10)
plt.ylim(0.5, 0.85)

plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend()

plt.savefig("outputs/plots/sequence_length_analysis.png", dpi=300, bbox_inches='tight')
plt.show()
plt.close()

