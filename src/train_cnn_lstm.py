from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from torchvision import transforms

from src.model_cnn_lstm import CNNLSTM
from src.sliding_window_dataset import SlidingWindowDataset


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0

    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)


def evaluate_clip_level(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            preds = torch.argmax(logits, dim=1)
            total_loss += loss.item() * x.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    return {
        "loss": total_loss / len(loader.dataset),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "accuracy": accuracy_score(all_labels, all_preds),
        "recall": recall_score(all_labels, all_preds, zero_division=0),
        "f1": f1_score(all_labels, all_preds, zero_division=0)
    }


# def evaluate_episode_level(model, loader, device, top_k=3):
#     model.eval()

#     episode_probs = defaultdict(list)
#     episode_labels = {}

#     with torch.no_grad():
#         for x, y, episode_ids in loader:
#             x = x.to(device)

#             logits = model(x)
#             probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

#             for ep, prob, label in zip(episode_ids, probs, y.numpy()):
#                 episode_probs[ep].append(float(prob))
#                 episode_labels[ep] = int(label)

#     y_true = []
#     y_pred = []

#     for ep, probs in episode_probs.items():
#         probs = sorted(probs, reverse=True)
#         k = min(top_k, len(probs))
#         score = sum(probs[:k]) / k

#         y_true.append(episode_labels[ep])
#         y_pred.append(int(score >= 0.5))

#     return {
#         "accuracy": accuracy_score(y_true, y_pred),
#         "precision": precision_score(y_true, y_pred, zero_division=0),
#         "recall": recall_score(y_true, y_pred, zero_division=0),
#         "f1": f1_score(y_true, y_pred, zero_division=0),
#     }


def plot_loss_curve(train_losses, val_losses, seq_len):
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(train_losses) + 1), train_losses, 'b-o', label='Train Loss')
    plt.plot(range(1, len(val_losses) + 1), val_losses, 'r-s', label='Val Loss')
    
    plt.title(f'Model Convergence (Window Size: {seq_len})')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 确保输出目录存在
    save_dir = Path("outputs/plots")
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 文件名区分长度，例如：loss_curve_len_8.png
    plt.savefig(save_dir / f"loss_curve_len_{seq_len}.png", dpi=200)
    plt.close() # 释放内存


def run_cnn_lstm(
    sequence_length,
    batch_size=4,
    epochs=5,
    lr=1e-3,
    hidden_dim=256
):
   # 1. 预处理配置[cite: 1]
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    #动态匹配文件夹
    data_dir = Path(f"data/processed/exp_{sequence_length}")

    train_path = data_dir / "train.csv"
    val_path = data_dir / "val.csv"

    if not train_path.exists():
        print(f"warning:cannot find {train_path},check split_metadata.py to ensure the file is generated correctly.")
        return

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    train_ds = SlidingWindowDataset(train_df, transform=train_transform)
    val_ds = SlidingWindowDataset(val_df, transform=train_transform)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    # 3. 模型与优化器
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNLSTM(hidden_dim=hidden_dim).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    train_losses = []
    val_losses = []
    # 4. 训练循环
    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        # 找到循环里的 print 部分，替换为这段
        metrics = evaluate_clip_level(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(metrics['loss'])

        print(f"\nEpoch {epoch + 1}/{epochs}")
        print(f"Train loss: {train_loss:.4f}")
        print(f"Val Loss  : {metrics['loss']:.4f}")
        print(f"Clip Acc  : {metrics['accuracy']:.4f}")
        print(f"Clip Prec : {metrics['precision']:.4f}")
        print(f"Clip Rec  : {metrics['recall']:.4f}")
        print(f"Clip F1   : {metrics['f1']:.4f}")
    
    # 训练完成后，调用绘图函数并传入当前长度[cite: 1]
    plot_loss_curve(train_losses, val_losses, sequence_length)
    
    model_save_path=f"outputs/models/cnn_lstm_exp_{sequence_length}.pt"
    Path("outputs/models").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_save_path)
    print(f"Model saved to {model_save_path}")

if __name__ == "__main__":
    # 定义你想对比的三个窗口长度
    test_lengths = [8, 16, 20]

    
    for sz in test_lengths:
        print(f"\n" + "="*60)
        print(f" >>> STARTING EXPERIMENT: SEQUENCE LENGTH = {sz} <<< ")
        print("="*60)
        
        # 动态调整 Batch Size 以防止显存溢出 (OOM)
        # 较长的序列（如 20）建议使用较小的 Batch
        bs = 4 if sz < 16 else 2 
        
        run_cnn_lstm(
            sequence_length=sz,
            epochs=10,
            batch_size=bs
        )