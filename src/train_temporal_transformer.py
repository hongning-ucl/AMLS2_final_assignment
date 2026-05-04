from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms 
from collections import defaultdict
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# 导入你的模型和数据集类
from src.model_temporal_transformer import TemporalTransformer
from src.sliding_window_dataset import SlidingWindowDataset

# --- 补全缺失的函数定义 ---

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
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = (probs >= 0.5).long()
            total_loss += loss.item() * x.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(all_labels, all_preds),
        "f1": f1_score(all_labels, all_preds, zero_division=0),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall": recall_score(all_labels, all_preds, zero_division=0)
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
#     y_true, y_pred = [], []
#     for ep, probs in episode_probs.items():
#         score = sum(sorted(probs, reverse=True)[:top_k]) / min(top_k, len(probs))
#         y_true.append(episode_labels[ep])
#         y_pred.append(int(score >= 0.5))
#     return {
#         "f1": f1_score(y_true, y_pred, zero_division=0),
#         "accuracy": accuracy_score(y_true, y_pred),
#         "precision": precision_score(y_true, y_pred, zero_division=0),
#         "recall": recall_score(y_true, y_pred, zero_division=0)
#     }
def plot_loss_curve(train_losses, val_losses, seq_len):
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(train_losses) + 1), train_losses, 'b-o', label='Train Loss')
    plt.plot(range(1, len(val_losses) + 1), val_losses, 'r-s', label='Val Loss')
    
    plt.title(f'Transformer Convergence (Window Size: {seq_len})')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    save_dir = Path("outputs/plots")
    save_dir.mkdir(parents=True, exist_ok=True)
    
    plt.savefig(save_dir / f"transformer_loss_curve_len_{seq_len}.png", dpi=200)
    plt.close()
# --- 主运行逻辑 ---

def run_temporal_transformer(
    sequence_length, 
    batch_size=2,
    epochs=5,
    lr=1e-4,
):
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 动态匹配文件夹
    data_dir = Path(f"data/processed/exp_{sequence_length}")
    train_path = data_dir / "train.csv"
    val_path = data_dir / "val.csv"

    if not train_path.exists():
        print(f"Warning: Cannot find {train_path}. Check split_dataset.py.")
        return

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    train_ds = SlidingWindowDataset(df=train_df, transform=train_transform)
    val_ds = SlidingWindowDataset(df=val_df, transform=train_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = TemporalTransformer(
        sequence_length=sequence_length,
        d_model=256, num_heads=4, num_layers=2, freeze_backbone=True, dropout=0.3
    ).to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        list(model.feature_proj.parameters()) + 
        list(model.transformer.parameters()) + 
        list(model.classifier.parameters()), 
        lr=lr
    )
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        metrics = evaluate_clip_level(model, val_loader, criterion, device)
        
        train_losses.append(train_loss)
        val_losses.append(metrics["loss"])
        # 找到循环里的 print 部分，替换为这段
        print(f"\nEpoch {epoch + 1}/{epochs}")
        print(f"Train loss: {train_loss:.4f}")
        print(f"Val Loss  : {metrics['loss']:.4f}")
        print(f"Clip Acc  : {metrics['accuracy']:.4f}")
        print(f"Clip Prec : {metrics['precision']:.4f}")
        print(f"Clip Rec  : {metrics['recall']:.4f}")
        print(f"Clip F1   : {metrics['f1']:.4f}")
    # 训练完成后绘图和保存
    plot_loss_curve(train_losses, val_losses, sequence_length)
    
    # 1. 自动生成带参数的文件名，防止覆盖
    analysis_name = f"analysis_results_bs{batch_size}_len{sequence_length}.csv"
    analysis_path = Path("outputs/case_study") / analysis_name
    analysis_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 2. 调用刚才修改好的分析函数
    save_final_analysis(model, val_loader, device, analysis_path)
    
    # 3. 保存模型权重 (原有的代码)
    model_save_path = f"outputs/models/transformer_exp_bs{batch_size}_{sequence_length}.pt"
    torch.save(model.state_dict(), model_save_path)


def save_final_analysis(model, val_loader, device, save_path):
    model.eval()
    results = []
    print(f"正在生成详细分析报告至: {save_path}")
    
    with torch.no_grad():
        for batch in val_loader:
            # SlidingWindowDataset 返回的是 (frames, label, episode_id)
            images, labels, episode_ids = batch
            images = images.to(device)
            
            outputs = model(images)
            # 关键改动：使用 softmax 获取两个类别的概率，并取索引为 1 的列（跌倒概率）
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            true_labels = labels.numpy()
            
            for i in range(len(probs)):
                results.append({
                    'episode_id': episode_ids[i],
                    'true_label': int(true_labels[i]),
                    'pred_prob': float(probs[i]),
                    'prediction': int(preds[i]),
                    'status': 'Correct' if int(true_labels[i]) == int(preds[i]) else 'Error'
                })
    
    pd.DataFrame(results).to_csv(save_path, index=False)
    print(f"分析完成，共记录 {len(results)} 条数据。")

  

if __name__ == "__main__":
    
   # 循环运行不同长度的实验
    # test_lengths = [8, 16, 20]
    # for sz in test_lengths:
    #     print(f"\n" + "="*60)
    #     print(f" >>> TRANSFORMER EXPERIMENT: SEQUENCE LENGTH = {sz} <<< ")
    #     print("="*60)
        
    #     # 序列越长，显存占用越高，手动调整 Batch Size
    #     bs = 4 if sz < 16 else 2 
        
    #     run_temporal_transformer(
    #         sequence_length=sz,
    #         batch_size=bs,
    #         epochs=10
    #     )
    # 定义你想实验的参数
    configs = [
        {"seq_len": 20, "bs": 2, "epochs": 10},
        {"seq_len": 20, "bs": 4, "epochs": 10}
    ]

    for cfg in configs:
        print(f"\n" + "="*40)
        print(f"开始实验: Sequence Length={cfg['seq_len']}, Batch Size={cfg['bs']}")
        print("="*40)
        
        # 调用主训练函数
        run_temporal_transformer(
            sequence_length=cfg['seq_len'],
            batch_size=cfg['bs'],
            epochs=cfg['epochs']
        )

