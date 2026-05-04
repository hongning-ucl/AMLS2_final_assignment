from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from torchvision import transforms 
from sklearn.metrics import precision_score, recall_score, f1_score


from src.model_resnet_flatten import ResNetFlattenBaseline
from src.sliding_window_dataset import SlidingWindowDataset

def save_final_analysis_resnet(model, val_loader, device, save_path):
    model.eval()
    results = []
    print(f"\n[Analysis] Generating ResNet detailed report: {save_path}")
    
    with torch.no_grad():
        # 假设 SlidingWindowDataset 返回 (images, labels, episode_ids)
        for batch in val_loader:
            images, labels, episode_ids = batch
            images = images.to(device)
            
            outputs = model(images)
            # ResNetFlatten 通常是 CrossEntropyLoss，使用 softmax 取索引 1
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
    
    # 转换为 DataFrame 并保存
    analysis_df = pd.DataFrame(results)
    analysis_df.to_csv(save_path, index=False)
    print(f"[Analysis] Done! Saved {len(results)} records.")


def run_resnet_flatten_baseline(
    sequence_length,
    batch_size=2,
    epochs=5,
    lr=1e-4,
):
    # 1. 预处理配置
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 2. 数据路径匹配
    data_dir = Path(f"data/processed/exp_{sequence_length}")
    train_path = data_dir / "train.csv"
    val_path = data_dir / "val.csv"

    if not train_path.exists():
        print(f"Warning: Cannot find {train_path}. Skipping.")
        return

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    # 3. 加载数据集
    train_ds = SlidingWindowDataset(df=train_df, transform=train_transform)
    val_ds = SlidingWindowDataset(df=val_df, transform=train_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 4. 初始化 ResNet Baseline
    model = ResNetFlattenBaseline(
        sequence_length=sequence_length,
        freeze_backbone=True,
    ).to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=lr)

    train_losses, val_losses = [], []

    # 5. 训练循环
    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        metrics = evaluate_clip_level(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(metrics["loss"])

        print(f"\nEpoch {epoch + 1}/{epochs}")
        print(f"Train loss: {train_loss:.4f} | Val loss: {metrics['loss']:.4f}")
        print(f"Clip F1: {metrics['f1']:.4f} | Acc: {metrics['accuracy']:.4f}")

    # 6. 绘制损失曲线
    plot_loss_curve(train_losses, val_losses, sequence_length)
    
    # 7. --- 核心修改：保存详细分析报告 ---
    analysis_dir = Path("outputs/case_study")
    analysis_dir.mkdir(parents=True, exist_ok=True)
    analysis_file = analysis_dir / f"resnet_analysis_bs{batch_size}_len{sequence_length}.csv"
    
    save_final_analysis_resnet(model, val_loader, device, analysis_file)
    
    # 8. 保存模型权重
    model_save_dir = Path("outputs/models")
    model_save_dir.mkdir(parents=True, exist_ok=True)
    model_save_path = model_save_dir / f"resnet_flatten_exp_bs{batch_size}_{sequence_length}.pt"
    torch.save(model.state_dict(), model_save_path)
    print(f"Model weight saved to {model_save_path}")



def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0

    for x, y, _ in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)


def evaluate_clip_level(model, loader, criterion, device):
    model.eval()

    losses = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = (probs >= 0.5).long()

            losses += loss.item() * x.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    return {
        "loss": losses / len(loader.dataset),
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall": recall_score(all_labels, all_preds, zero_division=0),
        "f1": f1_score(all_labels, all_preds, zero_division=0),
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

#             labels = y.numpy()

#             for ep, prob, label in zip(episode_ids, probs, labels):
#                 episode_probs[ep].append(float(prob))
#                 episode_labels[ep] = int(label)

#     y_true = []
#     y_pred = []

#     for ep, probs in episode_probs.items():
#         probs = sorted(probs, reverse=True)
#         k = min(top_k, len(probs))
#         episode_score = sum(probs[:k]) / k

#         y_true.append(episode_labels[ep])
#         y_pred.append(int(episode_score >= 0.5))

#     return {
#         "accuracy": accuracy_score(y_true, y_pred),
#         "precision": precision_score(y_true, y_pred, zero_division=0),
#         "recall": recall_score(y_true, y_pred, zero_division=0),
#         "f1": f1_score(y_true, y_pred, zero_division=0),
#     }


# def plot_loss(train_losses, val_losses, output_path):
#     Path(output_path).parent.mkdir(parents=True, exist_ok=True)

#     plt.figure(figsize=(6, 4))
#     plt.plot(train_losses, label="Train loss")
#     plt.plot(val_losses, label="Validation loss")
#     plt.xlabel("Epoch")
#     plt.ylabel("Loss")
#     plt.title("ResNet Flatten Baseline Loss")
#     plt.legend()
#     plt.tight_layout()
#     plt.savefig(output_path, dpi=200)
#     plt.close()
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
    plt.savefig(save_dir / f"renet_loss_curve_len_{seq_len}.png", dpi=200)
    plt.close() # 释放内存

# def run_resnet_flatten_baseline(
#     sequence_length,
#     batch_size=2,
#     epochs=5,
#     lr=1e-4,
# ):
#     # 1. 定义必要的图像预处理[cite: 1]
#     train_transform = transforms.Compose([
#         transforms.Resize((224, 224)),
#         transforms.ToTensor(),
#         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
#     ])

#     data_dir = Path(f"data/processed/exp_{sequence_length}")
#     train_path = data_dir / "train.csv"
#     val_path = data_dir / "val.csv"

#     if not train_path.exists():
#         print(f"Warning: Cannot find {train_path}. Check split_dataset.py.")
#         return

#     # 直接读取切分好的文件，不再使用 train_test_split[cite: 1, 2]
#     train_df = pd.read_csv(train_path)
#     val_df = pd.read_csv(val_path)

#     train_ds = SlidingWindowDataset(df=train_df, transform=train_transform)
#     val_ds = SlidingWindowDataset(df=val_df, transform=train_transform)

#     # 3. 后续初始化与训练逻辑
#     train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
#     val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
#     # 初始化模型[cite: 1]
#     model = ResNetFlattenBaseline(
#         sequence_length=sequence_length,
#         freeze_backbone=True,
#     ).to(device)

    
#     criterion = torch.nn.CrossEntropyLoss()
#     optimizer = torch.optim.Adam(model.classifier.parameters(), lr=lr)

#     train_losses = []
#     val_losses = []

#     for epoch in range(epochs):
#         train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
#         metrics = evaluate_clip_level(model, val_loader, criterion, device)

#         train_losses.append(train_loss)
#         val_losses.append(metrics["loss"])

#         print(f"\nEpoch {epoch + 1}/{epochs}")
#         print(f"Train loss: {train_loss:.4f}")
#         print(f"Val loss  : {metrics['loss']:.4f}")
#         print(f"Clip Prec : {metrics['precision']:.4f}")
#         print(f"Clip Rec  : {metrics['recall']:.4f}")
#         print(f"Clip Acc  : {metrics['accuracy']:.4f}")
#         print(f"Clip F1   : {metrics['f1']:.4f}")


#     # 限制只分析前 100 个样本，节省时间
#     max_samples = 100 
    
#     print("Starting analysis...")
#     with torch.no_grad():
#         for i, (images, labels, episode_id) in enumerate(loader):
#             if i >= max_samples: 
#                 break
                
#             if i % 10 == 0:
#                 print(f"Processing clip {i}...")

#             # ... 剩下的推理逻辑 ...acy']:.4f}")
#         print(f"Clip F1   : {metrics['f1']:.4f}")

#     plot_loss_curve(train_losses, val_losses, sequence_length)
    
#     model_save_path = f"outputs/models/resnet_flatten_exp_{sequence_length}.pt"
#     Path("outputs/models").mkdir(parents=True, exist_ok=True)
#     torch.save(model.state_dict(), model_save_path)
#     print(f"Model saved to {model_save_path}")
    
    # plot_loss(
    #     train_losses,
    #     val_losses,
    #     "outputs/plots/resnet_flatten_baseline_loss.png",
    # )

if __name__ == "__main__":
    # 定义实验配置
    # 本地测试建议：sz 取 20，epochs 取 1
    # 集群正式跑： sz 取 [8, 16, 20]，epochs 取 10
    test_configs = [
        {"sz": 20, "bs": 2, "epochs": 10},  # 你之前效果最好的配置
    ]

    for cfg in test_configs:
        print(f"\n" + "="*60)
        print(f" >>> RESNET EXPERIMENT: SEQ_LEN = {cfg['sz']}, BS = {cfg['bs']} <<< ")
        print("="*60)
        
        run_resnet_flatten_baseline(
            sequence_length=cfg['sz'],
            batch_size=cfg['bs'],
            epochs=cfg['epochs'],
            lr=1e-4
        )

    

# if __name__ == "__main__":
#     # 定义对比的窗口长度
#     test_lengths = [8, 16, 20]

#     for sz in test_lengths:
#         print(f"\n" + "="*60)
#         print(f" >>> RESNET EXPERIMENT: SEQUENCE LENGTH = {sz} <<< ")
#         print("="*60)
        
#         # 较长序列减小 Batch Size 防止显存溢出
#         bs = 4 if sz < 16 else 2 
        
#         run_resnet_flatten_baseline(
#             sequence_length=sz,
#             batch_size=bs,
#             epochs=10,
#             lr=1e-4
#         )