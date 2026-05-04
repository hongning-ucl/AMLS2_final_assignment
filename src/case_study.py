import torch
import os
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image

# 导入你的类
from src.sliding_window_dataset import SlidingWindowDataset 
from src.model_temporal_transformer import TemporalTransformer
from src.model_cnn_lstm import CNNLSTM
from src.model_resnet_flatten import ResNetFlattenBaseline

def run_case_study(val_csv_path, device_id=4):
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    
    # 1. 模型配置 (根据你 find 出来的路径)
    model_configs = {
        "transformer": {"path": "outputs/models/transformer_exp_20.pt", "class": TemporalTransformer, "params": {"sequence_length": 20}},
        "lstm": {"path": "outputs/models/cnn_lstm_exp_20.pt", "class": CNNLSTM, "params": {}},
        "baseline": {"path": "outputs/models/resnet_flatten_exp_20.pt", "class": ResNetFlattenBaseline, "params": {"sequence_length": 20}}
    }

    models = {}
    for name, cfg in model_configs.items():
        m = cfg["class"](num_classes=2, **cfg["params"]).to(device)
        m.load_state_dict(torch.load(cfg["path"], map_location=device))
        m.eval()
        models[name] = m
    print("✅ 三个模型权重加载成功")

    # 2. 数据加载
    val_df = pd.read_csv(val_csv_path)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset = SlidingWindowDataset(val_df, transform=transform)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    results = []
    print("🚀 正在分析前 10 个样本并保存图片...")

    with torch.no_grad():
        for i, (images, labels, episode_id) in enumerate(loader):
            if i >= 10: break # 强制只跑 10 个，确保你能立刻看到文件
            
            images = images.to(device)
            true_idx = labels.item()
            true_label = "Fall" if true_idx == 1 else "ADL"

            # 提取概率
            row = {"Index": i, "Episode": episode_id[0], "True_Label": true_label}
            for name, m in models.items():
                prob = torch.softmax(m(images), dim=1)[0, 1].item()
                row[f"{name}_prob"] = round(prob, 4)
            
            results.append(row)

            # --- 强制存图 ---
            mid_frame = images[0, 10].cpu().clone()
            inv_norm = transforms.Normalize(
                mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
                std=[1/0.229, 1/0.224, 1/0.225]
            )
            img_pil = transforms.ToPILImage()(inv_norm(mid_frame).clamp(0, 1))
            img_pil.save(f"case_study_results/sample_{i}_{true_label}.png")
            print(f"Sample {i} saved. Transformer Prob: {row['transformer_prob']}")

    # 保存数据
    pd.DataFrame(results).to_csv("case_study_results/case_data.csv", index=False)
    print("✨ 全部完成！请查看 case_study_results 文件夹。")

if __name__ == "__main__":
    # 确保这个路径是你 find 出来的那个正确路径
    VAL_CSV = "data/processed/exp_20/val.csv" 
    run_case_study(VAL_CSV)