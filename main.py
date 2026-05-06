import os
import torch
import pandas as pd
from pathlib import Path


# 导入你那三个脚本里的核心运行函数
from src.train_cnn_lstm import run_cnn_lstm
from src.train_resnet_flatten import run_resnet_flatten_baseline
from src.train_temporal_transformer import run_temporal_transformer

def setup_env():
    """确保所有输出目录都已就绪"""
    dirs = ["outputs/models", "outputs/plots", "outputs/case_study", "data/processed"]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print(">>> ready for experiments.")

def main():
    setup_env()
    torch.manual_seed(42)
    # 定义实验配置：这里建议先跑 Sequence Length 20，因为效果最好
    SEQ_LEN = 20
    BATCH_SIZE = 4 # 20帧建议用小BS防止显存溢出，first_time 4，second_time 8，都没有看到0.76的F1，说明可能需要更小的学习率或者更多的训练轮数
    EPOCHS = 10    # 演示建议 10 轮，能看到明显的 F1 上升过程
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> using: {device}")

    # 1. 运行 ResNet Baseline (作为对照组)
    print("\n" + "="*40)
    print(f"STEP 1: ResNet Baseline (Len={SEQ_LEN})")
    print("="*40)
    run_resnet_flatten_baseline(sequence_length=SEQ_LEN, batch_size=BATCH_SIZE, epochs=EPOCHS,lr=1e-3)

    # 2. 运行 CNN-LSTM
    print("\n" + "="*40)
    print(f"STEP 2: CNN-LSTM (Len={SEQ_LEN})")
    print("="*40)
    run_cnn_lstm(sequence_length=SEQ_LEN, batch_size=BATCH_SIZE, epochs=EPOCHS,lr=1e-3)

    # 3. 运行 Temporal Transformer (最终方案)
    print("\n" + "="*40)
    print(f"STEP 3: temporal Transformer (Len={SEQ_LEN})")
    print("="*40)
    run_temporal_transformer(sequence_length=SEQ_LEN, batch_size=BATCH_SIZE, epochs=20,lr=1e-4)

    print("\n>>> Done！see figure in outputs/ ")

if __name__ == "__main__":
    main()



# import os
# import pandas as pd
# from src.data_preprocess import build_metadata, save_class_distribution
# from src.train_cnn import run_cnn_baseline
# from src.data_preprocess import build_metadata, save_class_distribution
# from src.train_resnet_flatten import run_resnet_flatten_baseline
# from src.train_cnn_lstm import run_cnn_lstm
# from src.train_temporal_transformer import run_temporal_transformer

# def evaluate_multiple_thresholds(model, loader, device, thresholds=[0.3, 0.5, 0.7, 0.8, 0.9]):
#     model.eval()
#     # 1. 先收集所有视频的原始得分（不进行 0/1 判断）
#     episode_probs = defaultdict(list)
#     episode_labels = {}

#     with torch.no_grad():
#         for x, y, ep_ids in loader:
#             x = x.to(device)
#             logits = model(x)
#             probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            
#             for i, ep_id in enumerate(ep_ids):
#                 episode_probs[ep_id].append(probs[i])
#                 # 记录该视频的真实标签（这里假设一个视频内标签一致，或者取第一个）
#                 if ep_id not in episode_labels:
#                     # 简化逻辑：如果是 adl 开头标 0，fall 开头标 1
#                     episode_labels[ep_id] = 1 if ep_id.startswith("fall") else 0

#     # 2. 针对每个阈值进行测试
#     results = {}
#     for thr in thresholds:
#         y_true = []
#         y_pred = []
        
#         for ep_id, probs in episode_probs.items():
#             probs = sorted(probs, reverse=True)
#             top_k = 3
#             k = min(top_k, len(probs))
#             # 计算 Top-K 平均分
#             avg_score = sum(probs[:k]) / k
            
#             y_true.append(episode_labels[ep_id])
#             y_pred.append(1 if avg_score >= thr else 0)
        
#         # 计算该阈值下的指标
#         results[thr] = {
#             "prec": precision_score(y_true, y_pred, zero_division=0),
#             "rec": recall_score(y_true, y_pred, zero_division=0),
#             "f1": f1_score(y_true, y_pred, zero_division=0)
#         }
#     return results

# def main():
#     # 1. 统一文件名（建议改掉括号，避免系统解析错误）
#     # 假设你已经把文件重命名为 metadata_refined.csv
#     metadata_path = "data/processed/metadata_refined.csv" 
    
#     if not os.path.exists(metadata_path):
#         print(f"警告: 找不到 {metadata_path}")
#         return
    
 
#         window_sizes = [8, 16, 24]
#         for sz in window_sizes:
#             # 保持 stride 比例一致，比如永远是窗口的 1/4
#             stride_val = sz // 4
#             print(f"Testing config: Sequence={sz}, Stride={s}")
#             print("Metadata loaded/generated.")
#             common_params = {
#                 "metadata_csv": metadata_path,
#                 "sequence_length": sz, 
#                 "stride": stride_val,           # 增大步长，加快三组实验的总时长
#                 "batch_size": 8 if sz < 24 else 4,       # 照顾 Transformer 的显存占用
#                 "epochs": 5,
#             }
        
#             # 1. 运行 Baseline
#             print("\n[1/3] Running ResNet + Flatten Baseline...")
#             run_resnet_flatten_baseline(**common_params, lr=1e-3)

#             # 2. 运行 LSTM 改进版
#             print("\n[2/3] Running CNN + LSTM...")
#             run_cnn_lstm(**common_params, lr=1e-3, hidden_dim=256)

#             # 3. 运行 Transformer 进阶版
#             print("\n[3/3] Running Temporal Transformer...")
#             # Transformer 通常需要更小的学习率
#             run_temporal_transformer(**common_params, lr=1e-4) 

#     print("\n所有实验已完成！请查看 outputs/ 目录下的图像和模型文件。")

# if __name__ == "__main__":
#     main()