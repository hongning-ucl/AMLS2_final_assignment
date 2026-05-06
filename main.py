import os
import torch
import pandas as pd
from pathlib import Path
from src.train_cnn_lstm import run_cnn_lstm
from src.train_resnet_flatten import run_resnet_flatten_baseline
from src.train_temporal_transformer import run_temporal_transformer

def setup_env():
    dirs = ["outputs/models", "outputs/plots", "outputs/case_study", "data/processed"]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print(">>> ready for experiments.")

def main():
    setup_env()
    torch.manual_seed(42)
    # 定义实验配置：这里建议先跑 Sequence Length 20，因为效果最好
    SEQ_LEN = 20
    BATCH_SIZE = 4 # 20帧建议用小BS防止显存溢出，first_time 4，second_time 8，说明可能需要更小的学习率或者更多的训练轮数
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
    run_temporal_transformer(sequence_length=SEQ_LEN, batch_size=BATCH_SIZE, epochs=EPOCHS,lr=1e-4)

    print("\n>>> Done!see figure in outputs/ ")

if __name__ == "__main__":
    main()



