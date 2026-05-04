import pandas as pd
import os
import numpy as np

def split_metadata_for_size(size, base_dir="data/processed/"):
    # 1. 根据传入的 size 动态定位输入文件
    input_csv = os.path.join(base_dir, f"clips_metadata_{size}.csv")
    
    # 定义输出子目录，防止不同长度的文件互相覆盖
    # 例如：data/processed/size_8/train.csv
    output_dir = os.path.join(base_dir, f"exp_{size}")
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(input_csv):
        print(f"cannot find {input_csv}")
        return

    df = pd.read_csv(input_csv)
    
    # 2. 选出 Case Study 的 Episode ID (保持一致，方便对比)
    # 确保这些 ID 在原始视频中确实存在
    case_study_fall = "fall-01-cam0-rgb" 
    case_study_adl = "adl-05-cam0-rgb"   
    case_study_ids = [case_study_fall, case_study_adl]
    
    # 3. 提取 Case Study 数据
    case_study_df = df[df['episode_id'].isin(case_study_ids)]
    case_study_df.to_csv(os.path.join(output_dir, "case_study.csv"), index=False)
    
    # 4. 剔除 Case Study 视频
    remaining_df = df[~df['episode_id'].isin(case_study_ids)]
    
    # 5. 基于 unique episode_id 划分 Train/Val
    all_episodes = remaining_df['episode_id'].unique()
    
    np.random.seed(42) # 关键：固定种子确保 [8, 16, 20] 划分出的视频是一样的
    np.random.shuffle(all_episodes)
    
    train_count = int(len(all_episodes) * 0.8)
    train_ids = all_episodes[:train_count]
    val_ids = all_episodes[train_count:]
    
    # 6. 保存结果
    train_df = remaining_df[remaining_df['episode_id'].isin(train_ids)]
    val_df = remaining_df[remaining_df['episode_id'].isin(val_ids)]
    
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(output_dir, "val.csv"), index=False)
    
    print(f"--- Size {size} Split Done ---")
    print(f"Saved to: {output_dir}")
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Case Study: {len(case_study_df)}\n")

if __name__ == "__main__":
    # 为三个长度分别执行拆分
    for sz in [8, 16, 20]:
        split_metadata_for_size(sz)
