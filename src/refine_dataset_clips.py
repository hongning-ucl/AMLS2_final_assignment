import pandas as pd
import os

def create_temporal_clips(input_csv="data/processed/metadata_refined.csv", 
                         output_csv="data/processed/clips_metadata.csv",
                         clip_size=20, threshold=8, stride=5):
    # 加载已精细标注 manual_label 的元数据
    df = pd.read_csv(input_csv)
    path_col="image_path"
    label_col="manual_label"
    new_data = []
    
    # 按视频文件夹分组处理，确保时序连续
    episodes = df.groupby('episode_id')
    
    for ep_id, group in episodes:
        group = group.sort_values('frame_id').reset_index(drop=True)
        n_frames = len(group)
        
        # 滑动窗口切片逻辑
        for start in range(0, n_frames - clip_size + 1, stride):
            end = start + clip_size
            clip = group.iloc[start:end]
            
            # 计算该片段内 manual_label 为 1 的数量
            fall_count = clip['manual_label'].sum()
            
            # 判定该 Clip 的最终标签：动作密度达标才算正样本
            final_label = 1 if fall_count >= threshold else 0
            
            # 记录该片段的所有图片路径（用于 Dataset 类读取）
            paths = ",".join(clip['image_path'].tolist())
            
            new_data.append({
                "clip_id": f"{ep_id}_s{start}",
                "episode_id": ep_id,
                "label": final_label,
                "file_paths": paths
            })
            
    new_df = pd.DataFrame(new_data)
    new_df.to_csv(output_csv, index=False)
    print(f"--- Generated: {output_csv} (Size: {clip_size}, Threshold: {threshold}) ---")
    print(f"totally clips: {len(new_df)}")
    print(f"distribution:\n{new_df['label'].value_counts()}\n")



if __name__ == "__main__":
    # 定义你想测试的配置组合
    # 格式：(长度, 跌倒判定门槛)
    # 门槛建议设为长度的 40%-50%，防止正样本太少
    configs = [
        (8, 3),   # 长度为 8，其中有 3 帧是跌倒动作就标记为 1
        (16, 6),  # 长度为 16，其中有 6 帧是跌倒动作就标记为 1
        (20, 8)   # 长度为 20，其中有 8 帧是跌倒动作就标记为 1
    ]
    
    for size, thresh in configs:
        create_temporal_clips(
            input_csv="data/processed/metadata_refined.csv",
            output_csv=f"data/processed/clips_metadata_{size}.csv", # 动态命名
            clip_size=size,
            threshold=thresh,
            stride=5 # 步长可以保持一致，也可以设为 size // 4
        )



