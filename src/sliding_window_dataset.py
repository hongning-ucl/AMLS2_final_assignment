from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
import torch
from PIL import Image
import pandas as pd
from torch.utils.data import Dataset

class SlidingWindowDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # 将 CSV 中的路径字符串还原为列表
        img_paths = row['file_paths'].split(',')
        
        frames = []
        for p in img_paths:
            try:
                img = Image.open(p).convert('RGB')
                if self.transform:
                    img = self.transform(img)
                frames.append(img)
            except Exception as e:
                # 容错处理：如果图片损坏，用全黑张量代替
                frames.append(torch.zeros((3, 224, 224)))
                
        # 堆叠成 (20, 3, 224, 224)，DataLoader 会在此基础上增加 Batch 维度
        clip_tensor = torch.stack(frames) 
        label = torch.tensor(row['label'], dtype=torch.long)
        
        return clip_tensor, label,row['episode_id']