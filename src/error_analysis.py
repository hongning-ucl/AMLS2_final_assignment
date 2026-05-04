import torch
import pandas as pd
from model_temporal_transformer import TemporalTransformer
from sliding_window_dataset import SlidingWindowDataset
from torch.utils.data import DataLoader
from torchvision import transforms

def export_clean_excel(model_path, val_csv, output_file):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. 加载模型
    model = TemporalTransformer(sequence_length=20).to(device)
    # 关键：加载时必须使用 map_location
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 2. 严格对齐预处理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 3. 加载数据
    ds = SlidingWindowDataset(pd.read_csv(val_csv), transform=transform)
    loader = DataLoader(ds, batch_size=1, shuffle=False)

    results = []
    print("开始本地推理...")
    with torch.no_grad():
        for images, labels, ep_ids in loader:
            outputs = model(images.to(device))
            # 修复核心：必须用 softmax 且取 index 1
            probs = torch.softmax(outputs, dim=1)[:, 1].item()
            pred = 1 if probs >= 0.5 else 0
            
            results.append({
                'Episode': ep_ids[0],
                'True_Label': labels.item(),
                'Pred_Prob': probs,
                'Prediction': pred,
                'Status': 'Correct' if labels.item() == pred else 'Error'
            })

    # 4. 导出到 CSV
    df = pd.DataFrame(results)
    df.to_csv(output_file, index=False)
    print(f"成功导出分析文件：{output_file}")

if __name__ == "__main__":
    export_clean_excel(
        model_path="outputs/models/transformer_exp_20.pt", # 确认这个路径存在
        val_csv="data/processed/exp_20/val.csv",
        output_file="Error_Analysis_Report.csv"
    )