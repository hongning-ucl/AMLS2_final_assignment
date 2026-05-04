from pathlib import Path
import re
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


def parse_frame_id(path: Path) -> int:
    match = re.search(r"-(\d+)\.png$", path.name)
    return int(match.group(1)) if match else -1


def build_metadata(
    raw_dir="data/raw/UR_fall_detection_dataset_cam0_rgb",
    output_csv="data/processed/metadata.csv",
    test_size=0.2,
    seed=42,
):
    raw_dir = Path(raw_dir)
    rows = []

    for episode_dir in sorted(raw_dir.iterdir()):
        if not episode_dir.is_dir():
            continue

        episode_id = episode_dir.name
        if episode_id.startswith("fall"):
            label = 1
        elif episode_id.startswith("adl"):
            label = 0
        else:
            continue

        for img_path in sorted(episode_dir.glob("*.png")):
            rows.append({
                "image_path": str(img_path),
                "episode_id": episode_id,
                "frame_id": parse_frame_id(img_path),
                "label": label,
            })

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No PNG images found. Check raw_dir path.")

    episodes = df[["episode_id", "label"]].drop_duplicates()

    train_eps, val_eps = train_test_split(
        episodes,
        test_size=test_size,
        random_state=seed,
        stratify=episodes["label"],
    )

    df["split"] = df["episode_id"].apply(
        lambda x: "train" if x in set(train_eps["episode_id"]) else "val"
    )

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    return df


def save_class_distribution(df, output_path="outputs/plots/class_distribution.png"):
    counts = df[["episode_id", "label"]].drop_duplicates()["label"].value_counts().sort_index()
    labels = ["ADL / Non-fall", "Fall"]

    plt.figure(figsize=(6, 4))
    plt.bar(labels, [counts.get(0, 0), counts.get(1, 0)])
    plt.title("Class Distribution by Episode")
    plt.ylabel("Number of Episodes")
    plt.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()