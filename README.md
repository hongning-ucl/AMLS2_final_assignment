
Project: Fall Detection with Temporal Modeling

==================================================
1. Dataset Preparation
==================================================
The dataset is sourced from the UR Fall Detection Dataset (cam0 RGB). 
- Download Link: https://www.kaggle.com/datasets/waqarahmed21/fall-detection

Data Directory Setup:
To run the preprocessing and training scripts, please organize the downloaded data as follows:
1. Create a folder named 'raw' inside the 'data/' directory.
2. Place the unzipped dataset folder (e.g., 'UR_fall_detection_dataset_cam0_rgb') into 'data/raw/'.

The resulting structure should look like this:

AMLS_final_assignment/
├── data/
│   ├── raw/
│   │   └── UR_fall_detection_dataset_cam0_rgb/  <-- Place downloaded images here
│   └── processed/
│       ├── metadata.csv
│       └── metadata_refined.csv
├── src/
├── main.py
└── README.md

Annotation & Metadata:
Since the original dataset only provides episode-level labels (Fall / ADL), it lacks the frame-level precision required for deep temporal modeling.

To address this:
1. Metadata Generation:
   - Metadata is first extracted from the raw dataset.
   - Output: data/processed/metadata.csv

2. Manual Annotation:
   - Frame-level labels were manually added by the author to ensure precision.
   - Refined File: data/processed/metadata_refined.csv
   - Label Convention:
       1 = fall motion phase (the dynamic transition)
       0 = non-fall / daily activities

==================================================
2. Dataset Splitting & Clip Construction
==================================================
The dataset is manually partitioned into sub-groups to accommodate different 
temporal window sizes (N frames per clip).

- Script/Process: Manual splitting of metadata to generate experimental sets.
- Grouping Strategy:
    - Train & Validation: Used for model optimization.
    - Case Study: One "Fall" episode and one "ADL" episode are strictly 
      reserved (held-out) to evaluate real-world generalization.

- Output Structure:
    data/processed/exp_{N}/
        ├── train.csv
        ├── val.csv
        └── case_study.csv

==================================================
3. Model Training & Execution
==================================================
The project is designed for end-to-end execution. Running the main entry point 
will trigger the training and evaluation pipeline for all three architectures.

Command:
    python main.py

Architectures evaluated:
1. ResNet-18 Flatten (Baseline): 
   - Flattens N-frame clips into a single vector; lacks temporal logic.
2. CNN + LSTM: 
   - Captures sequential patterns using recurrent connections.
3. Temporal Transformer: 
   - Uses self-attention to model global temporal dependencies within clips.

==================================================
4. Outputs & Results
==================================================
Upon completion, the following results are generated:

- Models: Best weights for each architecture saved in outputs/models/.
- Plots: Loss and convergence curves (8, 16, 20 frames) in outputs/plots/.
- Analysis: Detailed CSV reports and Case Study visuals in outputs/case_study/.

==================================================
5. Environment Setup
==================================================
Ensure the environment is correctly configured for local or cluster usage:

# Local Environment (amls_fall)
conda env create -f environment.yml -n amls_fall

# Cluster Environment (amls_fall_gpu)
conda env create -f environment.yml -n amls_fall_gpu

# Activation
conda activate amls_fall_gpu

==================================================
6. Key Rationale
==================================================
- Manual Refinement: Overcomes the lack of frame-level data in UR Fall dataset.
- Episode-level Split: Prevents data leakage and ensures the model recognizes 
  new, unseen fall sequences.
- Case Study: Provides qualitative proof that temporal modeling (Transformer) 
  is more robust than static spatial analysis (Baseline).

==================================================
7. File Structure
==================================================

.
├── data/
│   └── raw/                 #70 episode
│   └── processed/          
│   │   ├── exp_8/           # Dataset split for Sequence Length = 8
│   │   │    ├──train
│   │   │    ├──val
│   │   │    └──case_study   # one fall episode+ one adl episode 
│   │   ├── exp_16/          # Dataset split for Sequence Length = 16
│   │   └── exp_20/          # Dataset split for Sequence Length = 20
│   └── metadata
│   └── metadata_refined 
├── src/
│   ├── model_cnn_lstm.py             # CNN-LSTM architecture
│   ├── model_resnet_flatten.py       # ResNet backbone with flatten head
│   ├── model_temporal_transformer.py # Transformer-based temporal model
│   ├── sliding_window_dataset.py     # Custom PyTorch Dataset for video clips
│   ├── train_cnn_lstm.py             # Training script for CNN-LSTM
│   ├── train_resnet_flatten.py       # Training script for ResNet
│   ├── train_temporal_transformer.py # Training script for Transformer
│   ├── dataset.py                    # Input
│   ├── data_preprocess.py            # Output metadata.csv（before adding manual label for frame）
│   ├── refine_dataset_clips.py       # Different length clips
│   ├── split_metadata.py              # Split to train, val and case study
│   ├── sliding_window_dataset.py     # PyTorch Data Loading
│   ├── plot.py                       # plot
│   ├── error_analysis.py             # Error analysis
│   └── case_study.py                 # Case study
├── outputs/
│   ├── models/                       # Saved .pt weight files
│   ├── logs/                         # Logs for print
│   ├── plots/                        # Loss curves and convergence visualizations
│   └── case_study_results/           # Detailed prediction logs (CSV) for analysis
├── main.py                           # Inference and evaluation entry point
└── README.md                         

