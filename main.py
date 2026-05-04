import os
import sys
from config import PROCESSED_DATA_DIR, MODEL_SAVE_DIR, ACTION_NAMES, ACTION_NAMES_CN


def print_banner():
    print("=" * 70)
    print("  基于单目RGB视频的轻量级人体姿态估计与行为识别系统")
    print("  Lightweight Monocular RGB Pose Estimation & Action Recognition")
    print("=" * 70)
    print()
    print("  系统架构 / System Architecture:")
    print("  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐")
    print("  │  RGB Camera  │→ │ Pose Estimate│→ │   Tracker    │→ │   Action     │")
    print("  │   (Input)    │  │  (MediaPipe) │  │ (DeepSORT)   │  │  (BiLSTM)    │")
    print("  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘")
    print()


def print_menu():
    print("\n请选择操作 / Select Operation:")
    print("  [1] 数据集处理 - 提取关键点 (Process datasets - Extract keypoints)")
    print("  [2] 模型训练 - 训练行为识别模型 (Train action recognition model)")
    print("  [3] 实时系统 - 摄像头实时检测 (Real-time webcam detection)")
    print("  [4] 视频分析 - 分析视频文件 (Analyze video file)")
    print("  [5] 图片序列分析 - 分析图片文件夹 (Analyze image folder)")
    print("  [6] 查看系统状态 (View system status)")
    print("  [7] 模型性能分析 (Model performance analysis)")
    print("  [0] 退出 (Exit)")
    print()


def check_status():
    print("\n--- System Status ---")
    processed_data_path = os.path.join(PROCESSED_DATA_DIR, "processed_data.npz")
    model_path = os.path.join(MODEL_SAVE_DIR, "best_model.pth")

    if os.path.exists(processed_data_path):
        import numpy as np
        data = np.load(processed_data_path)
        print(f"  [OK] Processed data: {processed_data_path}")
        print(f"       Samples: {len(data['X'])}, Sequence shape: {data['X'].shape}")
    else:
        print(f"  [--] Processed data not found. Run step [1] first.")

    if os.path.exists(model_path):
        size_mb = os.path.getsize(model_path) / (1024 * 1024)
        print(f"  [OK] Trained model: {model_path} ({size_mb:.1f} MB)")
    else:
        print(f"  [--] Trained model not found. Run step [2] first.")

    print(f"\n  Action classes ({len(ACTION_NAMES)}):")
    for i, (en, cn) in enumerate(zip(ACTION_NAMES, ACTION_NAMES_CN)):
        print(f"    {i:2d}: {en:12s} ({cn})")
    print()


def run_model_analysis():
    print("\n>>> Model Performance Analysis")

    model_path = os.path.join(MODEL_SAVE_DIR, "best_model.pth")
    if not os.path.exists(model_path):
        print("[ERROR] Trained model not found! Please run step [2] first.")
        return

    from action_model import build_model
    from train import analyze_model_complexity
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(device=device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    analyze_model_complexity(model)

    print("\nModel Architecture:")
    print(model)


def run_dataset_processing():
    print("\n>>> Step 1: Dataset Processing & Keypoint Extraction")
    print("This will process all datasets (Weizmann, KTH, UR Fall)")
    print("and generate synthetic data for sit/stand/raise_hand.")
    print("This may take a while depending on dataset size.\n")

    confirm = input("Continue? (y/n): ").strip().lower()
    if confirm != "y":
        print("Cancelled.")
        return

    from dataset_processor import process_all_datasets
    process_all_datasets()


def run_training():
    print("\n>>> Step 2: Model Training")

    processed_data_path = os.path.join(PROCESSED_DATA_DIR, "processed_data.npz")
    if not os.path.exists(processed_data_path):
        print("[ERROR] Processed data not found! Please run step [1] first.")
        return

    print("Starting training with the following configuration:")
    from config import (
        BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS, PATIENCE,
        HIDDEN_SIZE, NUM_LSTM_LAYERS, DROPOUT, SEQUENCE_LENGTH,
        NUM_CLASSES,
    )
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Max epochs: {NUM_EPOCHS}")
    print(f"  Patience: {PATIENCE}")
    print(f"  Hidden size: {HIDDEN_SIZE}")
    print(f"  LSTM layers: {NUM_LSTM_LAYERS}")
    print(f"  Dropout: {DROPOUT}")
    print(f"  Sequence length: {SEQUENCE_LENGTH}")
    print(f"  Num classes: {NUM_CLASSES}")
    print()

    confirm = input("Continue? (y/n): ").strip().lower()
    if confirm != "y":
        print("Cancelled.")
        return

    from train import train_model
    train_model()


def run_realtime():
    print("\n>>> Step 3: Real-time Webcam Detection")

    model_path = os.path.join(MODEL_SAVE_DIR, "best_model.pth")
    if not os.path.exists(model_path):
        print("[ERROR] Trained model not found! Please run step [2] first.")
        return

    from realtime_system import RealtimeSystem
    system = RealtimeSystem(model_path=model_path)
    system.run_webcam()
    system.release()


def run_video_analysis():
    print("\n>>> Step 4: Video File Analysis")

    model_path = os.path.join(MODEL_SAVE_DIR, "best_model.pth")
    if not os.path.exists(model_path):
        print("[ERROR] Trained model not found! Please run step [2] first.")
        return

    video_path = input("Enter video file path: ").strip().strip('"')
    if not os.path.exists(video_path):
        print(f"[ERROR] File not found: {video_path}")
        return

    save_output = input("Save output video? (y/n): ").strip().lower()
    output_path = None
    if save_output == "y":
        output_path = input("Enter output path (default: output.mp4): ").strip()
        if not output_path:
            output_path = "output.mp4"

    from realtime_system import RealtimeSystem
    system = RealtimeSystem(model_path=model_path)
    system.run_video(video_path, output_path=output_path)
    system.release()


def run_image_folder_analysis():
    print("\n>>> Step 5: Image Folder Analysis")

    model_path = os.path.join(MODEL_SAVE_DIR, "best_model.pth")
    if not os.path.exists(model_path):
        print("[ERROR] Trained model not found! Please run step [2] first.")
        return

    folder_path = input("Enter image folder path: ").strip().strip('"')
    if not os.path.exists(folder_path):
        print(f"[ERROR] Folder not found: {folder_path}")
        return

    save_output = input("Save output video? (y/n): ").strip().lower()
    output_path = None
    if save_output == "y":
        output_path = input("Enter output path (default: output.mp4): ").strip()
        if not output_path:
            output_path = "output.mp4"

    from realtime_system import RealtimeSystem
    system = RealtimeSystem(model_path=model_path)
    system.run_image_folder(folder_path, output_path=output_path)
    system.release()


def main():
    print_banner()

    while True:
        print_menu()
        choice = input("Enter your choice: ").strip()

        if choice == "1":
            run_dataset_processing()
        elif choice == "2":
            run_training()
        elif choice == "3":
            run_realtime()
        elif choice == "4":
            run_video_analysis()
        elif choice == "5":
            run_image_folder_analysis()
        elif choice == "6":
            check_status()
        elif choice == "7":
            run_model_analysis()
        elif choice == "0":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
