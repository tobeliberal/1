import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
from config import (
    PROCESSED_DATA_DIR, MODEL_SAVE_DIR, LOG_DIR,
    BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS, PATIENCE,
    TRAIN_RATIO, INPUT_SIZE, HIDDEN_SIZE, NUM_LSTM_LAYERS,
    NUM_CLASSES, DROPOUT, ACTION_NAMES, SEQUENCE_LENGTH,
    NUM_KEYPOINTS, KEYPOINT_DIM,
)
from action_model import ActionRecognizer, ActionDataset, build_model
from utils import plot_training_history, plot_confusion_matrix


def load_processed_data():
    data_path = os.path.join(PROCESSED_DATA_DIR, "processed_data.npz")
    if not os.path.exists(data_path):
        print(f"[ERROR] Processed data not found: {data_path}")
        print("Please run dataset_processor.py first to extract keypoints.")
        return None, None

    data = np.load(data_path)
    X, y = data["X"], data["y"]
    print(f"Loaded data: X shape={X.shape}, y shape={y.shape}")
    return X, y


def augment_temporal(X, y):
    print("Applying temporal augmentation...")
    augmented_X = [X]
    augmented_y = [y]

    X_slow = np.zeros_like(X)
    for i in range(len(X)):
        src = X[i]
        src_len = len(src)
        indices = np.linspace(0, src_len - 1, src_len).astype(int)
        slow_indices = np.linspace(0, src_len - 1, src_len // 2).astype(int)
        X_slow[i, :len(slow_indices)] = src[slow_indices]
        if len(slow_indices) < src_len:
            X_slow[i, len(slow_indices):] = src[-1]
    augmented_X.append(X_slow)
    augmented_y.append(y)

    X_fast = np.zeros_like(X)
    for i in range(len(X)):
        src = X[i]
        src_len = len(src)
        fast_src = np.concatenate([src, (src[:-1] + src[1:]) / 2.0], axis=0)
        if len(fast_src) >= src_len:
            X_fast[i] = fast_src[:src_len]
        else:
            X_fast[i, :len(fast_src)] = fast_src
            X_fast[i, len(fast_src):] = fast_src[-1]
    augmented_X.append(X_fast)
    augmented_y.append(y)

    X_aug = np.concatenate(augmented_X, axis=0)
    y_aug = np.concatenate(augmented_y, axis=0)
    print(f"Temporal augmented: X shape={X_aug.shape}")
    return X_aug, y_aug


def augment_spatial(X, y):
    print("Applying spatial augmentation...")
    augmented_X = [X]
    augmented_y = [y]

    noise = np.random.normal(0, 0.02, X.shape).astype(np.float32)
    augmented_X.append(X + noise)
    augmented_y.append(y)

    scale = np.random.uniform(0.9, 1.1, (X.shape[0], 1, 1)).astype(np.float32)
    augmented_X.append(X * scale)
    augmented_y.append(y)

    X_rot = X.copy()
    for i in range(len(X)):
        angle = np.random.uniform(-15, 15) * np.pi / 180
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        for t in range(X.shape[1]):
            flat = X[i, t]
            kp = flat.reshape(NUM_KEYPOINTS, KEYPOINT_DIM)
            cx = np.mean(kp[:, 0])
            cy = np.mean(kp[:, 1])
            for j in range(NUM_KEYPOINTS):
                dx = kp[j, 0] - cx
                dy = kp[j, 1] - cy
                kp[j, 0] = cx + dx * cos_a - dy * sin_a
                kp[j, 1] = cy + dx * sin_a + dy * cos_a
            X_rot[i, t] = kp.flatten()
    augmented_X.append(X_rot)
    augmented_y.append(y)

    X_aug = np.concatenate(augmented_X, axis=0)
    y_aug = np.concatenate(augmented_y, axis=0)
    print(f"Spatial augmented: X shape={X_aug.shape}")
    return X_aug, y_aug


def analyze_model_complexity(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_size_mb = total_params * 4 / (1024 * 1024)

    print("\n" + "=" * 50)
    print("Model Complexity Analysis")
    print("=" * 50)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size: {model_size_mb:.2f} MB")

    dummy_input = torch.randn(1, SEQUENCE_LENGTH, INPUT_SIZE)
    macs = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.LSTM):
            input_size = module.input_size
            hidden_size = module.hidden_size
            num_layers = module.num_layers
            bidirectional = 2 if module.bidirectional else 1
            for layer in range(num_layers):
                h = hidden_size if layer > 0 else input_size
                layer_macs = 4 * h * hidden_size * bidirectional * SEQUENCE_LENGTH
                macs += layer_macs
        elif isinstance(module, nn.Linear):
            macs += module.in_features * module.out_features

    gflops = macs * 2 / 1e9
    print(f"Estimated MACs: {macs:,}")
    print(f"Estimated GFLOPs: {gflops:.4f}")
    print("=" * 50)

    return {
        "total_params": total_params,
        "model_size_mb": model_size_mb,
        "gflops": gflops,
    }


def train_model():
    print("=" * 60)
    print("Starting model training...")
    print("=" * 60)

    X, y = load_processed_data()
    if X is None:
        return

    X, y = augment_spatial(X, y)
    X, y = augment_temporal(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=1 - TRAIN_RATIO, random_state=42, stratify=y
    )

    print(f"Train set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")

    train_dataset = ActionDataset(X_train, y_train)
    test_dataset = ActionDataset(X_test, y_test)

    class_counts = np.bincount(y_train, minlength=NUM_CLASSES)
    class_weights = 1.0 / (class_counts + 1e-6)
    sample_weights = class_weights[y_train]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = build_model(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LSTM_LAYERS,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
        device=device,
    )

    analyze_model_complexity(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, verbose=True
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(NUM_EPOCHS):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        for batch_X, batch_y in pbar:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            train_loss += loss.item() * batch_X.size(0)
            _, predicted = torch.max(outputs, 1)
            train_total += batch_y.size(0)
            train_correct += (predicted == batch_y).sum().item()

            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{train_correct / train_total:.4f}",
            )

        train_loss /= train_total
        train_acc = train_correct / train_total

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_X.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += batch_y.size(0)
                val_correct += (predicted == batch_y).sum().item()

        val_loss /= val_total
        val_acc = val_correct / val_total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch + 1}/{NUM_EPOCHS} - "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
        )

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            save_path = os.path.join(MODEL_SAVE_DIR, "best_model.pth")
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "input_size": INPUT_SIZE,
                        "hidden_size": HIDDEN_SIZE,
                        "num_layers": NUM_LSTM_LAYERS,
                        "num_classes": NUM_CLASSES,
                        "dropout": DROPOUT,
                    },
                },
                save_path,
            )
            print(f"  -> Best model saved (val_loss: {val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    plot_training_history(
        history, os.path.join(LOG_DIR, "training_history.png")
    )

    evaluate_model(model, test_loader, device)


def evaluate_model(model, test_loader, device):
    print("\n" + "=" * 60)
    print("Evaluating model on test set...")
    print("=" * 60)

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X = batch_X.to(device)
            outputs = model(batch_X)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_y.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    print("\nClassification Report:")
    print(
        classification_report(
            all_labels, all_preds, target_names=ACTION_NAMES, zero_division=0
        )
    )

    cm = confusion_matrix(all_labels, all_preds)
    plot_confusion_matrix(cm, ACTION_NAMES, os.path.join(LOG_DIR, "confusion_matrix.png"))

    accuracy = np.mean(all_preds == all_labels)
    print(f"\nOverall Test Accuracy: {accuracy:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    train_model()
