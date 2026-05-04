import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from config import ACTION_NAMES, ACTION_NAMES_CN, SKELETON_CONNECTIONS, COLORS


def draw_skeleton(frame, keypoints, color=(0, 255, 0), thickness=2):
    h, w = frame.shape[:2]
    for start_idx, end_idx in SKELETON_CONNECTIONS:
        if start_idx < len(keypoints) and end_idx < len(keypoints):
            kp1 = keypoints[start_idx]
            kp2 = keypoints[end_idx]
            if kp1[3] > 0.3 and kp2[3] > 0.3:
                pt1 = (int(kp1[0] * w), int(kp1[1] * h))
                pt2 = (int(kp2[0] * w), int(kp2[1] * h))
                cv2.line(frame, pt1, pt2, color, thickness)
    for i, kp in enumerate(keypoints):
        if kp[3] > 0.3:
            pt = (int(kp[0] * w), int(kp[1] * h))
            cv2.circle(frame, pt, 3, color, -1)
    return frame


def put_chinese_text(img, text, position, font_size=24, color=(255, 255, 255)):
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = _load_chinese_font(font_size)
    draw.text(position, text, font=font, fill=color[::-1])
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def _load_chinese_font(font_size=24):
    font_paths = [
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for fp in font_paths:
        try:
            return ImageFont.truetype(fp, font_size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def draw_action_label(frame, track_id, action_name, action_name_cn, bbox, confidence=0.0):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    color = COLORS[track_id % len(COLORS)]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"ID:{track_id} {action_name} {confidence:.1%}"
    text_y = max(y1 - 8, 20)
    cv2.putText(frame, label, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cn_y = max(y1 - 35, 5)
    frame = put_chinese_text(frame, action_name_cn, (x1, cn_y), font_size=18, color=color)
    return frame


def keypoints_to_bbox(keypoints, frame_w, frame_h, padding=20):
    valid_kps = [(kp[0] * frame_w, kp[1] * frame_h) for kp in keypoints if kp[3] > 0.3]
    if not valid_kps:
        return [0, 0, frame_w, frame_h]
    xs = [p[0] for p in valid_kps]
    ys = [p[1] for p in valid_kps]
    x1 = max(0, min(xs) - padding)
    y1 = max(0, min(ys) - padding)
    x2 = min(frame_w, max(xs) + padding)
    y2 = min(frame_h, max(ys) + padding)
    return [x1, y1, x2, y2]


def normalize_keypoints(keypoints):
    keypoints = np.array(keypoints, dtype=np.float32)
    if keypoints.shape[0] == 0:
        return keypoints
    visible = keypoints[:, 3] > 0.3
    if not np.any(visible):
        return keypoints
    left_hip = keypoints[23]
    right_hip = keypoints[24]
    center_x = (left_hip[0] + right_hip[0]) / 2
    center_y = (left_hip[1] + right_hip[1]) / 2
    left_shoulder = keypoints[11]
    right_shoulder = keypoints[12]
    shoulder_dist = np.sqrt(
        (left_shoulder[0] - right_shoulder[0]) ** 2
        + (left_shoulder[1] - right_shoulder[1]) ** 2
    )
    scale = max(shoulder_dist, 1e-6)
    normalized = keypoints.copy()
    normalized[:, 0] = (keypoints[:, 0] - center_x) / scale
    normalized[:, 1] = (keypoints[:, 1] - center_y) / scale
    normalized[:, 2] = keypoints[:, 2] / scale
    return normalized


def plot_training_history(history, save_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history["train_loss"], label="Train Loss")
    axes[0].plot(history["val_loss"], label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training and Validation Loss")
    axes[0].legend()
    axes[1].plot(history["train_acc"], label="Train Acc")
    axes[1].plot(history["val_acc"], label="Val Acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Training and Validation Accuracy")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_confusion_matrix(cm, class_names, save_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title="Confusion Matrix",
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
