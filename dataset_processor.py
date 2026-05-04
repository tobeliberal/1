import os
import cv2
import numpy as np
from tqdm import tqdm
from config import (
    WEIZMANN_DIR, KTH_DIR, URFALL_DIR, PROCESSED_DATA_DIR,
    WEIZMANN_LABEL_MAP, KTH_LABEL_MAP, URFALL_LABEL_MAP,
    SEQUENCE_LENGTH, STRIDE, NUM_KEYPOINTS, KEYPOINT_DIM,
)
from pose_estimator import PoseEstimator
from utils import normalize_keypoints


def extract_keypoints_from_video(video_path, pose_estimator, frame_step=2):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [WARNING] Cannot open video: {video_path}")
        return None

    all_keypoints = []
    frame_count = 0
    processed_count = 0
    detected_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        if (frame_count - 1) % frame_step != 0:
            continue

        processed_count += 1

        keypoints, detected = pose_estimator.estimate_static(frame)

        if detected:
            detected_count += 1

        normalized = normalize_keypoints(keypoints)
        all_keypoints.append(normalized.flatten())

    cap.release()

    if processed_count == 0:
        print(f"  [WARNING] No frames processed: {video_path}")
        return None

    if detected_count < processed_count * 0.1:
        print(f"  [WARNING] Low detection rate ({detected_count}/{processed_count}): {video_path}")

    return np.array(all_keypoints, dtype=np.float32)


def create_clips(keypoints_array, label, seq_len=SEQUENCE_LENGTH, stride=STRIDE):
    clips = []
    labels = []
    total_frames = len(keypoints_array)

    if total_frames == 0:
        return clips, labels

    if total_frames < seq_len:
        pad_length = seq_len - total_frames
        padding = np.zeros((pad_length, keypoints_array.shape[1]), dtype=np.float32)
        padded = np.vstack([keypoints_array, padding])
        clips.append(padded)
        labels.append(label)
    else:
        for start in range(0, total_frames - seq_len + 1, stride):
            clip = keypoints_array[start : start + seq_len]
            clips.append(clip)
            labels.append(label)
        if (total_frames - seq_len) % stride != 0:
            clip = keypoints_array[-seq_len:]
            clips.append(clip)
            labels.append(label)

    return clips, labels


def generate_synthetic_sit_keypoints(num_samples=50, seq_len=30):
    clips = []
    for _ in range(num_samples):
        sequence = []
        for t in range(seq_len):
            kp = np.zeros((NUM_KEYPOINTS, KEYPOINT_DIM), dtype=np.float32)
            nose_y = 0.35 + np.random.normal(0, 0.02)
            kp[0] = [0.5, nose_y, 0, 0.95]
            kp[11] = [0.42, 0.45 + np.random.normal(0, 0.01), 0, 0.9]
            kp[12] = [0.58, 0.45 + np.random.normal(0, 0.01), 0, 0.9]
            kp[13] = [0.35, 0.50 + np.random.normal(0, 0.01), 0, 0.85]
            kp[14] = [0.65, 0.50 + np.random.normal(0, 0.01), 0, 0.85]
            kp[15] = [0.30, 0.48 + np.random.normal(0, 0.01), 0, 0.8]
            kp[16] = [0.70, 0.48 + np.random.normal(0, 0.01), 0, 0.8]
            kp[23] = [0.45, 0.55 + np.random.normal(0, 0.01), 0, 0.85]
            kp[24] = [0.55, 0.55 + np.random.normal(0, 0.01), 0, 0.85]
            kp[25] = [0.43, 0.72 + np.random.normal(0, 0.01), 0, 0.8]
            kp[26] = [0.57, 0.72 + np.random.normal(0, 0.01), 0, 0.8]
            kp[27] = [0.42, 0.90 + np.random.normal(0, 0.01), 0, 0.75]
            kp[28] = [0.58, 0.90 + np.random.normal(0, 0.01), 0, 0.75]
            for i in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
                kp[i] = [0.5, 0.3 + np.random.normal(0, 0.02), 0, 0.5]
            for i in [17, 18, 19, 20, 21, 22, 29, 30, 31, 32]:
                kp[i] = [0.5 + np.random.normal(0, 0.02), 0.5, 0, 0.3]
            normalized = normalize_keypoints(kp)
            sequence.append(normalized.flatten())
        clips.append(np.array(sequence, dtype=np.float32))
    return clips


def generate_synthetic_stand_keypoints(num_samples=50, seq_len=30):
    clips = []
    for _ in range(num_samples):
        sequence = []
        for t in range(seq_len):
            kp = np.zeros((NUM_KEYPOINTS, KEYPOINT_DIM), dtype=np.float32)
            sway = np.sin(t * 0.1) * 0.01 + np.random.normal(0, 0.005)
            kp[0] = [0.5 + sway, 0.15 + np.random.normal(0, 0.01), 0, 0.95]
            kp[11] = [0.43 + sway, 0.28 + np.random.normal(0, 0.005), 0, 0.9]
            kp[12] = [0.57 + sway, 0.28 + np.random.normal(0, 0.005), 0, 0.9]
            kp[13] = [0.38 + sway, 0.40 + np.random.normal(0, 0.005), 0, 0.85]
            kp[14] = [0.62 + sway, 0.40 + np.random.normal(0, 0.005), 0, 0.85]
            kp[15] = [0.35 + sway, 0.52 + np.random.normal(0, 0.005), 0, 0.8]
            kp[16] = [0.65 + sway, 0.52 + np.random.normal(0, 0.005), 0, 0.8]
            kp[23] = [0.45 + sway, 0.52 + np.random.normal(0, 0.005), 0, 0.85]
            kp[24] = [0.55 + sway, 0.52 + np.random.normal(0, 0.005), 0, 0.85]
            kp[25] = [0.44 + sway, 0.72 + np.random.normal(0, 0.005), 0, 0.8]
            kp[26] = [0.56 + sway, 0.72 + np.random.normal(0, 0.005), 0, 0.8]
            kp[27] = [0.44 + sway, 0.92 + np.random.normal(0, 0.005), 0, 0.75]
            kp[28] = [0.56 + sway, 0.92 + np.random.normal(0, 0.005), 0, 0.75]
            for i in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
                kp[i] = [0.5 + sway, 0.12 + np.random.normal(0, 0.01), 0, 0.5]
            for i in [17, 18, 19, 20, 21, 22, 29, 30, 31, 32]:
                kp[i] = [0.5 + np.random.normal(0, 0.02), 0.5, 0, 0.3]
            normalized = normalize_keypoints(kp)
            sequence.append(normalized.flatten())
        clips.append(np.array(sequence, dtype=np.float32))
    return clips


def generate_synthetic_raise_hand_keypoints(num_samples=50, seq_len=30):
    clips = []
    for _ in range(num_samples):
        sequence = []
        raise_phase = np.random.randint(5, 15)
        hand = np.random.choice(["left", "right", "both"])
        for t in range(seq_len):
            kp = np.zeros((NUM_KEYPOINTS, KEYPOINT_DIM), dtype=np.float32)
            if t < raise_phase:
                progress = t / raise_phase
            else:
                progress = 1.0
            kp[0] = [0.5, 0.15 + np.random.normal(0, 0.01), 0, 0.95]
            kp[11] = [0.43, 0.28 + np.random.normal(0, 0.005), 0, 0.9]
            kp[12] = [0.57, 0.28 + np.random.normal(0, 0.005), 0, 0.9]
            kp[23] = [0.45, 0.52 + np.random.normal(0, 0.005), 0, 0.85]
            kp[24] = [0.55, 0.52 + np.random.normal(0, 0.005), 0, 0.85]
            kp[25] = [0.44, 0.72 + np.random.normal(0, 0.005), 0, 0.8]
            kp[26] = [0.56, 0.72 + np.random.normal(0, 0.005), 0, 0.8]
            kp[27] = [0.44, 0.92 + np.random.normal(0, 0.005), 0, 0.75]
            kp[28] = [0.56, 0.92 + np.random.normal(0, 0.005), 0, 0.75]
            if hand in ["left", "both"]:
                kp[13] = [0.38, 0.28 - progress * 0.15 + np.random.normal(0, 0.005), 0, 0.85]
                kp[15] = [0.35, 0.15 - progress * 0.08 + np.random.normal(0, 0.005), 0, 0.8]
            else:
                kp[13] = [0.38, 0.40 + np.random.normal(0, 0.005), 0, 0.85]
                kp[15] = [0.35, 0.52 + np.random.normal(0, 0.005), 0, 0.8]
            if hand in ["right", "both"]:
                kp[14] = [0.62, 0.28 - progress * 0.15 + np.random.normal(0, 0.005), 0, 0.85]
                kp[16] = [0.65, 0.15 - progress * 0.08 + np.random.normal(0, 0.005), 0, 0.8]
            else:
                kp[14] = [0.62, 0.40 + np.random.normal(0, 0.005), 0, 0.85]
                kp[16] = [0.65, 0.52 + np.random.normal(0, 0.005), 0, 0.8]
            for i in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
                kp[i] = [0.5, 0.12 + np.random.normal(0, 0.01), 0, 0.5]
            for i in [17, 18, 19, 20, 21, 22, 29, 30, 31, 32]:
                kp[i] = [0.5 + np.random.normal(0, 0.02), 0.5, 0, 0.3]
            normalized = normalize_keypoints(kp)
            sequence.append(normalized.flatten())
        clips.append(np.array(sequence, dtype=np.float32))
    return clips


def process_weizmann(pose_estimator):
    print("[1/4] Processing Weizmann Dataset...")
    all_clips = []
    all_labels = []

    if not os.path.exists(WEIZMANN_DIR):
        print(f"  [SKIP] Weizmann directory not found: {WEIZMANN_DIR}")
        return all_clips, all_labels

    action_dirs = sorted(os.listdir(WEIZMANN_DIR))
    for action_name in tqdm(action_dirs, desc="Weizmann"):
        action_dir = os.path.join(WEIZMANN_DIR, action_name)
        if not os.path.isdir(action_dir):
            continue
        if action_name not in WEIZMANN_LABEL_MAP:
            continue

        label = WEIZMANN_LABEL_MAP[action_name]

        for video_file in sorted(os.listdir(action_dir)):
            if not video_file.endswith(".avi"):
                continue
            video_path = os.path.join(action_dir, video_file)
            keypoints_array = extract_keypoints_from_video(
                video_path, pose_estimator, frame_step=2
            )
            if keypoints_array is not None and len(keypoints_array) > 0:
                clips, clip_labels = create_clips(keypoints_array, label)
                all_clips.extend(clips)
                all_labels.extend(clip_labels)

    print(f"  Weizmann: {len(all_clips)} clips extracted")
    return all_clips, all_labels


def process_kth(pose_estimator):
    print("[2/4] Processing KTH Dataset...")
    all_clips = []
    all_labels = []

    if not os.path.exists(KTH_DIR):
        print(f"  [SKIP] KTH directory not found: {KTH_DIR}")
        return all_clips, all_labels

    action_dirs = sorted(os.listdir(KTH_DIR))
    for action_name in tqdm(action_dirs, desc="KTH"):
        action_dir = os.path.join(KTH_DIR, action_name)
        if not os.path.isdir(action_dir):
            continue
        if action_name not in KTH_LABEL_MAP:
            continue

        label = KTH_LABEL_MAP[action_name]

        for video_file in sorted(os.listdir(action_dir)):
            if not video_file.endswith(".avi"):
                continue
            video_path = os.path.join(action_dir, video_file)
            keypoints_array = extract_keypoints_from_video(
                video_path, pose_estimator, frame_step=3
            )
            if keypoints_array is not None and len(keypoints_array) > 0:
                clips, clip_labels = create_clips(keypoints_array, label)
                all_clips.extend(clips)
                all_labels.extend(clip_labels)

    print(f"  KTH: {len(all_clips)} clips extracted")
    return all_clips, all_labels


def process_urfall(pose_estimator):
    print("[3/4] Processing UR Fall Dataset...")
    all_clips = []
    all_labels = []

    if not os.path.exists(URFALL_DIR):
        print(f"  [SKIP] UR Fall directory not found: {URFALL_DIR}")
        return all_clips, all_labels

    fall_label = URFALL_LABEL_MAP["fall"]
    mp4_files = sorted(
        [f for f in os.listdir(URFALL_DIR) if f.endswith(".mp4") and f.startswith("fall")]
    )
    for video_file in tqdm(mp4_files, desc="UR Fall"):
        video_path = os.path.join(URFALL_DIR, video_file)
        keypoints_array = extract_keypoints_from_video(
            video_path, pose_estimator, frame_step=2
        )
        if keypoints_array is not None and len(keypoints_array) > 0:
            clips, clip_labels = create_clips(keypoints_array, fall_label)
            all_clips.extend(clips)
            all_labels.extend(clip_labels)

    adl_dirs = sorted(
        [d for d in os.listdir(URFALL_DIR)
         if d.startswith("adl") and os.path.isdir(os.path.join(URFALL_DIR, d))]
    )
    if adl_dirs:
        adl_label = URFALL_LABEL_MAP["adl"]
        for adl_dir_name in tqdm(adl_dirs, desc="UR Fall ADL"):
            adl_dir = os.path.join(URFALL_DIR, adl_dir_name)
            image_files = sorted(
                [f for f in os.listdir(adl_dir) if f.lower().endswith((".png", ".jpg"))]
            )
            if not image_files:
                continue
            all_kps = []
            for img_file in image_files[::2]:
                img_path = os.path.join(adl_dir, img_file)
                frame = cv2.imread(img_path)
                if frame is None:
                    continue
                keypoints, detected = pose_estimator.estimate(frame)
                if detected:
                    normalized = normalize_keypoints(keypoints)
                    all_kps.append(normalized.flatten())
            if len(all_kps) > 0:
                kp_array = np.array(all_kps, dtype=np.float32)
                clips, clip_labels = create_clips(kp_array, adl_label)
                all_clips.extend(clips)
                all_labels.extend(clip_labels)

    print(f"  UR Fall: {len(all_clips)} clips extracted")
    return all_clips, all_labels


def generate_synthetic_data():
    print("[4/4] Generating synthetic data for sit/stand/raise_hand...")
    all_clips = []
    all_labels = []

    sit_clips = generate_synthetic_sit_keypoints(num_samples=80, seq_len=SEQUENCE_LENGTH)
    for clip in sit_clips:
        all_clips.append(clip)
        all_labels.append(13)

    stand_clips = generate_synthetic_stand_keypoints(num_samples=80, seq_len=SEQUENCE_LENGTH)
    for clip in stand_clips:
        all_clips.append(clip)
        all_labels.append(14)

    raise_hand_clips = generate_synthetic_raise_hand_keypoints(num_samples=80, seq_len=SEQUENCE_LENGTH)
    for clip in raise_hand_clips:
        all_clips.append(clip)
        all_labels.append(15)

    print(f"  Synthetic: {len(all_clips)} clips generated")
    return all_clips, all_labels


def process_all_datasets():
    print("=" * 60)
    print("Starting dataset processing and keypoint extraction...")
    print("=" * 60)

    pose_estimator = PoseEstimator(enable_filter=False)

    weizmann_clips, weizmann_labels = process_weizmann(pose_estimator)
    kth_clips, kth_labels = process_kth(pose_estimator)
    urfall_clips, urfall_labels = process_urfall(pose_estimator)
    synthetic_clips, synthetic_labels = generate_synthetic_data()

    pose_estimator.release()

    all_clips = weizmann_clips + kth_clips + urfall_clips + synthetic_clips
    all_labels = weizmann_labels + kth_labels + urfall_labels + synthetic_labels

    if len(all_clips) == 0:
        print("[ERROR] No clips extracted! Check dataset paths and video files.")
        return

    X = np.array(all_clips, dtype=np.float32)
    y = np.array(all_labels, dtype=np.int64)

    print(f"\nTotal clips: {len(X)}")
    print(f"Sequence shape: {X.shape}")
    print(f"Label distribution:")
    from config import ACTION_NAMES
    for i, name in enumerate(ACTION_NAMES):
        count = np.sum(y == i)
        print(f"  {name}: {count}")

    save_path = os.path.join(PROCESSED_DATA_DIR, "processed_data.npz")
    np.savez(save_path, X=X, y=y)
    print(f"\nProcessed data saved to: {save_path}")
    print("=" * 60)


if __name__ == "__main__":
    process_all_datasets()
