import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

WEIZMANN_DIR = os.path.join(BASE_DIR, "Weizmann Dataset")
KTH_DIR = os.path.join(BASE_DIR, "KTH_Dataset")
URFALL_DIR = os.path.join(BASE_DIR, "ur_fall")

PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "processed_data")
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "saved_models")
LOG_DIR = os.path.join(BASE_DIR, "logs")

SEQUENCE_LENGTH = 30
STRIDE = 15
NUM_KEYPOINTS = 33
KEYPOINT_DIM = 4
INPUT_SIZE = NUM_KEYPOINTS * KEYPOINT_DIM

ACTION_NAMES = [
    "bend", "jack", "jump", "pjump", "run", "side",
    "skip", "walk", "wave", "boxing", "clap", "jog", "fall",
    "sit", "stand", "raise_hand"
]

ACTION_NAMES_CN = [
    "弯腰", "开合跳", "跳跃", "原地跳", "跑步", "侧移",
    "跳步", "行走", "挥手", "拳击", "拍手", "慢跑", "跌倒",
    "坐下", "站立", "举手"
]

NUM_CLASSES = len(ACTION_NAMES)

WEIZMANN_LABEL_MAP = {
    "bend": 0, "jack": 1, "jump": 2, "pjump": 3, "run": 4,
    "side": 5, "skip": 6, "walk": 7, "wave1": 8, "wave2": 8
}

KTH_LABEL_MAP = {
    "boxing": 9, "handclapping": 10, "handwaving": 8,
    "jogging": 11, "running": 4, "walking": 7
}

URFALL_LABEL_MAP = {
    "fall": 12, "adl": 14
}

HIDDEN_SIZE = 128
NUM_LSTM_LAYERS = 2
DROPOUT = 0.5

BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 100
PATIENCE = 15

TRAIN_RATIO = 0.8

MEDIAPIPE_MODEL_COMPLEXITY = 0
MEDIAPIPE_MIN_DETECTION_CONF = 0.5
MEDIAPIPE_MIN_TRACKING_CONF = 0.5

TRACKER_MAX_AGE = 30
TRACKER_MIN_HITS = 3
TRACKER_IOU_THRESHOLD = 0.3

SKELETON_CONNECTIONS = [
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
    (15, 17), (15, 19), (15, 21), (16, 18),
    (16, 20), (16, 22), (0, 1), (1, 2),
    (2, 3), (3, 7), (0, 4), (4, 5),
    (5, 6), (6, 8), (9, 10)
]

COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
    (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128),
    (255, 128, 0), (128, 255, 0), (0, 128, 255), (255, 0, 128)
]

for d in [PROCESSED_DATA_DIR, MODEL_SAVE_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)
