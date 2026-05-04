import time
import cv2
import numpy as np
import mediapipe as mp
from config import (
    MEDIAPIPE_MODEL_COMPLEXITY,
    MEDIAPIPE_MIN_DETECTION_CONF,
    MEDIAPIPE_MIN_TRACKING_CONF,
    NUM_KEYPOINTS,
    KEYPOINT_DIM,
)


class OneEuroFilter:
    def __init__(self, min_cutoff=0.1, beta=0.05, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def _smoothing_factor(self, t_e, cutoff):
        r = 2 * np.pi * cutoff * t_e
        return r / (r + 1)

    def _exponential_smoothing(self, a, x, x_prev):
        return a * x + (1 - a) * x_prev

    def filter(self, x, t=None):
        if self.t_prev is None:
            self.t_prev = t if t is not None else time.time()
            self.x_prev = x.copy()
            return x.copy()

        t_now = t if t is not None else time.time()
        t_e = t_now - self.t_prev
        if t_e < 1e-6:
            t_e = 1e-6

        dx = (x - self.x_prev) / t_e
        a_d = self._smoothing_factor(t_e, self.d_cutoff)
        dx_hat = self._exponential_smoothing(a_d, dx, self.dx_prev)

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._smoothing_factor(t_e, cutoff)
        x_hat = self._exponential_smoothing(a, x, self.x_prev)

        self.x_prev = x_hat.copy()
        self.dx_prev = dx_hat
        self.t_prev = t_now

        return x_hat


class PoseEstimator:
    def __init__(self, enable_filter=True):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=MEDIAPIPE_MODEL_COMPLEXITY,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=MEDIAPIPE_MIN_DETECTION_CONF,
            min_tracking_confidence=MEDIAPIPE_MIN_TRACKING_CONF,
        )
        self.static_pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=MEDIAPIPE_MODEL_COMPLEXITY,
            min_detection_confidence=MEDIAPIPE_MIN_DETECTION_CONF,
        )
        self.enable_filter = enable_filter
        self.filters = None
        self.last_inference_time = 0.0

    def _init_filters(self):
        self.filters = []
        for _ in range(NUM_KEYPOINTS):
            kp_filters = [
                OneEuroFilter(min_cutoff=0.1, beta=0.05),
                OneEuroFilter(min_cutoff=0.1, beta=0.05),
                OneEuroFilter(min_cutoff=0.1, beta=0.05),
                OneEuroFilter(min_cutoff=0.5, beta=0.1),
            ]
            self.filters.append(kp_filters)

    def estimate(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t_start = time.time()
        results = self.pose.process(rgb)
        self.last_inference_time = (time.time() - t_start) * 1000

        keypoints = np.zeros((NUM_KEYPOINTS, KEYPOINT_DIM), dtype=np.float32)
        if results.pose_landmarks:
            for i, lm in enumerate(results.pose_landmarks.landmark):
                if i < NUM_KEYPOINTS:
                    keypoints[i] = [lm.x, lm.y, lm.z, lm.visibility]

            if self.enable_filter:
                keypoints = self._apply_filters(keypoints)

        detected = results.pose_landmarks is not None
        return keypoints, detected

    def estimate_static(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t_start = time.time()
        results = self.static_pose.process(rgb)
        self.last_inference_time = (time.time() - t_start) * 1000

        keypoints = np.zeros((NUM_KEYPOINTS, KEYPOINT_DIM), dtype=np.float32)
        if results.pose_landmarks:
            for i, lm in enumerate(results.pose_landmarks.landmark):
                if i < NUM_KEYPOINTS:
                    keypoints[i] = [lm.x, lm.y, lm.z, lm.visibility]
        detected = results.pose_landmarks is not None
        return keypoints, detected

    def _apply_filters(self, keypoints):
        if self.filters is None:
            self._init_filters()
        filtered = keypoints.copy()
        t = time.time()
        for i in range(NUM_KEYPOINTS):
            for j in range(KEYPOINT_DIM):
                filtered[i, j] = self.filters[i][j].filter(
                    np.array([keypoints[i, j]]), t
                )[0]
        return filtered

    def draw_landmarks(self, frame, keypoints):
        h, w = frame.shape[:2]
        normalized_landmarks = []
        for kp in keypoints:
            nl = type("obj", (object,), {"x": kp[0], "y": kp[1], "z": kp[2], "visibility": kp[3]})()
            normalized_landmarks.append(nl)
        proto = type("obj", (object,), {"landmark": normalized_landmarks})()
        results_mock = type("obj", (object,), {"pose_landmarks": proto})()
        self.mp_drawing.draw_landmarks(
            frame,
            results_mock.pose_landmarks,
            self.mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
            connection_drawing_spec=self.mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2),
        )
        return frame

    def get_inference_time(self):
        return self.last_inference_time

    def release(self):
        self.pose.close()
        self.static_pose.close()
