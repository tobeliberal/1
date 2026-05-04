import numpy as np
from scipy.optimize import linear_sum_assignment
from config import TRACKER_MAX_AGE, TRACKER_MIN_HITS, TRACKER_IOU_THRESHOLD


def compute_iou(bbox1, bbox2):
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


def iou_cost_matrix(detections, predicted_bboxes):
    if len(detections) == 0 or len(predicted_bboxes) == 0:
        return np.empty((len(detections), len(predicted_bboxes)))
    cost = np.zeros((len(detections), len(predicted_bboxes)))
    for d, (_, det_bbox) in enumerate(detections):
        for t, pred_bbox in enumerate(predicted_bboxes):
            cost[d, t] = 1.0 - compute_iou(det_bbox, pred_bbox)
    return cost


class KalmanBoxTracker:
    def __init__(self, bbox):
        self.kf_state_dim = 7
        self.kf_measure_dim = 4
        self.x = np.zeros(self.kf_state_dim)
        self.x[:4] = self._bbox_to_z(bbox)
        self.P = np.eye(self.kf_state_dim) * 10.0
        self.P[4:, 4:] *= 1000.0
        self.F = np.eye(self.kf_state_dim)
        self.H = np.zeros((self.kf_measure_dim, self.kf_state_dim))
        self.H[:4, :4] = np.eye(self.kf_measure_dim)
        self.R = np.eye(self.kf_measure_dim) * 1.0
        self.Q = np.eye(self.kf_state_dim)
        self.Q[:4, :4] *= 1.0
        self.Q[4:, 4:] *= 0.01

    @staticmethod
    def _bbox_to_z(bbox):
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        cx = bbox[0] + w / 2.0
        cy = bbox[1] + h / 2.0
        s = w * h
        r = w / max(h, 1e-6)
        return np.array([cx, cy, s, r])

    @staticmethod
    def _z_to_bbox(z):
        cx, cy, s, r = z
        s = max(s, 0)
        w = np.sqrt(s * r)
        h = s / max(w, 1e-6)
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]

    def predict(self):
        dt = 1.0
        self.F[:4, 4:] = np.eye(4) * dt
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        predicted_bbox = self._z_to_bbox(self.x[:4])
        return predicted_bbox

    def update(self, bbox):
        z = self._bbox_to_z(bbox)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(self.kf_state_dim) - K @ self.H) @ self.P
        return self._z_to_bbox(self.x[:4])


class ReIDFeatureExtractor:
    def __init__(self, feature_dim=128):
        self.feature_dim = feature_dim
        self._build_network()

    def _build_network(self):
        np.random.seed(42)
        scale = np.sqrt(2.0 / (132 + self.feature_dim))
        self.weights = np.random.randn(132, self.feature_dim).astype(np.float32) * scale
        self.bias = np.zeros(self.feature_dim, dtype=np.float32)

    def extract(self, keypoints):
        flat = keypoints.flatten()
        if flat.shape[0] < 132:
            padded = np.zeros(132, dtype=np.float32)
            padded[:flat.shape[0]] = flat
            flat = padded
        features = flat[:132] @ self.weights + self.bias
        features = np.maximum(features, 0)
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
        return features

    def compute_distance(self, feat1, feat2):
        return 1.0 - np.dot(feat1, feat2)


class TrackState:
    TENTATIVE = 0
    CONFIRMED = 1
    DELETED = 2


class Track:
    def __init__(self, track_id, keypoints, bbox, reid_extractor):
        self.id = track_id
        self.keypoints_history = [keypoints.copy()]
        self.bbox = list(bbox)
        self.age = 1
        self.hits = 1
        self.time_since_update = 0
        self.state = TrackState.TENTATIVE
        self.action = "unknown"
        self.action_cn = "未知"
        self.confidence = 0.0
        self.kalman = KalmanBoxTracker(bbox)
        self.reid_extractor = reid_extractor
        self.appearance_feature = reid_extractor.extract(keypoints)
        self._feature_buffer = [self.appearance_feature.copy()]

    def predict(self):
        self.age += 1
        predicted_bbox = self.kalman.predict()
        self.bbox = predicted_bbox
        return self.bbox

    def update(self, keypoints, bbox):
        self.keypoints_history.append(keypoints.copy())
        if len(self.keypoints_history) > 90:
            self.keypoints_history = self.keypoints_history[-90:]
        self.kalman.update(bbox)
        self.bbox = list(bbox)
        self.hits += 1
        self.time_since_update = 0
        new_feature = self.reid_extractor.extract(keypoints)
        self._feature_buffer.append(new_feature)
        if len(self._feature_buffer) > 10:
            self._feature_buffer = self._feature_buffer[-10:]
        self.appearance_feature = np.mean(self._feature_buffer, axis=0)
        norm = np.linalg.norm(self.appearance_feature)
        if norm > 0:
            self.appearance_feature = self.appearance_feature / norm
        if self.state == TrackState.TENTATIVE and self.hits >= 3:
            self.state = TrackState.CONFIRMED

    def mark_missed(self):
        self.time_since_update += 1
        if self.state == TrackState.TENTATIVE:
            self.state = TrackState.DELETED

    def is_tentative(self):
        return self.state == TrackState.TENTATIVE

    def is_confirmed(self):
        return self.state == TrackState.CONFIRMED

    def is_deleted(self):
        return self.state == TrackState.DELETED

    def get_sequence(self, length=30):
        history = self.keypoints_history
        if len(history) >= length:
            return history[-length:]
        pad_len = length - len(history)
        padding = [np.zeros_like(history[0]) for _ in range(pad_len)]
        return padding + history


class DeepTracker:
    def __init__(self, max_age=TRACKER_MAX_AGE, min_hits=TRACKER_MIN_HITS,
                 iou_threshold=TRACKER_IOU_THRESHOLD, appearance_weight=0.3):
        self.tracks = []
        self.next_id = 0
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.appearance_weight = appearance_weight
        self.reid_extractor = ReIDFeatureExtractor(feature_dim=128)

    def update(self, detections):
        predicted_bboxes = []
        for track in self.tracks:
            pred_bbox = track.predict()
            predicted_bboxes.append(pred_bbox)

        matched, unmatched_dets, unmatched_trks = self._associate(
            detections, predicted_bboxes
        )

        for det_idx, trk_idx in matched:
            self.tracks[trk_idx].update(
                detections[det_idx][0], detections[det_idx][1]
            )

        for det_idx in unmatched_dets:
            kp, bbox = detections[det_idx]
            new_track = Track(self.next_id, kp, bbox, self.reid_extractor)
            self.tracks.append(new_track)
            self.next_id += 1

        for trk_idx in unmatched_trks:
            self.tracks[trk_idx].mark_missed()

        self.tracks = [
            t for t in self.tracks
            if not t.is_deleted() and t.time_since_update <= self.max_age
        ]

        return self._get_active_tracks()

    def _associate(self, detections, predicted_bboxes):
        if len(detections) == 0:
            return [], [], list(range(len(self.tracks)))
        if len(self.tracks) == 0:
            return [], list(range(len(detections))), []

        iou_cost = iou_cost_matrix(detections, predicted_bboxes)

        confirmed_tracks = [i for i, t in enumerate(self.tracks) if t.is_confirmed()]
        tentative_tracks = [i for i, t in enumerate(self.tracks) if t.is_tentative()]

        matched_c, unmatched_dets_c, unmatched_trks_c = self._match_subset(
            detections, iou_cost, confirmed_tracks
        )

        all_matched = list(matched_c)
        remaining_dets = unmatched_dets_c
        remaining_trks = unmatched_trks_c + tentative_tracks

        if len(remaining_dets) > 0 and len(remaining_trks) > 0:
            matched_t, unmatched_dets_t, unmatched_trks_t = self._match_subset(
                detections, iou_cost, remaining_trks, det_indices=remaining_dets
            )
            all_matched.extend(matched_t)
            unmatched_dets_final = unmatched_dets_t
            unmatched_trks_final = [remaining_trks[i] for i in unmatched_trks_t]
        else:
            unmatched_dets_final = remaining_dets
            unmatched_trks_final = remaining_trks

        return all_matched, unmatched_dets_final, unmatched_trks_final

    def _match_subset(self, detections, iou_cost, track_indices, det_indices=None):
        if det_indices is None:
            det_indices = list(range(len(detections)))

        if len(det_indices) == 0 or len(track_indices) == 0:
            return [], det_indices, list(range(len(track_indices)))

        sub_cost = np.zeros((len(det_indices), len(track_indices)))
        for i, d in enumerate(det_indices):
            for j, t in enumerate(track_indices):
                iou_c = iou_cost[d, t]
                if self.tracks[t].appearance_feature is not None:
                    det_feature = self.reid_extractor.extract(detections[d][0])
                    app_dist = self.reid_extractor.compute_distance(
                        det_feature, self.tracks[t].appearance_feature
                    )
                    sub_cost[i, j] = self.appearance_weight * app_dist + (1 - self.appearance_weight) * iou_c
                else:
                    sub_cost[i, j] = iou_c

        row_ind, col_ind = linear_sum_assignment(sub_cost)

        matched = []
        unmatched_dets = list(range(len(det_indices)))
        unmatched_trks = list(range(len(track_indices)))

        for r, c in zip(row_ind, col_ind):
            if sub_cost[r, c] > (1.0 - self.iou_threshold):
                continue
            matched.append((det_indices[r], track_indices[c]))
            if r in unmatched_dets:
                unmatched_dets.remove(r)
            if c in unmatched_trks:
                unmatched_trks.remove(c)

        final_unmatched_dets = [det_indices[i] for i in unmatched_dets]
        final_unmatched_trks = [track_indices[i] for i in unmatched_trks]

        return matched, final_unmatched_dets, final_unmatched_trks

    def _get_active_tracks(self):
        return [t for t in self.tracks if t.is_confirmed() or (t.is_tentative() and t.hits >= 1)]

    def get_all_tracks(self):
        return self.tracks

    def reset(self):
        self.tracks = []
        self.next_id = 0
