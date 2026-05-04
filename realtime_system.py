import os
import time
import cv2
import numpy as np
import torch
from config import (
    MODEL_SAVE_DIR, SEQUENCE_LENGTH, NUM_KEYPOINTS, KEYPOINT_DIM,
    ACTION_NAMES, ACTION_NAMES_CN,
)
from pose_estimator import PoseEstimator
from tracker import DeepTracker
from action_model import load_model
from utils import draw_skeleton, draw_action_label, keypoints_to_bbox, normalize_keypoints


class RealtimeSystem:
    def __init__(self, model_path=None, use_cuda=True):
        self.device = torch.device(
            "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
        )
        print(f"Device: {self.device}")

        self.pose_estimator = PoseEstimator()
        self.tracker = DeepTracker()

        self.model = None
        if model_path is None:
            model_path = os.path.join(MODEL_SAVE_DIR, "best_model.pth")
        if os.path.exists(model_path):
            self.model = load_model(model_path, self.device)
            print(f"Model loaded from: {model_path}")
        else:
            print(f"[WARNING] Model not found: {model_path}")
            print("Action recognition will be unavailable.")

        self.frame_count = 0
        self.fps = 0
        self.last_time = time.time()
        self.pose_latency = 0.0
        self.action_latency = 0.0
        self.total_latency = 0.0
        self._released = False

    def process_frame(self, frame):
        t_start = time.time()
        self.frame_count += 1
        current_time = time.time()
        dt = current_time - self.last_time
        if dt > 0:
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / (dt + 1e-6))
        self.last_time = current_time

        t_pose_start = time.time()
        keypoints, detected = self.pose_estimator.estimate(frame)
        self.pose_latency = (time.time() - t_pose_start) * 1000

        detections = []
        if detected:
            h, w = frame.shape[:2]
            bbox = keypoints_to_bbox(keypoints, w, h)
            detections.append((keypoints, bbox))

        active_tracks = self.tracker.update(detections)

        if self.model is not None:
            for track in active_tracks:
                if track.time_since_update == 0 and len(track.keypoints_history) >= SEQUENCE_LENGTH // 2:
                    t_action_start = time.time()
                    self._recognize_action(track)
                    self.action_latency = (time.time() - t_action_start) * 1000

                if len(track.keypoints_history) > 0:
                    latest_kp = track.keypoints_history[-1]
                    color = self._get_track_color(track.id)
                    frame = draw_skeleton(frame, latest_kp, color=color)

                frame = draw_action_label(
                    frame,
                    track.id,
                    track.action,
                    track.action_cn,
                    track.bbox,
                    track.confidence,
                )

        self.total_latency = (time.time() - t_start) * 1000

        info_lines = [
            f"FPS: {self.fps:.1f} | Tracks: {len(active_tracks)}",
            f"Pose: {self.pose_latency:.1f}ms | Action: {self.action_latency:.1f}ms | Total: {self.total_latency:.1f}ms",
        ]
        for i, line in enumerate(info_lines):
            cv2.putText(frame, line, (10, 30 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        return frame

    def _get_track_color(self, track_id):
        colors = [
            (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
            (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0),
        ]
        return colors[track_id % len(colors)]

    def _recognize_action(self, track):
        sequence = track.get_sequence(SEQUENCE_LENGTH)
        seq_array = np.array(sequence, dtype=np.float32)

        normalized_seq = []
        for i in range(len(seq_array)):
            flat = seq_array[i]
            kp = flat.reshape(NUM_KEYPOINTS, KEYPOINT_DIM)
            norm_kp = normalize_keypoints(kp)
            normalized_seq.append(norm_kp.flatten())

        input_tensor = torch.FloatTensor(np.array([normalized_seq])).to(self.device)
        pred, conf = self.model.predict(input_tensor)
        pred_idx = pred.item()
        confidence = conf.item()

        if confidence > 0.3:
            track.action = ACTION_NAMES[pred_idx]
            track.action_cn = ACTION_NAMES_CN[pred_idx]
            track.confidence = confidence

    def run_webcam(self, camera_id=0):
        print(f"Starting webcam (camera_id={camera_id})...")
        print("Press 'q' to quit, 'r' to reset tracker")

        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print("[ERROR] Cannot open webcam!")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARNING] Failed to read frame from webcam")
                break

            frame = self.process_frame(frame)
            cv2.imshow("Pose & Action Recognition", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                self.tracker.reset()
                print("Tracker reset.")

        cap.release()
        cv2.destroyAllWindows()

    def run_video(self, video_path, output_path=None, display=True):
        print(f"Processing video: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video: {video_path}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, max(fps, 25), (width, height))
            print(f"Output will be saved to: {output_path}")

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            frame = self.process_frame(frame)

            if writer:
                writer.write(frame)

            if display:
                cv2.imshow("Pose & Action Recognition", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

            if frame_idx % 30 == 0:
                print(f"  Processed {frame_idx}/{total_frames} frames "
                      f"({frame_idx / total_frames * 100:.0f}%)")

        cap.release()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        print(f"Video processing complete. {frame_idx} frames processed.")

    def run_image_folder(self, folder_path, output_path=None, display=True):
        print(f"Processing image folder: {folder_path}")

        image_files = sorted(
            [f for f in os.listdir(folder_path)
             if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
        )

        if not image_files:
            print(f"[ERROR] No images found in: {folder_path}")
            return

        first_img = cv2.imread(os.path.join(folder_path, image_files[0]))
        if first_img is None:
            print(f"[ERROR] Cannot read first image")
            return
        height, width = first_img.shape[:2]

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, 25, (width, height))

        for idx, img_file in enumerate(image_files):
            img_path = os.path.join(folder_path, img_file)
            frame = cv2.imread(img_path)
            if frame is None:
                continue

            frame = self.process_frame(frame)

            if writer:
                writer.write(frame)

            if display:
                cv2.imshow("Pose & Action Recognition", frame)
                key = cv2.waitKey(30) & 0xFF
                if key == ord("q"):
                    break

            if (idx + 1) % 30 == 0:
                print(f"  Processed {idx + 1}/{len(image_files)} images")

        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        print(f"Image folder processing complete. {len(image_files)} images processed.")

    def release(self):
        if not self._released:
            self.pose_estimator.release()
            self._released = True

    def __del__(self):
        self.release()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Real-time Pose & Action Recognition")
    parser.add_argument("--source", type=str, default="webcam",
                        help="Source: 'webcam', video path, or image folder path")
    parser.add_argument("--camera_id", type=int, default=0, help="Webcam camera ID")
    parser.add_argument("--output", type=str, default=None, help="Output video path")
    parser.add_argument("--model", type=str, default=None, help="Model path")
    parser.add_argument("--no_display", action="store_true", help="Disable display window")

    args = parser.parse_args()

    system = RealtimeSystem(model_path=args.model)

    if args.source == "webcam":
        system.run_webcam(camera_id=args.camera_id)
    elif os.path.isfile(args.source):
        system.run_video(args.source, output_path=args.output, display=not args.no_display)
    elif os.path.isdir(args.source):
        system.run_image_folder(args.source, output_path=args.output, display=not args.no_display)
    else:
        print(f"[ERROR] Invalid source: {args.source}")

    system.release()
