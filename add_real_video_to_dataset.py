import os
import csv
import cv2
import numpy as np
from tqdm import tqdm

from setup_dataset import FRAMES_DIR, TELEMETRY_FILE, download_or_generate_dataset
from ENGINES.vision_engine import VisionEngine


def append_real_video_to_dataset(
    video_path="project_video.mp4",
    max_frames=600,
    frame_stride=2,
    assumed_speed_kmh=70.0,
):
    if not os.path.exists(TELEMETRY_FILE):
        download_or_generate_dataset(num_frames=600)

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Could not find '{video_path}'. Place your .mp4 in the project root.")

    # Find the next available frame_id in telemetry.csv
    with open(TELEMETRY_FILE, "r") as f:
        existing_rows = list(csv.DictReader(f))
    start_id = len(existing_rows)

    cap = cv2.VideoCapture(video_path)
    vision = VisionEngine()

    raw_frames = []
    raw_dists = []
    raw_idx = 0

    print(f"[Pseudo-Labeling] Extracting up to {max_frames} frames from '{video_path}'...")
    while cap.isOpened() and len(raw_frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if raw_idx % frame_stride == 0:
            small = cv2.resize(frame, (320, 180))
            est = vision.process_frame(small, gt_hint=None)["estimated_distance_m"]
            raw_frames.append(small)
            raw_dists.append(est)
        raw_idx += 1
    cap.release()

    if not raw_frames:
        raise RuntimeError("No frames decoded from video.")

    # Smooth pseudo-labeled distances with a 7-frame moving average to remove jitter
    kernel = np.ones(7) / 7.0
    smooth_dists = np.convolve(raw_dists, kernel, mode="same")
    # Fix edge padding from convolution
    smooth_dists[:3] = raw_dists[:3]
    smooth_dists[-3:] = raw_dists[-3:]

    print(f"[Appending] Saving {len(raw_frames)} real frames starting at frame_{start_id:04d}.jpg...")
    with open(TELEMETRY_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        for i, frame in enumerate(tqdm(raw_frames, desc="Appending Real Data")):
            frame_id = start_id + i
            dist = float(np.clip(smooth_dists[i], 8.0, 60.0))

            # Estimate longitudinal deceleration proxy from closing rate
            if i > 0:
                closing_rate = (smooth_dists[i] - smooth_dists[i - 1]) / (0.05 * frame_stride)
                accel = float(np.clip(closing_rate * 0.25, -4.0, 2.0))
            else:
                accel = 0.0

            ttc = dist / max(assumed_speed_kmh / 3.6, 0.1)
            hazard = 1 if (ttc < 1.2 or dist < 20.0 or accel <= -2.5) else 0
            steering = float(np.random.normal(0.0, 1.5))

            cv2.imwrite(os.path.join(FRAMES_DIR, f"frame_{frame_id:04d}.jpg"), frame)
            writer.writerow([
                frame_id,
                round(assumed_speed_kmh, 2),
                round(steering, 2),
                round(accel, 2),
                round(dist, 2),
                hazard,
            ])

    print(f"[Done] Dataset now has {start_id + len(raw_frames)} total frames (synthetic + real).")


if __name__ == "__main__":
    append_real_video_to_dataset("project_video.mp4", max_frames=600, frame_stride=2)