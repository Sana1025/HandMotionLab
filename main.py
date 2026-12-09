"""Webcam hand tracking with landmark-based pose labels."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
import sys
import time
import urllib.request

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# MediaPipe's 21-point hand layout, connected as palm and finger chains.
LINKS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)
FINGERS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
PALETTE = ((70, 235, 180), (230, 160, 255))


def get_model(path: Path) -> Path:
    """Download the official task bundle if it is not already present."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 1_000_000:
        return path

    temporary = path.with_suffix(".download")
    print("Downloading the MediaPipe hand landmark model (one time)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, temporary)
        if temporary.stat().st_size < 1_000_000:
            raise RuntimeError("The downloaded model file looks incomplete.")
        temporary.replace(path)
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download the model. Check your internet connection or "
            f"download it manually from {MODEL_URL} and save it to {path}."
        ) from exc
    return path


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return the angle ABC in degrees, handling nearly-zero vectors."""
    first, second = a - b, c - b
    divisor = np.linalg.norm(first) * np.linalg.norm(second)
    if divisor < 1e-8:
        return 0.0
    cosine = np.clip(np.dot(first, second) / divisor, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def fingers_extended(points: np.ndarray) -> list[bool]:
    """Estimate whether each non-thumb finger is extended."""
    result = []
    for mcp, pip, tip in FINGERS:
        bend = joint_angle(points[mcp], points[pip], points[tip])
        # Tip farther from the wrist than the middle joint is a second cue.
        reach = np.linalg.norm(points[tip] - points[0])
        base_reach = np.linalg.norm(points[pip] - points[0])
        result.append(bend > 150 and reach > base_reach * 1.08)
    return result


def classify_pose(points: np.ndarray) -> str:
    """Classify a hand from normalized landmark geometry."""
    if points.shape != (21, 3) or not np.isfinite(points).all():
        return "Hand"

    extended = fingers_extended(points)
    palm_width = max(np.linalg.norm(points[5] - points[17]), 1e-6)
    thumb_span = np.linalg.norm(points[4] - points[5]) / palm_width
    thumb_open = thumb_span > 0.72

    if all(extended) and thumb_open:
        return "Open palm"
    if extended[0] and extended[1] and not extended[2] and not extended[3]:
        gap = np.linalg.norm(points[8] - points[12]) / palm_width
        if gap > 0.28:
            return "Peace"
    if extended[0] and not any(extended[1:]):
        return "Point"
    if not any(extended) and thumb_span < 0.95:
        return "Fist"
    return "Hand"


@dataclass
class HandMemory:
    """Per-hand state used to smooth landmark positions and pose labels."""
    landmarks: np.ndarray | None = None
    pose_votes: deque[str] = field(default_factory=lambda: deque(maxlen=7))
    fingertip_trail: deque[tuple[int, int]] = field(default_factory=lambda: deque(maxlen=24))

    def update(self, points: np.ndarray, image_size: tuple[int, int], smoothing: float = 0.62) -> tuple[np.ndarray, str]:
        if self.landmarks is None:
            self.landmarks = points.copy()
        else:
            # EMA smoothing reduces small frame-to-frame jumps.
            self.landmarks = smoothing * points + (1.0 - smoothing) * self.landmarks

        pose = classify_pose(self.landmarks)
        self.pose_votes.append(pose)
        counts = Counter(self.pose_votes)
        stable_pose, votes = counts.most_common(1)[0]
        if votes < 4:
            stable_pose = "Hand"

        height, width = image_size
        tip_x = int(np.clip(self.landmarks[8, 0] * width, 0, width - 1))
        tip_y = int(np.clip(self.landmarks[8, 1] * height, 0, height - 1))
        self.fingertip_trail.append((tip_x, tip_y))
        return self.landmarks, stable_pose


def draw_label(frame: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, 0.55, 2)
    x = max(8, min(x, frame.shape[1] - tw - 20))
    y = max(th + 14, min(y, frame.shape[0] - baseline - 8))
    cv2.rectangle(frame, (x - 8, y - th - 10), (x + tw + 8, y + baseline + 5), (25, 28, 32), -1)
    cv2.putText(frame, text, (x, y), font, 0.55, color, 2, cv2.LINE_AA)


def draw_hand(frame: np.ndarray, points: np.ndarray, handedness: str, pose: str, memory: HandMemory, color: tuple[int, int, int]) -> None:
    height, width = frame.shape[:2]
    pixels = np.column_stack((points[:, 0] * width, points[:, 1] * height))
    pixels = np.rint(pixels).astype(np.int32)
    pixels[:, 0] = np.clip(pixels[:, 0], 0, width - 1)
    pixels[:, 1] = np.clip(pixels[:, 1], 0, height - 1)

    trail = list(memory.fingertip_trail)
    for index in range(1, len(trail)):
        thickness = max(1, int(1 + 4 * index / len(trail)))
        cv2.line(frame, trail[index - 1], trail[index], (255, 220, 90), thickness, cv2.LINE_AA)

    for start, end in LINKS:
        cv2.line(frame, tuple(pixels[start]), tuple(pixels[end]), (30, 32, 37), 6, cv2.LINE_AA)
        cv2.line(frame, tuple(pixels[start]), tuple(pixels[end]), color, 2, cv2.LINE_AA)
    for x, y in pixels:
        cv2.circle(frame, (x, y), 4, (20, 22, 27), -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 2, color, -1, cv2.LINE_AA)

    low = pixels.min(axis=0)
    high = pixels.max(axis=0)
    draw_label(frame, f"{handedness} hand  |  {pose}", (int(low[0]), int(low[1]) - 12), color)


def open_detector(model_path: Path, confidence: float = 0.55):
    import mediapipe as mp

    settings = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=confidence,
        min_hand_presence_confidence=confidence,
        min_tracking_confidence=confidence,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(settings)


def run() -> int:
    parser = argparse.ArgumentParser(description="Track hands and recognize simple hand poses")
    parser.add_argument("--camera", type=int, default=0, help="webcam device number (default: 0)")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="path to a MediaPipe .task model")
    args = parser.parse_args()

    camera = None
    try:
        import mediapipe as mp

        with open_detector(get_model(args.model)) as detector:
            camera = cv2.VideoCapture(args.camera)
            if not camera.isOpened():
                raise RuntimeError(f"Could not open camera {args.camera}. Close other camera apps or try --camera 1.")
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            states: dict[int, HandMemory] = {}
            started = time.perf_counter()
            previous = started
            fps = 0.0
            frame_number = 0
            print("HandMotion Lab is running. Press Q or Esc to quit.")

            while True:
                ok, frame = camera.read()
                if not ok or frame is None:
                    raise RuntimeError("Camera frame could not be read. Check camera permission and connection.")
                frame_number += 1
                timestamp_ms = int((time.perf_counter() - started) * 1000)

                # Mirror the view so moving your hand feels natural.
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                scale = min(1.0, 640 / max(w, h))
                infer_frame = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame
                rgb = cv2.cvtColor(infer_frame, cv2.COLOR_BGR2RGB)
                result = detector.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
                )

                visible_ids: set[int] = set()
                for index, hand in enumerate(result.hand_landmarks):
                    # MediaPipe gives hand landmarks in the mirrored frame coordinates.
                    points = np.asarray([(point.x, point.y, point.z) for point in hand], dtype=np.float32)
                    track_id = index
                    visible_ids.add(track_id)
                    memory = states.setdefault(track_id, HandMemory())
                    smoothed, pose = memory.update(points, (h, w))
                    side = result.handedness[index][0].category_name
                    draw_hand(frame, smoothed, side, pose, memory, PALETTE[track_id % len(PALETTE)])

                states = {key: value for key, value in states.items() if key in visible_ids}
                now = time.perf_counter()
                instant_fps = 1.0 / max(now - previous, 1e-6)
                fps = instant_fps if fps == 0.0 else 0.88 * fps + 0.12 * instant_fps
                previous = now

                draw_label(frame, "HANDMOTION LAB", (18, 34), (245, 245, 245))
                draw_label(frame, f"{len(visible_ids)} hand(s)  |  {fps:4.1f} FPS", (18, h - 24), (245, 245, 245))
                cv2.imshow("HandMotion Lab", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break

    except KeyboardInterrupt:
        return 0
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error) as exc:
        print(f"HandMotion Lab: {exc}", file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(run())

