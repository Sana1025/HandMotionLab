"""Interactive Streamlit front end for HandMotion Lab."""

from __future__ import annotations

from pathlib import Path
import threading
import time

import av
import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer

from main import HandMemory, MODEL_PATH, PALETTE, draw_hand, get_model, open_detector


def subject_side_from_mirrored_input(label: str) -> str:
    """Convert MediaPipe's label back after the frame was mirrored for selfie view."""
    return {"Left": "Right", "Right": "Left"}.get(label, label)


class LiveHandProcessor:
    """Own a detector and per-hand display state for one browser session."""

    def __init__(self, model_path: Path, show_trail: bool, smoothing: float):
        self.detector = open_detector(model_path)
        self.hands: dict[int, HandMemory] = {}
        self.show_trail = show_trail
        self.smoothing = smoothing
        self.last_timestamp = 0
        self.frame_count = 0
        self.started_at = time.perf_counter()
        self.lock = threading.Lock()

    def __call__(self, video_frame: av.VideoFrame) -> av.VideoFrame:
        with self.lock:
            image = video_frame.to_ndarray(format="bgr24")
            image = cv2.flip(image, 1)
            height, width = image.shape[:2]

            limit = 640
            scale = min(1.0, limit / max(width, height))
            infer_image = (
                cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
                if scale < 1.0 else image
            )
            rgb = cv2.cvtColor(infer_image, cv2.COLOR_BGR2RGB)
            timestamp = max(int((time.perf_counter() - self.started_at) * 1000), self.last_timestamp + 1)
            self.last_timestamp = timestamp

            result = self.detector.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp
            )
            visible = set()
            for index, hand in enumerate(result.hand_landmarks):
                points = np.asarray([(point.x, point.y, point.z) for point in hand], dtype=np.float32)
                hand_id = index
                visible.add(hand_id)
                memory = self.hands.setdefault(hand_id, HandMemory())
                smoothed, pose = memory.update(points, (height, width), self.smoothing)
                # The selfie preview is flipped before inference. MediaPipe reverses
                # handedness for horizontally mirrored inputs, so restore subject side.
                side = subject_side_from_mirrored_input(result.handedness[index][0].category_name)
                if not self.show_trail:
                    memory.fingertip_trail.clear()
                draw_hand(image, smoothed, side, pose, memory, PALETTE[hand_id % len(PALETTE)])

            self.hands = {key: value for key, value in self.hands.items() if key in visible}
            self.frame_count += 1
            elapsed = max(time.perf_counter() - self.started_at, 1e-6)
            fps = self.frame_count / elapsed
            cv2.rectangle(image, (12, 12), (225, 48), (25, 28, 32), -1)
            cv2.putText(image, f"HANDMOTION LAB  |  {fps:.1f} FPS", (23, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
            return av.VideoFrame.from_ndarray(image, format="bgr24")


st.set_page_config(page_title="HandMotion Lab", layout="wide")
st.title("HandMotion Lab")
st.caption("Real-time hand landmarks, pose labels, and fingertip motion trail")

with st.sidebar:
    st.header("Tracking settings")
    smoothing = st.slider("Motion smoothing", 0.35, 0.90, 0.62, 0.05,
                          help="Higher values follow new hand positions faster; lower values look steadier.")
    show_trail = st.toggle("Show fingertip trail", value=True)
    st.markdown("**Recognized poses:** Open palm | Fist | Peace | Point")

st.markdown("Start the camera below. Hold your hand in view and try the poses listed in the sidebar.")
st.info("Allow camera access when your browser asks. If you run this on your own computer, video frames are processed locally. A remotely hosted app processes frames on its server.")

try:
    model_path = get_model(MODEL_PATH)
    processor = st.session_state.get("hand_processor")
    if processor is None:
        processor = LiveHandProcessor(model_path, show_trail, smoothing)
        st.session_state["hand_processor"] = processor
    else:
        processor.show_trail = show_trail
        processor.smoothing = smoothing

    webrtc_streamer(
        key="handmotion-live-camera",
        video_frame_callback=processor,
        media_stream_constraints={"video": True, "audio": False},
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        async_processing=True,
    )
except Exception as exc:
    st.error(f"Could not start hand tracking: {exc}")
    st.caption("Check the install steps, camera permission, and internet access for the first model download.")

with st.expander("How the live demo works"):
    st.write("The browser sends camera frames to the Streamlit app through WebRTC. MediaPipe estimates 21 landmarks for each visible hand. HandMotion Lab smooths landmark movement, applies geometric finger rules, votes across recent frames to stabilize the pose label, and draws the result.")

