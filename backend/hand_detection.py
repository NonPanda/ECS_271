import cv2
import mediapipe as mp
from pathlib import Path

model_path = Path(__file__).parent / "hand_landmarker.task"
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(model_path)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)
landmarker = HandLandmarker.create_from_options(options)


class HandDetectionUnavailable(RuntimeError):
    pass


def detect_hand(frame, timestamp_ms):
    if landmarker is None:
        raise HandDetectionUnavailable("Hand detection model is not available.")
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results = landmarker.detect_for_video(mp_image, timestamp_ms) 

    if not results.hand_landmarks:
        print("No hand detected.")
        return None

    hand = results.hand_landmarks[0]
    height, width, _ = frame.shape

    x_coords = [int(p.x * width) for p in hand]
    y_coords = [int(p.y * height) for p in hand]

    x_min = max(0, min(x_coords) - 20)
    x_max = min(width, max(x_coords) + 20)

    y_min = max(0, min(y_coords) - 20)
    y_max = min(height, max(y_coords) + 20)
    print(f"Hand bounding box: x_min={x_min}, x_max={x_max}, y_min={y_min}, y_max={y_max}")
    cropped = frame[y_min:y_max, x_min:x_max]
    print(f"Cropped hand image shape: {cropped.shape}")
    return cropped