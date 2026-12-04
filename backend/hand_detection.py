import cv2
import mediapipe as mp
from pathlib import Path

model_path = Path(__file__).parent / "hand_landmarker.task"

# Extra padding around the hand on each side as a fraction of the hand's size.
CROP_MARGIN = 0.3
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

    x_coords = [p.x * width for p in hand]
    y_coords = [p.y * height for p in hand]

    # Square crop centred on the hand so resizing to the models' square input doesn't squash it.
    center_x = (min(x_coords) + max(x_coords)) / 2
    center_y = (min(y_coords) + max(y_coords)) / 2
    hand_size = max(max(x_coords) - min(x_coords), max(y_coords) - min(y_coords))
    side = max(1, int(round(hand_size * (1 + 2 * CROP_MARGIN))))

    x_min = int(round(center_x - side / 2))
    y_min = int(round(center_y - side / 2))
    x_max = x_min + side
    y_max = y_min + side

    cropped = frame[max(0, y_min):min(height, y_max), max(0, x_min):min(width, x_max)]

    # If the square runs past the frame edge, extend the edge pixels to keep it square.
    pad_top, pad_left = max(0, -y_min), max(0, -x_min)
    pad_bottom, pad_right = max(0, y_max - height), max(0, x_max - width)
    if pad_top or pad_bottom or pad_left or pad_right:
        cropped = cv2.copyMakeBorder(
            cropped, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE
        )

    print(f"Hand crop: {side}x{side} at x={x_min}, y={y_min}")
    return cropped