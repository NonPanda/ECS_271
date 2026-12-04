
import base64
import binascii
import io
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from hand_detection import detect_hand
from asl_alphabet_model import (
    MODEL_PATH,
    load_asl_model,
    model_input_preview,
    predict_asl,
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path=""
)

CORS(app)

model, class_names, device, preprocess = load_asl_model(MODEL_PATH)


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")



# Hand Detection Route

@app.post("/api/detect")
def detect():
    payload = request.get_json(silent=True)
    image_data = payload.get("image") if isinstance(payload, dict) else None

    if not isinstance(image_data, str):
        return jsonify(error="Provide an image as a base64 data URL."), 400

    header, separator, encoded_image = image_data.partition(",")

    if not separator or not header.startswith("data:image/"):
        return jsonify(error="Image must be a base64 data URL."), 400

    try:
        image_bytes = base64.b64decode(encoded_image, validate=True)
    except (binascii.Error, ValueError):
        return jsonify(error="Image data is not valid base64."), 400

    frame = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if frame is None:
        return jsonify(error="Image data could not be decoded."), 400

    try:
        timestamp_ms = int(time.time() * 1000)
        hand = detect_hand(frame, timestamp_ms)

    except Exception as error:
        return jsonify(error=f"Hand detection failed: {str(error)}"), 500

    if hand is None:
        return jsonify(hand_detected=False, crop=None, classifier=None)

    encoded_crop_successfully, encoded_crop = cv2.imencode(".jpg", hand)

    if not encoded_crop_successfully:
        return jsonify(error="Could not encode the detected hand image."), 500

    crop_data = base64.b64encode(encoded_crop).decode("ascii")
    
    try:
        classifier_result = predict_asl(
            hand, model, class_names, device, preprocess
        )
    except Exception as error:
        return jsonify(error=f"Prediction failed: {str(error)}"), 500

    return jsonify(
        hand_detected=True,
        crop=f"data:image/jpeg;base64,{crop_data}",
        model_input=model_input_preview(hand),
        classifier=classifier_result,
        prediction=classifier_result["prediction"],
        confidence=classifier_result["confidence"]
    )

# Model Health Check
@app.route("/health")
def health():
    return jsonify({
        "status": "running",
        "model_loaded": model is not None,
        "model": MODEL_PATH,
        "device": str(device),
        "num_classes": len(class_names),
    })


# Image Prediction Route

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        file = request.files["image"]
        image = Image.open(io.BytesIO(file.read()))

        result = predict_asl(image, model, class_names, device, preprocess)
        return jsonify({
            "classifier": result,
            "prediction": result["prediction"],
            "confidence": result["confidence"]
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# Video Processing Route

@app.route("/process-video", methods=["POST"])
def process_video():
    if "video" not in request.files:
        return jsonify({"error": "No video uploaded"}), 400

    video_file = request.files["video"]
    temp_path = None
    cap = None

    try:
        # Save uploaded video temporarily
        suffix = os.path.splitext(video_file.filename or "")[1] or ".mp4"

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
            temp_path = temp.name

        video_file.save(temp_path)

        # Open video
        cap = cv2.VideoCapture(temp_path)

        if not cap.isOpened():
            return jsonify({"error": "Could not open video"}), 400

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not fps or fps <= 0:
            fps = 30

        # Sample approximately one frame per second
        frame_interval = max(1, round(fps))

        predictions = []
        sampled_frames = 0
        frame_idx = 0

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            if frame_idx % frame_interval == 0:

                timestamp_ms = int(time.time() * 1000)
                hand = detect_hand(frame, timestamp_ms)
                classifier_result = None
                if hand is not None:
                    classifier_result = predict_asl(
                        hand, model, class_names, device, preprocess
                    )
                predictions.append({
                    "timestamp": round(frame_idx / fps, 2),
                    "hand_detected": hand is not None,
                    "classifier": classifier_result,
                    "prediction": (
                        classifier_result["prediction"]
                        if classifier_result else None
                    ),
                    "confidence": (
                        classifier_result["confidence"]
                        if classifier_result else None
                    )
                })
                sampled_frames += 1

            frame_idx += 1

        if sampled_frames == 0:
            return jsonify({"error": "No frames could be processed"}), 400

        return jsonify({
            "frames_processed": sampled_frames,
            "predictions": predictions
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        if cap is not None:
            cap.release()

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)




if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", 5000)), debug=True, use_reloader=False)
