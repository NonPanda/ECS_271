
import base64
import binascii
import io
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from hand_detection import detect_hand
from CNN_model import load_cnn
from ResNet_model import load_resnet_model, predict_resnet



FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path=""
)

CORS(app)

model, class_names, device = load_cnn()
resnet_model, resnet_class_names, resnet_device, resnet_preprocess = (
    load_resnet_model()
)


# CNN Prediction Function

def cnn_input_image(image):
    """Convert an image to the 28x28 grayscale array the CNN takes."""
    if isinstance(image, Image.Image):
        gray = np.array(
            image.convert("L").resize((28, 28)),
            dtype=np.uint8
        )

    else:
        image = np.asarray(image)

        if image.ndim == 3:
            if image.shape[2] == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            elif image.shape[2] == 4:
                gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
            else:
                raise ValueError("Unsupported image channel count.")

        elif image.ndim == 2:
            gray = image

        else:
            raise ValueError("Invalid image dimensions.")

        gray = cv2.resize(
            gray,
            (28, 28),
            interpolation=cv2.INTER_AREA
        )

    return gray


def cnn_input_preview(image, size=168):
    """Data URL of the CNN's 28x28 input, enlarged with visible pixels."""
    enlarged = cv2.resize(cnn_input_image(image), (size, size), interpolation=cv2.INTER_NEAREST)
    encoded_successfully, encoded = cv2.imencode(".png", enlarged)
    if not encoded_successfully:
        return None
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def predict_cnn(image):
    gray = cnn_input_image(image)
    image_array = gray.astype(np.float32) / 255.0

    image_tensor = torch.from_numpy(image_array)
    image_tensor = image_tensor.unsqueeze(0).unsqueeze(0).to(device)

    model.eval()

    with torch.inference_mode():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = probabilities.max(dim=1)

    return {
        "prediction": class_names[predicted_idx.item()],
        "confidence": round(confidence.item() * 100, 2)
    }


# ResNet18 Prediction Function

def predict_with_resnet(image):
    result = predict_resnet(
        image,
        resnet_model,
        resnet_class_names,
        resnet_device,
        resnet_preprocess
    )

    return {
        "prediction": result["letter"],
        "confidence": round(result["confidence"] * 100, 2)
    }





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
        return jsonify(hand_detected=False, crop=None)

    encoded_crop_successfully, encoded_crop = cv2.imencode(".jpg", hand)

    if not encoded_crop_successfully:
        return jsonify(error="Could not encode the detected hand image."), 500

    crop_data = base64.b64encode(encoded_crop).decode("ascii")
    
    try:
        # CNN prediction
        cnn_result = predict_cnn(hand)
    
        # ResNet18 prediction
        resnet_result = predict_with_resnet(hand)
    
    except Exception as error:
        return jsonify(error=f"Prediction failed: {str(error)}"), 500
    
    return jsonify(
        hand_detected=True,
        crop=f"data:image/jpeg;base64,{crop_data}",
        model_input=cnn_input_preview(hand),
        cnn=cnn_result,
        resnet=resnet_result
    )

# Model Health Check
@app.route("/health")
def health():
    return jsonify({
        "status": "running",
        "model_loaded": model is not None,
        "device": str(device),
        "num_classes": len(class_names),
        "resnet_model_loaded": resnet_model is not None,
        "resnet_device": str(resnet_device),
        "resnet_num_classes": len(resnet_class_names)
    })


# Image Prediction Route (CNN + ResNet18)

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        file = request.files["image"]
        image = Image.open(io.BytesIO(file.read()))

        # CNN prediction
        cnn_result = predict_cnn(image)

        # ResNet18 prediction
        resnet_result = predict_with_resnet(image)

        return jsonify({
            "cnn": cnn_result,
            "resnet": resnet_result,
            "prediction": cnn_result["prediction"],
            "confidence": cnn_result["confidence"]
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
        frame_idx = 0

        while len(predictions) < 30:
            ret, frame = cap.read()

            if not ret:
                break

            if frame_idx % frame_interval == 0:

                # Crop a square from the center of the frame
                height, width = frame.shape[:2]
                side = min(height, width)

                x_start = (width - side) // 2
                y_start = (height - side) // 2

                cropped = frame[
                    y_start:y_start + side,
                    x_start:x_start + side
                ]

                # Preprocess frame
                # CNN prediction
                cnn_result = predict_cnn(cropped)
                
                # ResNet18 prediction
                resnet_result = predict_with_resnet(cropped)
                
                predictions.append({
                    "timestamp": round(frame_idx / fps, 2),
                    "cnn": cnn_result,
                    "resnet": resnet_result,
                
                    # Preserve the original CNN response fields
                    "prediction": cnn_result["prediction"],
                    "confidence": cnn_result["confidence"]
                })

            frame_idx += 1

        if not predictions:
            return jsonify({"error": "No frames could be processed"}), 400

        return jsonify({
            "frames_processed": len(predictions),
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
