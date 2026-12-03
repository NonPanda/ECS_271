"""
from flask import Flask
from flask_cors import CORS
import os

app=Flask(__name__)
CORS(app)

@app.route('/')
def index():
    return "Hello, World!"

if __name__=="__main__":
    app.run(debug=True)
"""
import io
import numpy as np
import torch
import cv2
import tempfile
from PIL import Image
from flask import Flask, jsonify, request

from flask import Flask, jsonify
from flask_cors import CORS

from CNN_model import load_cnn

app = Flask(__name__)
CORS(app)

# Load trained CNN
model, class_names, device = load_cnn()


@app.route('/')
def index():
    return "ASL Recognition Backend is Running!"


@app.route('/health')
def health():
    return jsonify({
        "status": "running",
        "model_loaded": model is not None,
        "device": str(device),
        "num_classes": len(class_names)
    })


@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        file = request.files['image']

        # Read and preprocess the image
        image = Image.open(io.BytesIO(file.read()))
        image = image.convert('L')
        image = image.resize((28, 28))

        image_array = np.array(image, dtype=np.float32) / 255.0

        # Convert image to a PyTorch tensor
        image_tensor = torch.from_numpy(image_array)
        image_tensor = image_tensor.unsqueeze(0).unsqueeze(0).to(device)

        # Make prediction
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)

            confidence, predicted_idx = probabilities.max(dim=1)

        predicted_letter = class_names[predicted_idx.item()]

        return jsonify({
            "prediction": predicted_letter,
            "confidence": round(confidence.item() * 100, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
@app.route('/process-video', methods=['POST'])
def process_video():

    if 'video' not in request.files:
        return jsonify({"error": "No video uploaded"}), 400

    video_file = request.files['video']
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
                gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
                resized = cv2.resize(
                    gray, (28, 28),
                    interpolation=cv2.INTER_AREA
                )

                image_array = resized.astype(np.float32) / 255.0

                image_tensor = torch.from_numpy(image_array)
                image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)
                image_tensor = image_tensor.to(device)

                # Predict ASL letter
                with torch.no_grad():
                    outputs = model(image_tensor)
                    probabilities = torch.softmax(outputs, dim=1)
                    confidence, predicted_idx = probabilities.max(dim=1)

                predictions.append({
                    "timestamp": round(frame_idx / fps, 2),
                    "prediction": class_names[predicted_idx.item()],
                    "confidence": round(confidence.item() * 100, 2)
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
    app.run(debug=True, use_reloader=False)
