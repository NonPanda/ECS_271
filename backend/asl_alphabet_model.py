import base64
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18


MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "asl_alphabet_resnet18.pth"
)


def image_to_pil(image):
    if isinstance(image, Image.Image):
        return image.convert("L")

    image_array = np.asarray(image)

    if image_array.ndim == 3:
        if image_array.shape[2] == 3:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
        elif image_array.shape[2] == 4:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError("Unsupported image channel count.")
    elif image_array.ndim != 2:
        raise ValueError("Expected a grayscale or BGR image.")

    return Image.fromarray(image_array.astype(np.uint8)).convert("L")


def build_preprocess(mean, std):
    return transforms.Compose([
        transforms.Resize(
            (224, 224),
            interpolation=transforms.InterpolationMode.BILINEAR
        ),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])


def load_asl_model(checkpoint_path=MODEL_PATH):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"ASL Alphabet checkpoint not found: {checkpoint_path}. "
            "Run train_asl_alphabet.py first."
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )
    class_names = checkpoint["class_names"]
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    preprocess = build_preprocess(checkpoint["mean"], checkpoint["std"])
    return model, class_names, device, preprocess


def predict_asl(image, model, class_names, device, preprocess):
    input_tensor = preprocess(image_to_pil(image)).unsqueeze(0).to(device)

    model.eval()
    with torch.inference_mode():
        probabilities = torch.softmax(model(input_tensor), dim=1)
        confidence, predicted_idx = probabilities.max(dim=1)

    return {
        "prediction": class_names[predicted_idx.item()],
        "confidence": round(confidence.item() * 100, 2)
    }


def model_input_preview(image):
    preview = image_to_pil(image).resize(
        (224, 224),
        resample=Image.Resampling.BILINEAR
    )
    encoded_successfully, encoded = cv2.imencode(
        ".png",
        np.asarray(preview)
    )
    if not encoded_successfully:
        return None

    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")
