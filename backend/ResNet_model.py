import os
import torch
import torch.nn as nn
import numpy as np

from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18


# Locate the compressed checkpoint in the same directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_PATH = os.path.join(
    BASE_DIR, "resnet18_asl_bundle_fp16.pth"
)


def load_resnet_model(checkpoint_path=CHECKPOINT_PATH):
    """Load the trained ResNet18 model and its class information."""

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"ResNet18 checkpoint not found: {checkpoint_path}"
        )

    # Load checkpoint on CPU
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    # Recreate the ResNet18 architecture
    model = resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(class_names)
    )

    # Convert saved FP16 weights back to FP32
    state_dict = {
        key: value.float() if value.is_floating_point() else value
        for key, value in checkpoint["model_state_dict"].items()
    }

    # Load trained weights
    model.load_state_dict(state_dict)

    model = model.to(device)
    model.eval()

    # Match the evaluation preprocessing used during training
    mean = checkpoint["mean"]
    std = checkpoint["std"]

    preprocess = transforms.Compose([
        transforms.Resize(
            (224, 224),
            interpolation=transforms.InterpolationMode.BILINEAR
        ),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    return model, class_names, device, preprocess


def predict_resnet(image, model, class_names, device, preprocess):
    """
    Predict an ASL letter from a grayscale image or OpenCV BGR crop.

    The input should be cropped and preprocessed to resemble
    the Sign Language MNIST images.
    """

    if isinstance(image, Image.Image):
        pil_image = image.convert("L")

    else:
        image = np.asarray(image)

        if image.ndim == 3:
            import cv2

            if image.shape[2] == 3:
                image = cv2.cvtColor(
                    image, cv2.COLOR_BGR2GRAY
                )

            elif image.shape[2] == 4:
                image = cv2.cvtColor(
                    image, cv2.COLOR_BGRA2GRAY
                )

            else:
                raise ValueError(
                    "Unsupported image channel count."
                )

        if image.ndim != 2:
            raise ValueError(
                "Expected a grayscale image or BGR color image."
            )

        pil_image = Image.fromarray(
            image.astype(np.uint8)
        )

    # The model was trained on 28x28 Sign MNIST images enlarged to 224x224,
    # so shrink to 28x28 first before enlarging to match blurry detail of models training
    if pil_image.size != (28, 28):
        pil_image = pil_image.resize((28, 28), Image.Resampling.BOX)

    # Apply preprocessing and add batch dimension
    input_tensor = preprocess(pil_image).unsqueeze(0)
    input_tensor = input_tensor.to(device)

    model.eval()

    with torch.inference_mode():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_idx = torch.max(
            probabilities, dim=1
        )

    predicted_idx = predicted_idx.item()

    return {
        "letter": class_names[predicted_idx],
        "confidence": confidence.item()
    }
