import torch
import torch.nn as nn
import os


# CNN architecture (must match the Kaggle model)
class CNN(nn.Module):
    def __init__(self, num_classes=24):
        super(CNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# Load trained model
def load_cnn():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint_path = os.path.join(
        os.path.dirname(__file__),
        "asl_cnn_bundle.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model = CNN(num_classes=len(checkpoint["class_names"]))

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()

    class_names = checkpoint["class_names"]

    print("CNN loaded successfully!")
    print("Device:", device)
    print("Classes:", class_names)

    return model, class_names, device
