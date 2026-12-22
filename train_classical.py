from pathlib import Path

import torch
import torch.nn as nn


class MRIModel(nn.Module):

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2
    ):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                in_channels, 32,
                kernel_size=3, padding=1
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                32, 64,
                kernel_size=3, padding=1
            ),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),

            nn.Conv2d(
                64, 128,
                kernel_size=3, padding=1
            ),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),

            nn.Conv2d(
                128, 256,
                kernel_size=3, padding=1
            ),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),

            nn.Conv2d(
                256, 512,
                kernel_size=3, padding=1
            ),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),

            nn.Conv2d(
                512, 1024,
                kernel_size=3, padding=1
            ),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((7, 7)),
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                7 * 7 * 1024,
                256
            ),

            nn.ReLU(inplace=True),

            nn.Dropout(0.5),

            nn.Linear(256, num_classes),
        )

    def forward(self, x):

        x = self.features(x)

        return self.classifier(x)


def load_trained_model(
    weights_path,
    num_classes=2,
    device=None
):

    weights_path = Path(weights_path)

    if not weights_path.exists():

        raise FileNotFoundError(
            f"Model weights not found: {weights_path}"
        )

    device = torch.device(
        device or (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    )

    loaded = torch.load(
        weights_path,
        map_location=device,
        weights_only=False
    )

    if isinstance(loaded, nn.Module):

        model = loaded.to(device)

    else:

        model = MRIModel(
            in_channels=3,
            num_classes=num_classes
        ).to(device)

        if isinstance(loaded, dict):

            if "state_dict" in loaded:

                loaded = loaded["state_dict"]

            elif "model_state_dict" in loaded:

                loaded = loaded["model_state_dict"]

        model.load_state_dict(loaded)

    model.eval()

    return model, device


def save_model(model, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        model.state_dict(),
        output_path
    )
