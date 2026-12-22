import numpy as np
import torch
import torch.nn as nn

from PIL import Image
from torchvision import transforms


IMG_SIZE = 224

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# Image preprocessing
eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


def create_feature_extractor(model, device):
    """
    Extract 256-dimensional features from CNN.
    Remove the final classification layer.
    """
    model.eval()

    extractor = nn.Sequential(
        model.features,
        *list(model.classifier.children())[:-1]
    ).to(device)

    extractor.eval()
    return extractor


def extract_cnn_embeddings(
    model,
    loader,
    device,
    extractor=None
):
    """
    Extract CNN features for a complete dataset.
    """

    if extractor is None:
        extractor = create_feature_extractor(model, device)

    features = []
    targets = []

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(
                device,
                non_blocking=True
            )

            embeddings = extractor(images)

            features.append(
                embeddings.cpu().numpy()
            )

            targets.append(
                labels.numpy()
            )

    if not features:
        raise ValueError("No images were available for feature extraction.")

    return (
        np.concatenate(features, axis=0),
        np.concatenate(targets, axis=0)
    )


def extract_single_image_embedding(
    model,
    image: Image.Image,
    device,
    extractor=None
):
    """
    Extract features from one uploaded MRI image.
    """

    if extractor is None:
        extractor = create_feature_extractor(model, device)

    image = image.convert("RGB")

    tensor = eval_transform(image)

    tensor = tensor.unsqueeze(0).to(device)

    with torch.inference_mode():

        embedding = extractor(tensor)

    return embedding.cpu().numpy()
