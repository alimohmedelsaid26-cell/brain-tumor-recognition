import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


def extract_cnn_embeddings(model: nn.Module, loader, device: torch.device):
    model.eval()
    backbone = nn.Sequential(model.features, model.classifier[:-1]).to(device)
    feats, targets = [], []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            emb = backbone(images).cpu().numpy()
            feats.append(emb)
            targets.append(labels.numpy())

    return np.vstack(feats), np.concatenate(targets)


def extract_single_image_embedding(model: nn.Module, image: Image.Image, device: torch.device) -> np.ndarray:
    model.eval()
    backbone = nn.Sequential(model.features, model.classifier[:-1]).to(device)
    tensor = eval_transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        emb = backbone(tensor).cpu().numpy()
    return emb
