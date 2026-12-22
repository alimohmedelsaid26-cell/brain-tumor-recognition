from pathlib import Path

files = {}

files[".gitignore"] = """__pycache__/
*.py[cod]
artifacts/
*.pth
*.joblib
*.npz
.env
"""

files["requirements.txt"] = """torch
torchvision
numpy
pandas
scikit-learn
joblib
pillow
streamlit
"""

files["model.py"] = """from pathlib import Path
import torch
import torch.nn as nn


class MRIModel(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(512, 1024, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((7, 7)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(7 * 7 * 1024, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def load_trained_model(weights_path: str | Path, num_classes: int = 2, device: str | None = None):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    loaded = torch.load(weights_path, map_location=dev, weights_only=False)
    if isinstance(loaded, nn.Module):
        model = loaded.to(dev)
    else:
        model = MRIModel(in_channels=3, num_classes=num_classes).to(dev)
        model.load_state_dict(loaded)
    model.eval()
    return model, dev
"""

files["features.py"] = """import numpy as np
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
"""

files["train_classical.py"] = """import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from features import eval_transform, extract_cnn_embeddings
from model import load_trained_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--weights", default="artifacts/mri_model_best.pth")
    parser.add_argument("--out-dir", default="artifacts")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_ds = datasets.ImageFolder(root=args.data_root)
    classes = base_ds.classes
    indices = np.arange(len(base_ds))
    targets = np.array(base_ds.targets)

    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, stratify=targets, random_state=42
    )

    train_ds = Subset(datasets.ImageFolder(root=args.data_root, transform=eval_transform), train_idx.tolist())
    test_ds = Subset(datasets.ImageFolder(root=args.data_root, transform=eval_transform), test_idx.tolist())

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    cnn_model, device = load_trained_model(args.weights, num_classes=len(classes))
    X_train, y_train = extract_cnn_embeddings(cnn_model, train_loader, device)
    X_test, y_test = extract_cnn_embeddings(cnn_model, test_loader, device)

    models = {
        "SVM_RBF": Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", C=1.0, probability=True, random_state=42))]),
        "KNN_5": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))]),
        "RandomForest": Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=200, random_state=42))]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    summary = []
    fitted = {}

    for name, pipe in models.items():
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_weighted").mean()
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        fitted[name] = pipe

        summary.append({
            "model": name,
            "cv_f1_weighted": round(float(cv_f1), 4),
            "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "test_precision": round(float(precision_score(y_test, preds, average="weighted", zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_test, preds, average="weighted", zero_division=0)), 4),
            "test_f1": round(float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        })

    km_scaler = StandardScaler().fit(X_train)
    X_train_scaled = km_scaler.transform(X_train)
    X_test_scaled = km_scaler.transform(X_test)

    kmeans = KMeans(n_clusters=len(classes), random_state=42, n_init=10).fit(X_train_scaled)
    test_clusters = kmeans.predict(X_test_scaled)
    sil_score = silhouette_score(X_test_scaled, test_clusters) if len(set(test_clusters)) > 1 else -1.0

    train_paths = [base_ds.samples[i][0] for i in train_idx]

    joblib.dump({"models": fitted, "classes": classes, "km_scaler": km_scaler, "kmeans": kmeans}, out_dir / "models.joblib")
    np.savez_compressed(
        out_dir / "index.npz",
        X_train_norm=X_train_scaled,
        y_train=y_train,
        train_paths=np.array(train_paths),
        silhouette_test=np.array([sil_score]),
    )

    df_summary = pd.DataFrame([{k: v for k, v in row.items() if k != "confusion_matrix"} for row in summary])
    print(df_summary.to_string(index=False))
    print(f"K-means Test Silhouette Score: {sil_score:.4f}")

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
"""

files["app.py"] = """from pathlib import Path
import joblib
import numpy as np
import streamlit as st
import torch
from PIL import Image

from features import eval_transform, extract_single_image_embedding
from model import load_trained_model

st.set_page_config(page_title="Brain Tumor Recognition", layout="wide")
st.title("Brain Tumor Recognition — Classical ML + Deep Learning + K-means")

artifacts_dir = Path("artifacts")
bundle_path = artifacts_dir / "models.joblib"
index_path = artifacts_dir / "index.npz"
weights_path = artifacts_dir / "mri_model_best.pth"

if not (bundle_path.exists() and index_path.exists() and weights_path.exists()):
    st.error("ملفات artifacts غير مكتملة. شغّل التدريب ثم train_classical.py أولاً.")
    st.stop()

bundle = joblib.load(bundle_path)
index_data = np.load(index_path)
classes = bundle["classes"]
models = bundle["models"]
km_scaler = bundle["km_scaler"]
kmeans = bundle["kmeans"]

cnn_model, device = load_trained_model(weights_path, num_classes=len(classes))

uploaded = st.file_uploader("ارفع صورة أشعة (JPG/PNG)", type=["jpg", "jpeg", "png"])
if uploaded:
    img = Image.open(uploaded)
    col_img, col_res = st.columns([1, 1.4])

    with col_img:
        st.image(img, caption="الصورة المرفوعة", use_container_width=True)

    emb = extract_single_image_embedding(cnn_model, img, device)
    emb_km = km_scaler.transform(emb)
    cluster_id = int(kmeans.predict(emb_km)[0])

    with torch.inference_mode():
        logits = cnn_model(eval_transform(img.convert("RGB")).unsqueeze(0).to(device))
        cnn_pred = int(logits.argmax(dim=1).item())

    preds_map = {"CNN": cnn_pred}
    for name, pipe in models.items():
        preds_map[name] = int(pipe.predict(emb)[0])

    agreement = sum(v == cnn_pred for v in preds_map.values()) / len(preds_map) * 100.0

    with col_res:
        st.subheader("نتائج التصنيف والتجميع")
        st.metric("K-means Cluster", f"Cluster {cluster_id}")
        st.metric("Model Agreement", f"{agreement:.0f}%")
        for name, pred_idx in preds_map.items():
            st.write(f"- **{name}**: {classes[pred_idx]}")

    st.subheader("أقرب صور مشابهة من قاعدة التدريب")
    X_train_norm = index_data["X_train_norm"]
    y_train = index_data["y_train"]
    train_paths = index_data["train_paths"]

    dists = np.linalg.norm(X_train_norm - emb_km, axis=1)
    top_idx = np.argsort(dists)[:4]

    cols = st.columns(4)
    for c, idx in zip(cols, top_idx):
        p = Path(str(train_paths[idx]))
        with c:
            if p.exists():
                st.image(Image.open(p), caption=f"{classes[int(y_train[idx])]} | d={dists[idx]:.2f}", use_container_width=True)
            else:
                st.write(f"{classes[int(y_train[idx])]} | d={dists[idx]:.2f}")
"""

files["README.md"] = """# Brain Tumor Recognition

Modular pipeline combining a PyTorch CNN (`MRIModel`) feature extractor with classical ML classifiers (SVM, KNN, Random Forest), 5-fold stratified cross-validation, K-means clustering, and a Streamlit dashboard.

## Leakage Prevention
- Stratified train/test split (`80/20`) before feature scaling and clustering.
- `StandardScaler` and `KMeans` are fit strictly on training embeddings.
"""

for name, content in files.items():
    Path(name).write_text(content, encoding="utf-8")
    print(f"Wrote {name} ({Path(name).stat().st_size} bytes)")