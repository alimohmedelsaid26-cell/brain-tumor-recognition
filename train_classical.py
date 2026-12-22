import argparse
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
