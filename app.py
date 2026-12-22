from pathlib import Path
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
