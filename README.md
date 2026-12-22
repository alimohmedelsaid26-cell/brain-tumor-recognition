# Brain Tumor Recognition

Modular pipeline combining a PyTorch CNN (`MRIModel`) feature extractor with classical ML classifiers (SVM, KNN, Random Forest), 5-fold stratified cross-validation, K-means clustering, and a Streamlit dashboard.

## Leakage Prevention
- Stratified train/test split (`80/20`) before feature scaling and clustering.
- `StandardScaler` and `KMeans` are fit strictly on training embeddings.

## Scope & Domain Constraint
This pipeline and Streamlit application (`app.py`) are strictly trained, validated, and supported for **Brain Tumor MRI** scans (`Healthy` vs. `Tumor`). **CT scans are not supported** and can cause domain shift or degraded predictions.

## Final Evaluation Results
| Model / Method | Metric | Score |
| :--- | :--- | :--- |
| PyTorch CNN (`mri_model_best.pth`) | Validation Accuracy | `0.957` |
| `RandomForest` | Test Accuracy | `98.6%` |
| `SVM_RBF` | Test Accuracy | `97.8%` |
| `KNN_5` | Test Accuracy | `97.6%` |
| K-Means Clustering | Silhouette Score | `0.2881` |

## Artifacts & Reproducibility
Trained artifacts generated in Kaggle (`Version #1`, GPU T4 x2) are stored under `/kaggle/working/brain-tumor-recognition/artifacts/` (`mri_model_best.pth`, `models.joblib`, `index.npz`, `metrics.json`). Large binary weights and index files are excluded from Git via `.gitignore`.
