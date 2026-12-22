# Brain Tumor Recognition

Modular pipeline combining a PyTorch CNN (`MRIModel`) feature extractor with classical ML classifiers (SVM, KNN, Random Forest), 5-fold stratified cross-validation, K-means clustering, and a Streamlit dashboard.

## Leakage Prevention
- Stratified train/test split (`80/20`) before feature scaling and clustering.
- `StandardScaler` and `KMeans` are fit strictly on training embeddings.
