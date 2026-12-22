# 🧠 Brain Tumor Recognition

A modular Machine Learning and Deep Learning pipeline for Brain Tumor Recognition using Brain MRI images. The project combines a PyTorch-based Convolutional Neural Network (CNN) for feature extraction with multiple classical Machine Learning algorithms for classification and clustering.

## 📌 Project Overview

This project aims to classify Brain MRI images into two categories:

- **Healthy:** Brain MRI without a tumor.
- **Tumor:** Brain MRI containing a tumor.

The system provides an end-to-end pipeline covering data preprocessing, feature extraction, normalization, classification, clustering, model evaluation, and interactive prediction through a Streamlit dashboard.

## 🚀 Key Features

- **Data Preprocessing:** Image cleaning, resizing, and preparation.
- **Feature Extraction:** Deep feature extraction using a PyTorch CNN (`MRIModel`).
- **Data Normalization:** Feature scaling using StandardScaler.
- **Classification:** Multiple Machine Learning classifiers.
- **Clustering:** Unsupervised learning using K-Means.
- **Model Evaluation:** Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.
- **Cross-Validation:** 5-Fold Stratified Cross-Validation.
- **Interactive Dashboard:** Streamlit application for uploading MRI images and obtaining predictions.
- **Visualization:** PCA visualization and Grad-CAM explainability.
- **Batch Prediction:** Support for predicting multiple images and exporting results.

## 🏗️ Project Architecture

The project follows a modular architecture:

1. **CNN Feature Extractor:** Extracts meaningful features from Brain MRI images using PyTorch.
2. **Feature Processing:** Applies preprocessing and feature scaling.
3. **Classification Models:** Uses classical ML algorithms to classify extracted features.
4. **Clustering:** Applies K-Means to explore patterns in the extracted features.
5. **Evaluation:** Compares model performance using multiple evaluation metrics.
6. **Deployment:** Provides an interactive Streamlit dashboard through `app.py`.

## 🤖 Machine Learning Algorithms

The project implements the following algorithms:

| Algorithm | Purpose |
|---|---|
| CNN (PyTorch) | Deep Feature Extraction |
| SVM (RBF) | Classification |
| KNN | Classification |
| Random Forest | Classification |
| Extra Trees | Classification |
| Logistic Regression | Classification |
| Naive Bayes | Classification |
| K-Means | Unsupervised Clustering |

## 🔒 Leakage Prevention

To ensure reliable evaluation and prevent data leakage, the pipeline follows these practices:

- Uses a stratified 80/20 train/test split.
- Splits the dataset before fitting feature scaling and clustering components.
- Fits `StandardScaler` using training embeddings only.
- Fits `K-Means` using training embeddings only.
- Keeps the test set separate from model fitting and hyperparameter selection.
- Uses stratified cross-validation for model evaluation and selection.

## 📊 Final Evaluation Results

### CNN Performance

| Model | Metric | Score |
|---|---|---:|
| PyTorch CNN (`mri_model_best.pth`) | Validation Accuracy | 95.7% |

### Classical Machine Learning Performance

| Model | Metric | Score |
|---|---|---:|
| Random Forest | Test Accuracy | 98.6% |
| SVM (RBF) | Test Accuracy | 97.8% |
| KNN (K=5) | Test Accuracy | 97.6% |

### Clustering Performance

| Algorithm | Metric | Score |
|---|---|---:|
| K-Means | Silhouette Score | 0.2881 |

**Note:** CNN validation accuracy and classical classifiers' test accuracy are measured on different evaluation stages and should not be interpreted as a direct comparison.

## 📈 Evaluation Metrics

The project evaluates classification performance using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- 5-Fold Stratified Cross-Validation

For clustering, the Silhouette Score is used to evaluate cluster separation.

## 🖥️ Interactive Dashboard

The Streamlit application (`app.py`) provides an interactive interface that allows users to:

- Upload a new Brain MRI image.
- Obtain a classification prediction.
- View prediction results.
- Perform batch predictions.
- Explore model outputs and visualizations.

## ⚠️ Scope & Domain Constraint

This pipeline and its Streamlit application are specifically designed and evaluated for **Brain Tumor MRI scans (Healthy vs. Tumor)**.

**CT scans are not supported.** Using CT images may introduce domain shift and lead to unreliable or degraded predictions.

The system is intended for educational and research purposes and is not a substitute for professional medical diagnosis.

## 📦 Artifacts & Reproducibility

Trained artifacts were generated using Kaggle with a GPU T4 x2 environment (Version #1).

The generated artifacts are stored under:

`/kaggle/working/brain-tumor-recognition/artifacts/`

| Artifact | Description |
|---|---|
| `mri_model_best.pth` | Best trained PyTorch CNN weights |
| `models.joblib` | Saved classical ML models |
| `index.npz` | Saved feature/index data |
| `metrics.json` | Evaluation metrics and results |

Large binary model weights and generated files are excluded from GitHub using `.gitignore`.

These artifacts must be made available separately or regenerated before running the complete application.

## 📁 Project Structure

```text
brain-tumor-recognition/
│
├── app.py
├── build_repo.py
├── features.py
├── model.py
├── train_classical.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── artifacts/
    ├── mri_model_best.pth
    ├── models.joblib
    ├── index.npz
    └── metrics.json
```

## ⚙️ Technologies Used

- Python
- PyTorch
- Scikit-learn
- NumPy
- Pandas
- OpenCV
- Matplotlib
- Streamlit
- Joblib

## 👥 Team Collaboration

The project is maintained using Git and GitHub to organize source code, track changes, and support team collaboration.

## 🎯 Conclusion

Brain Tumor Recognition integrates Deep Learning and classical Machine Learning techniques into a modular pipeline. By combining CNN-based feature extraction, multiple classification algorithms, unsupervised clustering, comprehensive evaluation metrics, and an interactive Streamlit dashboard, the project provides a complete educational framework for Brain MRI image classification.
