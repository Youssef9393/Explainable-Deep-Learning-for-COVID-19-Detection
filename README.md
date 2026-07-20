# Chest X-ray Classification using Deep Learning and Explainable AI
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Torchvision](https://img.shields.io/badge/Torchvision-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/vision/stable/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)](https://matplotlib.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LIME](https://img.shields.io/badge/LIME-00C853?style=for-the-badge)](https://github.com/marcotcr/lime)
[![SHAP](https://img.shields.io/badge/SHAP-FF4081?style=for-the-badge)](https://shap.readthedocs.io/)
deep learning framework for automatic **Chest X-ray classification** into **COVID-19**, **Pneumonia**, and **Normal** categories using a custom Convolutional Neural Network (CNN). The project integrates **image preprocessing**, **data augmentation**, and **Explainable AI (XAI)** techniques including **LIME** and **SHAP** to improve model transparency and interpretability.
## 📌 Overview
Chest X-ray analysis plays an essential role in diagnosing respiratory diseases such as pneumonia and COVID-19. Manual interpretation can be time-consuming and depends heavily on radiologist expertise.
This project proposes an end-to-end deep learning pipeline that:

- Preprocesses chest X-ray images using CLAHE contrast enhancement.
- Applies data augmentation to improve model generalization.
- Trains a custom CNN for multi-class classification.
- Evaluates performance using standard classification metrics.
- Explains model predictions using LIME and SHAP.

# ✨ Features

- Chest X-ray image preprocessing
- CLAHE contrast enhancement
- Data augmentation
- Custom CNN architecture
- Multi-class classification
- GPU acceleration (CUDA)
- Training and validation pipeline
- Model checkpoint saving
- Performance evaluation
- Confusion Matrix
- Precision, Recall and F1-score
- Explainable AI using LIME
- Explainable AI using SHAP

# 🏗 Project Pipeline

```
Chest X-ray Images
        │
        ▼
CLAHE Image Enhancement
        │
        ▼
Data Augmentation
        │
        ▼
Dataset Loading
        │
        ▼
Custom CNN Training
        │
        ▼
Model Evaluation
        │
        ├────────► Confusion Matrix
        ├────────► Classification Report
        ├────────► Accuracy
        └────────► Loss Curves
        │
        ▼
Explainable AI
        ├────────► LIME
        └────────► SHAP
```

# 📂 Project Structure

```
Pneumonia-Xray-Classification/
│
├── dataset/
│   ├── train/
│   └── test/
│
├── models/
│   └── pneumonia_model.pth
│
├── notebooks/
│   └── Pneumonia_Classification.ipynb
│
├── images/
│
├── results/
│   ├── confusion_matrix.png
│   ├── lime.png
│   ├── shap.png
│   └── accuracy.png
│
├── requirements.txt
├── README.md
└── LICENSE
```
# 📊 Dataset

Dataset:

**Chest X-ray COVID-19 Pneumonia Dataset link ** 


---

#  Image Preprocessing

Each image is enhanced using **CLAHE (Contrast Limited Adaptive Histogram Equalization)**.

Benefits:

- Improves local contrast
- Enhances lung structures
- Reduces illumination problems
- Facilitates CNN feature extraction

---

# Data Augmentation

Training transformations include:

- Resize (224 × 224)
- Random Horizontal Flip
- Random Rotation
- CLAHE
- Tensor Conversion

Testing transformations:

- Resize
- CLAHE
- Tensor Conversion

---

# CNN Architecture

The proposed CNN contains:

### Feature Extractor

- Conv2D (32 filters)
- Batch Normalization
- ReLU
- MaxPooling

↓

- Conv2D (64 filters)
- Batch Normalization
- ReLU
- MaxPooling

↓

- Conv2D (128 filters)
- Batch Normalization
- ReLU
- MaxPooling

### Classifier

- Flatten
- Fully Connected (256)
- ReLU
- Dropout (0.5)
- Fully Connected (3 classes)

---

# ⚙ Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Loss Function | CrossEntropyLoss |
| Epochs | 100 |
| Batch Size | 16 |
| Image Size | 224×224 |

---

# Model Performance

Final validation accuracy:

**95.26%**

Classification Report

| Class | Precision | Recall | F1-score |
|---------|----------|---------|----------|
| COVID-19 | 1.00 | 0.94 | 0.97 |
| Normal | 0.94 | 0.88 | 0.91 |
| Pneumonia | 0.95 | 0.98 | 0.97 |

Overall Accuracy

**95%**

---

# 📉 Evaluation Metrics

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Validation Loss

---

# 🔍 Explainable AI

To improve interpretability, two XAI techniques are integrated.

## LIME

LIME highlights the most influential regions of the X-ray image that contribute to the model prediction.

Features:

- Local explanation
- Superpixel visualization
- Class-specific interpretation

---

## SHAP

SHAP computes feature attribution values for each pixel.

Advantages:

- Global explanation
- Local explanation
- Pixel importance visualization
- Deep neural network interpretation

---

<img width="389" height="411" alt="image" src="https://github.com/user-attachments/assets/b5d7fc8b-5ba8-4e7d-a7a0-efef326349e9" />
<img width="389" height="389" alt="image" src="https://github.com/user-attachments/assets/6cfbe0bc-f99b-4305-8467-0d871608bc7d" />
<img width="484" height="1060" alt="image" src="https://github.com/user-attachments/assets/16da6ea6-bfc1-4d8c-82f7-ce7f005cb008" />

# Loading the model:

```python
model.load_state_dict(torch.load("pneumonia_model.pth"))
model.eval()
```

---

# Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Pneumonia-Xray-Classification.git
```

```bash
cd Pneumonia-Xray-Classification
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Requirements



# ▶ Run Training

```bash
python train.py
```

---

# ▶ Evaluate Model

```bash
python evaluate.py
```

---

# ▶ Generate Explanations

LIME

```python
python lime_explain.py
```

SHAP

```python
python shap_explain.py
```

---

# 📌 Results

The proposed CNN successfully distinguishes between:

- COVID-19
- Pneumonia
- Normal chest X-rays

while maintaining excellent performance and providing transparent AI explanations through LIME and SHAP.

---

# 🔮 Future Work

- Transfer Learning (ResNet, EfficientNet, DenseNet)
- Vision Transformers (ViT)
- Attention Mechanisms
- Grad-CAM Integration
- Clinical Report Generation
- Deployment with Streamlit
- Real-time Inference API
- Medical Image Segmentation

---

# 📚 Citation

If you use this project in your research, please cite it as:

```bibtex
@software{eljaouhary2026xai,
  author       = {Youssef ELJAOUHARY},
  title        = {Explainable Artificial Intelligence for Medical Image Classification},
  year         = {2026},
  publisher    = {GitHub},
  url          = {https://github.com/YOUR_USERNAME/YOUR_REPOSITORY},
  note         = {Computer Vision, Deep Learning and Explainable AI using PyTorch}
}
```

Or cite it in APA style:

> ELJAOUHARY, Y. (2026). *Explainable Artificial Intelligence for Medical Image Classification*.
