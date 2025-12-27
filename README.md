# Breast Cancer Classification with Deep Learning

Binary classification of tumors (Benign/Malignant) using Deep Neural Network.

## Dataset

**Wisconsin Breast Cancer Dataset**

| Info | Value |
|------|-------|
| Total Samples | 569 |
| Features | 30 (numeric) |
| Target | 2 classes (Benign, Malignant) |
| Class Distribution | 63% Benign, 37% Malignant |

Features are computed from digitized images of Fine Needle Aspirate (FNA) of breast mass, including: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension.

## Model Architecture

```
Input (30 features)
    |
BatchNormalization
    |
Dense(128, ReLU) -> BatchNorm -> Dropout(0.3)
    |
Dense(64, ReLU)  -> BatchNorm -> Dropout(0.3)
    |
Dense(32, ReLU)  -> BatchNorm -> Dropout(0.3)
    |
Dense(1, Sigmoid) -> Output
```

**Total Parameters:** ~27,000

## Results

| Metric | Score |
|--------|-------|
| Accuracy | 99.12% |
| Precision | 100% |
| Recall | 97.62% |
| F1-Score | 98.80% |
| ROC-AUC | 99.77% |

**Confusion Matrix (Test Set):**
- True Negative: 72
- True Positive: 41
- False Negative: 1
- False Positive: 0

## Methodology

1. **Preprocessing**
   - Label Encoding (B=0, M=1)
   - Train/Validation/Test Split (65%/15%/20%) with stratified sampling
   - StandardScaler (fit on training data only)

2. **Training**
   - Optimizer: Adam (lr=0.001)
   - Loss: Binary Crossentropy
   - Batch Size: 32
   - Class Weights for handling imbalance
   - Early Stopping (patience=15, monitor=val_loss)
   - ReduceLROnPlateau (factor=0.5, patience=7)

3. **Evaluation**
   - Threshold Optimization to maximize Recall
   - Target Recall: 95% (achieved: 97.62%)

## Directory Structure

```
breast-cancer/
├── dataset/
│   └── data.csv
├── 2318069_Breast_Cancer_Classification.ipynb
└── README.md
```

## Requirements

- Python 3.8+
- TensorFlow 2.x
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## Usage

1. Upload notebook to Google Colab
2. Mount Google Drive
3. Adjust dataset path
4. Run All Cells

## Important Note

In cancer detection context, **Recall is prioritized** over Precision because:
- False Negative (undetected cancer) can be fatal
- False Positive (false alarm) only requires follow-up examination

This model achieves 97.62% Recall with only 1 False Negative out of 42 Malignant cases.

## Author

NIM: 2318069

## License

MIT License
