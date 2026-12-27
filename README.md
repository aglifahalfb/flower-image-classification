# flower-image-classification
**Deep Learning-Based Flower Image Classification Using CNN and MobileNetV2**
## 1. Project Background
### 1.1 Background 

Flower Identification is useful in botany education, and plant-related applications, yet it is difficult for non-experts because many species look alike in color, shape, and petal structure. Photos taken in real conditions also vary in lighting, angle, background, and image size.

Deep learning, especially Convolutional Neural Network (CNN), can learn visual features automatically from images. Transfer Learning allows a model pretrained on a large dataset to be reused on a smaller one, which reduces training time and often improves accuracy. Data augmentation adds variation to the training images so the model generalizes better and does not overfit.

This project builds a web-based application that classifies a flower photo into one of five classes: daisy, dandelion, rose, sunflower, and tulip
### 1.2 Objectives

1. Build an image classification model for five flower classes.
2. Compare two deep learning models, a baseline CNN and a transfer learning model (MobileNetV2), using accuracy, precision, recall, and F1-score.
3. Apply data augmentation on the training set only to increase data variety.
4. Deploy the best model as a web application where users can upload a flower image and see the prediction.

### 1.3 Dataset

Flowers Recognition dataset from Kaggle (alxmamaev), containing more than 4,000 flower images in 5 classes. Source: https://www.kaggle.com/datasets/alxmamaev/flowers-recognition

**Number of images**

| Split | Original | After augmentation |
|---|---|---|
| Train (80%) | 3,453 | 6,906 |
| Validation (10%) | 432 | 432 |
| Test (10%) | 432 | 432 |
| **Total** | **4,317** | **7,770** |

Augmentation is applied to the training set only, at a ratio of 1:1 (original : augmented).

## 2. Installation Steps

Requirements: Python 3.12, [PDM](https://pdm-project.org), and Git.

```bash
git clone https://github.com/aglifahalfb/flower-image-classification.git
cd flower-image-classification
pdm install
pdm run streamlit run src/app.py
```

The app opens at `http://localhost:8501`.

Project structure:

```
flower-image-classification/
├── artifacts/        trained models, class names, metrics, figures, sample images
├── notebook/         training notebook (run on Google Colab with GPU)
├── src/app.py        Streamlit dashboard
├── .streamlit/       theme configuration
├── pyproject.toml
├── pdm.lock
└── README.md
```

To retrain the models, run the notebook in `notebook/` on Google Colab with a GPU runtime. It exports the files in `artifacts/`.

## 3. Model Description

### 3.1 Data preparation

- Images are resized to 224x224 (RGB).
- The data is split 80/10/10 with stratification before any augmentation, so no augmented copy of a training image can appear in the validation or test set.
- Augmentation on the training set: horizontal flip, rotation up to 25 degrees, brightness change (0.7 to 1.3), and random zoom (85% to 100% crop).

### 3.2 Model 1: CNN (baseline)

| Layer | Detail |
|---|---|
| Rescaling | pixel values scaled to 0 to 1 |
| Conv2D + MaxPooling | 32 filters, 3x3, ReLU |
| Conv2D + MaxPooling | 64 filters, 3x3, ReLU |
| Conv2D + MaxPooling | 128 filters, 3x3, ReLU |
| Conv2D + MaxPooling | 128 filters, 3x3, ReLU |
| GlobalAveragePooling2D | replaces Flatten to reduce parameters |
| Dense | 128 units, ReLU |
| Dropout | 0.5 |
| Dense | 5 units, softmax |

### 3.3 Model 2: MobileNetV2 (transfer learning)

- Pretrained on ImageNet, without the original classifier. Input is scaled with the model's own `preprocess_input` (range -1 to 1).
- New head: GlobalAveragePooling2D, Dense (128, ReLU), Dropout (0.3), Dense (5, softmax).
- **Phase 1 (feature extraction):** base model frozen, only the head is trained, learning rate 1e-3, up to 10 epochs.
- **Phase 2 (fine-tuning):** the last 30 layers of the base model are unfrozen (BatchNormalization layers stay frozen), learning rate 1e-5, up to 10 epochs.

### 3.4 Training setup

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Loss | Categorical cross-entropy |
| Batch size | 32 |
| Max epochs (CNN) | 30 |
| EarlyStopping | monitor val_loss, patience 5, restore best weights |
| ReduceLROnPlateau | factor 0.5, patience 2 |
| Random seed | 42 |

## 4. Results and Analysis

Evaluation on the test set (432 images, not used during training or tuning). Precision, recall, and F1-score are macro averages.

| Model | Accuracy | Precision | Recall | F1-score | Training time |
|---|---|---|---|---|---|
| CNN | 0.8333 | 0.8378 | 0.8297 | 0.8321 | 396 s |
| MobileNetV2 | 0.8958 | 0.8975 | 0.8918 | 0.8938 | 201 s |

F1-score per class:

| Class | CNN | MobileNetV2 |
|---|---|---|
| daisy | 0.8514 | 0.8356 |
| dandelion | 0.8482 | 0.9434 |
| rose | 0.7755 | 0.8917 |
| sunflower | 0.8609 | 0.9315 |
| tulip | 0.8247 | 0.8670 |

![Model comparison](artifacts/perbandingan.png)

| CNN | MobileNetV2 |
|---|---|
| ![CNN curves](artifacts/kurva_cnn.png) | ![MobileNetV2 curves](artifacts/kurva_mobilenet.png) |
| ![CNN confusion matrix](artifacts/cm_cnn.png) | ![MobileNetV2 confusion matrix](artifacts/cm_mobilenet.png) |

**Analysis**

- MobileNetV2 reaches 89.58% accuracy, about 6 points higher than the CNN (83.33%), and is better on every macro metric. It benefits from features already learned on ImageNet, while the CNN has to learn them from scratch on about 4 thousand images.
- MobileNetV2 improves most on rose and sunflower. The only class where the CNN is slightly better is daisy, where MobileNetV2 has the lowest recall (0.79).
- MobileNetV2 shows mild overfitting: training accuracy reaches about 99% while validation accuracy stays around 90%. Dropout, augmentation, early stopping, and a small fine-tuning learning rate limit it but do not remove it.
- The CNN shows a small train-validation gap (about 86% vs 83%), which suggests its limit comes from model capacity and data size rather than overfitting.
- The training times are not strictly comparable, because the two models train a different number of layers and epochs.

**Limitations**

- The test set has 432 images, so one wrong prediction changes accuracy by about 0.23%.
- Results come from a single run without repetition or cross-validation.
- The model only knows five flower classes. A non-flower image is still assigned to one of them, so the dashboard shows an "uncertain" message when the top probability is below a configurable threshold.

## 5. Live Demo Link

To be updated after deployment: `https://<app-name>.streamlit.app`
