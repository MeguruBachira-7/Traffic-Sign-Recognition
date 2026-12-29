]# 🚦 Traffic Sign Recognition using CNN

A Deep Learning project that recognizes traffic signs using a Convolutional Neural Network (CNN) and displays predictions through a Streamlit web application.

## 📌 Project Overview

This project allows users to upload an image of a traffic sign. The trained CNN model analyzes the image and predicts which traffic sign it represents.

The model can recognize **43 different traffic sign classes**.

## ✨ Features

- Upload traffic sign images.
- Predict traffic sign categories.
- Display prediction confidence.
- Show the Top 5 predictions.
- Interactive web interface using Streamlit.

## 🧠 Technologies Used

- Python
- TensorFlow
- Keras
- CNN (Convolutional Neural Network)
- NumPy
- Pillow
- Streamlit

## 📊 Dataset

**German Traffic Sign Recognition Benchmark (GTSRB)**

- Training images: 39,209
- Testing images: 12,630
- Number of classes: 43
- Image size: 32 × 32 pixels

## 🏗️ CNN Model Architecture

1. Input Layer (32 × 32 × 3)
2. Conv2D (32 filters, ReLU)
3. MaxPooling2D
4. Conv2D (64 filters, ReLU)
5. MaxPooling2D
6. Flatten
7. Dense (128 neurons, ReLU)
8. Dropout (0.3)
9. Output Layer (43 neurons, Softmax)

## 📈 Model Performance

| Metric | Accuracy |
|---|---:|
| Training Accuracy | 96.92% |
| Validation Accuracy | 98.74% |
| Test Accuracy | 94.54% |

## 📁 Project Structure

```text
Traffic-Sign-Recognition/
│
├── app.py
├── traffic_sign_cnn.keras
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

**1. Clone the repository**

```bash
git clone YOUR_REPOSITORY_URL
```

**2. Open the project folder**

```bash
cd Traffic-Sign-Recognition
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
python -m streamlit run app.py
```

## 🚀 Application Output

Upload a traffic sign image to receive:

- Predicted traffic sign name.
- Prediction confidence.
- Traffic sign class ID.
- Top 5 prediction results.

## 👨‍💻 Author

Developed as a Deep Learning project using CNN, TensorFlow and Streamlit.
