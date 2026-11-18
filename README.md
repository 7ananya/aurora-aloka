# Aurora Āloka – AI Image Classification System

## Overview

Aurora Āloka is a deep learning-based image classification application built using ResNet18 and Streamlit. It uses a trained Convolutional Neural Network (CNN) to classify uploaded images into one of ten object categories from the CIFAR-10 dataset.

The application provides real-time predictions, confidence scores, top-three classification results, and probability visualizations through an interactive web interface.

## Problem Statement

Image classification is a fundamental computer vision task that enables machines to identify and categorize objects in visual data.

Aurora Āloka demonstrates the application of transfer learning and deep learning techniques to automate image classification through a lightweight and interactive web application.

## Key Features

- Image classification across 10 object categories.
- ResNet18-based deep learning architecture.
- Image upload supporting JPG, JPEG, and PNG formats.
- Prediction confidence scores.
- Top-three predicted classes.
- Probability distribution visualization using Plotly.
- Interactive Streamlit interface.
- Custom-designed interface with a dark visual theme.

## Supported Classes

The model classifies images into the following CIFAR-10 categories:

1. Airplane
2. Automobile
3. Bird
4. Cat
5. Deer
6. Dog
7. Frog
8. Horse
9. Ship
10. Truck

## Model Architecture

Aurora Āloka uses ResNet18, a convolutional neural network architecture based on residual learning.

The final fully connected layer is modified to produce predictions across ten output classes.

**Model configuration:**

| Component | Description |
|---|---|
| Architecture | ResNet18 |
| Framework | PyTorch |
| Output Classes | 10 |
| Input Image Size | 224 × 224 |
| Activation for Probabilities | Softmax |
| Model Format | PyTorch State Dictionary |
| Inference Mode | Evaluation (`model.eval()`) |

## How It Works

1. **Image Upload:** The user uploads an image through the Streamlit interface.
2. **Preprocessing:** The image is converted to RGB, resized to 224 × 224 pixels, and transformed into a PyTorch tensor.
3. **Model Inference:** The processed image is passed through the trained ResNet18 model.
4. **Probability Calculation:** Softmax converts the model outputs into class probabilities.
5. **Classification:** The class with the highest probability is selected as the predicted category.
6. **Visualization:** The application displays the predicted class, confidence score, top-three predictions, and probability distribution.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Computer Vision | Torchvision |
| Model Architecture | ResNet18 |
| Image Processing | Pillow |
| Numerical Computing | NumPy |
| Data Handling | Pandas |
| Visualization | Plotly |
| Web Application | Streamlit |

## Project Structure

```text
aurora-aloka/
│
├── app.py
├── aurora_aloka_resnet18.pth
├── requirements.txt
├── README.md
│
└── .devcontainer/
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/7ananya/aurora-aloka.git
```

### 2. Navigate to the Project Directory

```bash
cd aurora-aloka
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**macOS/Linux**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will launch in your default browser.

## Live Application

[Access Aurora Āloka – Live Demo](https://aurora-aloka-7kcrnh7ajbw4xr2grbctqx.streamlit.app/)

## Future Enhancements

- Extend classification to additional object categories.
- Implement Grad-CAM for visual model interpretability.
- Add image augmentation and preprocessing options.
- Display detailed model evaluation metrics.
- Improve prediction robustness across different image conditions.
- Support batch image classification.

## Author

**Ananya Terwadkar**

[GitHub Profile](https://github.com/7ananya)

Live Demo: https://aurora-aloka-7kcrnh7ajbw4xr2grbctqx.streamlit.app/
