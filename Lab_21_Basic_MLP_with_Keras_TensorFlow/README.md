# Lab 21: Basic MLP with Keras and TensorFlow

## Overview

This lab demonstrates how to build, train, and evaluate a basic Multi-Layer Perceptron (MLP) using TensorFlow and Keras.

The model classifies handwritten digits from the MNIST dataset, which contains grayscale images of digits from 0 to 9.

## Environment

| Component | Version |
|---|---|
| Operating System | Ubuntu 24.04 |
| Python | 3.12.3 |
| TensorFlow CPU | 2.17.0 |
| Keras | 3.16.0 |
| NumPy | 1.26.4 |
| CPU cores | 4 |

## Tasks Completed

### 1. Environment Setup

- Created and activated a Python virtual environment.
- Installed `tensorflow-cpu==2.17.0`.
- Installed `numpy==1.26.4`.
- Verified TensorFlow, NumPy, and Keras versions.

### 2. Model Architecture

Built a Keras Sequential model with these layers:

1. Input layer: 28 × 28 image.
2. Flatten: converts the image into 784 features.
3. Dense layer: 128 neurons with ReLU activation.
4. Output layer: 10 neurons with Softmax activation.

**Model parameters:**

| Layer | Parameters |
|---|---:|
| Flatten | 0 |
| Dense (128) | 100,480 |
| Dense (10) | 1,290 |
| **Total** | **101,770** |

### 3. Dataset Preparation and Training

- Loaded the MNIST dataset.
- Training samples: 60,000.
- Testing samples: 10,000.
- Image dimensions: 28 × 28.
- Normalized pixel values to the range 0–1.
- Optimizer: Adam.
- Loss function: Sparse Categorical Crossentropy.
- Metric: Accuracy.
- Training duration: 5 epochs.

### 4. Training Results

| Epoch | Training Accuracy | Training Loss |
|---|---:|---:|
| 1 | 92.69% | 0.2532 |
| 2 | 96.82% | 0.1082 |
| 3 | 97.84% | 0.0741 |
| 4 | 98.48% | 0.0544 |
| 5 | 98.83% | 0.0413 |

### 5. Model Evaluation

| Metric | Result |
|---|---:|
| Test Loss | 0.0723 |
| Test Accuracy | **97.75%** |
| Required Accuracy | 95% |
| Result | Passed |

The model exceeded the assignment's target accuracy.

A repeat training and evaluation run also produced **97.75% test accuracy**.

## Key Concepts

- **MLP:** A neural network made of interconnected layers of neurons.
- **Sequential Model:** A Keras model in which layers are arranged in order.
- **Flatten:** Converts image dimensions into a one-dimensional feature vector.
- **Dense Layer:** A fully connected neural network layer.
- **ReLU:** Activation function that introduces non-linearity.
- **Softmax:** Converts output values into class probabilities.
- **Normalization:** Scales image pixel values to improve training.
- **Epoch:** One complete pass through the training dataset.
- **Accuracy:** The proportion of predictions that are correct.

## Project Structure

```text
Lab_21_Basic_MLP_with_Keras_TensorFlow/
├── .gitignore
├── README.md
├── mlp.py
├── requirements.txt
└── evidence/
    ├── accuracy_verification.txt
    ├── environment.txt
    └── training_results.txt
```

## How to Run

Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv mlp-env
source mlp-env/bin/activate
pip install -r requirements.txt
```

Run the model:

```bash
python mlp.py
```

## Conclusion

Successfully implemented, trained, and evaluated a basic MLP using TensorFlow and Keras. The model achieved **97.75% test accuracy**, exceeding the required 95% target.

Training, evaluation, repeat verification, and environment evidence are included in this repository.
