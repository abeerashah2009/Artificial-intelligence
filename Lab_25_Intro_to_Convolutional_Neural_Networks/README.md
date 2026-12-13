# Lab 25: Intro to Convolutional Neural Networks

## Objectives
- Understand CNN architecture.
- Load and preprocess MNIST.
- Build and train a CNN using Keras.
- Evaluate model performance.

## Environment
- Python 3
- TensorFlow 2.17.0
- Keras 3.16.0
- NumPy
- CPU training

## Dataset
- 60,000 training images
- 10,000 test images
- Image size: 28x28 grayscale
- Pixel values normalized to 0-1

## CNN Architecture
- Conv2D: 32 filters
- MaxPooling2D: 2x2
- Flatten
- Dense: 10 classes
- Adam optimizer
- Sparse categorical crossentropy

## Training Results
- Epochs: 3
- Batch size: 128
- Test accuracy: 97.8%
- Test loss: 0.072

## Evidence
- evidence/cnn_training.log

## Run
source venv/bin/activate
python cnn.py

## Conclusion
Successfully built and evaluated a CNN
using MNIST with 97.8% test accuracy.
