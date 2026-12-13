# Lab 26: Basic Transfer Learning Concept

## Objectives
- Understand transfer learning.
- Use MobileNetV2 pretrained on ImageNet.
- Freeze pretrained base layers.
- Add a custom binary classification head.
- Train and evaluate the model.

## Environment
- Python 3.12
- TensorFlow 2.17.0
- Keras 3.16.0
- CPU environment

## Model Architecture
- MobileNetV2 with ImageNet weights.
- Include top: False.
- Input shape: 224x224x3.
- Base layers: 154.
- Base model trainable: False.
- Total parameters: 2,340,033.
- Custom Dense layers: 64 neurons and 1 sigmoid output.

## Dataset
Generated synthetic horizontal and vertical stripe images.
- Training images: 80.
- Validation images: 20.
- Total images: 100.

## Training Results
- Epochs: 3.
- Final training accuracy: 100%.
- Validation accuracy: 100%.
- Final validation loss: 0.0013.

## Evidence
- evidence/training.log
- evidence/results.txt
- curves.png

## How to Run
1. Create the dataset:
   python make_data.py
2. Train the model:
   python train.py

## Conclusion
Successfully implemented transfer learning using a frozen pretrained MobileNetV2 model. The model achieved 100% validation accuracy on the generated synthetic dataset.
