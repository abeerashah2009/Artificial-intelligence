# Lab 22: Introduction to Activation Functions

## Overview

This lab compares four neural network activation functions using the Iris classification dataset and TensorFlow/Keras.

The activation functions evaluated are:
- Sigmoid
- Tanh
- ReLU
- Leaky ReLU

## Environment

- Python 3.12.3
- TensorFlow CPU 2.17.0
- Scikit-learn 1.5.2
- Pandas 2.2.3
- NumPy 1.26.4
- CPU cores: 4

Install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Dataset and preprocessing

- Dataset: Iris (150 samples, 4 input features, 3 classes).
- One-hot encoding was applied to the target labels.
- Training/testing split: 80% / 20%.
- Random state: 42.

## Model architecture

Each experiment used the same neural network structure:

1. Input layer: 4 features.
2. Dense layer: 64 neurons with the selected activation.
3. Dense layer: 64 neurons with the selected activation.
4. Output layer: 3 neurons with softmax.

Training configuration:

- Optimizer: Adam
- Loss: Categorical cross-entropy
- Metric: Accuracy
- Epochs: 50
- Batch size: 5
- Validation split: 10%
- Random seed: 42

## Experimental results

| Activation | Test Loss | Test Accuracy |
|---|---:|---:|
| Sigmoid | 0.0976 | 1.0000 |
| Tanh | 0.0593 | 1.0000 |
| ReLU | 0.0939 | 0.9667 |
| Leaky ReLU | 0.1048 | 0.9667 |

## Observations and analysis

- Sigmoid achieved 100% test accuracy.
- Tanh achieved 100% test accuracy and the lowest test loss (0.0593).
- ReLU achieved 96.67% test accuracy.
- Leaky ReLU achieved 96.67% test accuracy.
- Tanh provided the best overall result in this experiment based on its combination of perfect test accuracy and lowest test loss.

These results are specific to this dataset, model configuration, and random seed.

## Files

```text
Lab_22_Intro_to_Activation_Functions/
├── activations.py
├── requirements.txt
├── results.txt
├── README.md
├── .gitignore
└── evidence/
    ├── environment.txt
    └── training_results.txt
```

## How to run

```bash
source venv/bin/activate
python activations.py
```

The script trains and evaluates all four activation functions and prints a comparison table.

## Conclusion

The experiment demonstrated how activation functions influence neural network performance. Tanh achieved the lowest test loss while matching Sigmoid's 100% test accuracy. ReLU and Leaky ReLU also performed well, with 96.67% accuracy each.

The experiment successfully implemented, trained, and compared all four activation functions using TensorFlow and the Iris dataset.
