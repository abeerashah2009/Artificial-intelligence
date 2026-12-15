# Lab 32: Data Augmentation (Concept)

## Objectives
- Understand the concept of data augmentation.
- Apply random horizontal and vertical flipping.
- Apply random image rotation.
- Compare model performance with and without augmentation.

## Environment
- Ubuntu 24.04
- Python 3.12
- TensorFlow 2.17.0
- Keras 3.16.0
- Matplotlib 3.9.2
- Pillow
- Scikit-learn

## Tasks Completed

1. Created a synthetic 128x128 RGB image using NumPy and Pillow.
2. Applied random flipping and rotation using Keras preprocessing layers.
3. Generated an augmentation preview containing the original and four augmented images.
4. Loaded and normalized the Scikit-learn digits dataset.
5. Trained CNN models with and without augmentation for five epochs.
6. Compared test accuracy and loss.

## Model Comparison

| Model | Test Accuracy | Test Loss |
|---|---:|---:|
| Without augmentation | 0.8167 | 1.4984 |
| With augmentation | 0.4833 | 1.9794 |

## Analysis

The model without augmentation performed better on this experiment.

Random horizontal and vertical flips can change the meaning of handwritten digits. This shows that augmentation techniques must be selected carefully according to the dataset.

## Files

- `aug.py` - Complete Python implementation.
- `sample_image.png` - Generated sample image.
- `aug.png` - Original and augmented image preview.
- `comparison.txt` - Test performance comparison.
- `evidence/augmentation_run.txt` - Execution and training output.

## Run

```bash
source ~/aug-lab/venv/bin/activate
MPLBACKEND=Agg python aug.py
```
