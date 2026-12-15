import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
os.environ["TF_NUM_INTEROP_THREADS"] = "2"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import keras
from keras import layers
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# Task 1: Create a sample image
gradient = np.linspace(0, 255, 128, dtype=np.uint8)
arr = np.stack([
    np.tile(gradient, (128, 1)),
    np.tile(gradient[::-1], (128, 1)),
    np.full((128, 128), 90, dtype=np.uint8)
], axis=-1)

img = Image.fromarray(arr)
draw = ImageDraw.Draw(img)
draw.rectangle([15, 20, 60, 50], fill=(255, 255, 0))
draw.ellipse([70, 70, 115, 115], fill=(255, 255, 255))
img.save("sample_image.png")

image_batch = np.expand_dims(np.asarray(img, dtype="float32"), axis=0)
print("Sample image shape:", image_batch.shape)
print("Saved sample_image.png")

# Task 2: Apply random flipping and rotation
keras.utils.set_random_seed(42)
augmenter = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(40 / 360)
])

fig, axes = plt.subplots(1, 5, figsize=(15, 3))
axes[0].imshow(image_batch[0].astype("uint8"))
axes[0].set_title("Original")
for i in range(1, 5):
    changed = augmenter(image_batch, training=True).numpy()[0]
    axes[i].imshow(np.clip(changed, 0, 255).astype("uint8"))
    axes[i].set_title(f"Augmented {i}")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig("aug.png")
plt.close()
print("Saved augmentation preview: aug.png")

# Task 3: Load and prepare digits dataset
digits = load_digits()
X = digits.images.astype("float32") / 16.0
X = X[..., np.newaxis]
y = digits.target.astype("int64")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

def build_model(use_augmentation):
    inputs = keras.Input(shape=(8, 8, 1))
    x = inputs
    if use_augmentation:
        x = layers.RandomFlip("horizontal_and_vertical")(x)
        x = layers.RandomRotation(40 / 360)(x)
    x = layers.Conv2D(16, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# Train without augmentation
keras.utils.set_random_seed(42)
plain_model = build_model(False)
plain_history = plain_model.fit(
    X_train, y_train, validation_split=0.2,
    epochs=5, batch_size=64, verbose=2
)

# Train with augmentation
keras.utils.set_random_seed(42)
aug_model = build_model(True)
aug_history = aug_model.fit(
    X_train, y_train, validation_split=0.2,
    epochs=5, batch_size=64, verbose=2
)

plain_loss, plain_acc = plain_model.evaluate(X_test, y_test, verbose=0)
aug_loss, aug_acc = aug_model.evaluate(X_test, y_test, verbose=0)

print("\nTEST SET COMPARISON")
print(f"Without augmentation - accuracy: {plain_acc:.4f}, loss: {plain_loss:.4f}")
print(f"With augmentation    - accuracy: {aug_acc:.4f}, loss: {aug_loss:.4f}")

with open("comparison.txt", "w") as f:
    f.write(f"Without augmentation: accuracy={plain_acc:.4f}, loss={plain_loss:.4f}\n")
    f.write(f"With augmentation: accuracy={aug_acc:.4f}, loss={aug_loss:.4f}\n")

print("Saved comparison.txt")
