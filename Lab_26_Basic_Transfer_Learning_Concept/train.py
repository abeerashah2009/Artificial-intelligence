import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import model

train_ds = keras.utils.image_dataset_from_directory(
    "data/train", image_size=(224, 224), batch_size=20)
val_ds = keras.utils.image_dataset_from_directory(
    "data/val", image_size=(224, 224), batch_size=20,
    shuffle=False)

history = model.fit(
    train_ds, validation_data=val_ds, epochs=3, verbose=2
)

print("Final val_accuracy:", history.history["val_accuracy"][-1])

plt.figure(figsize=(8, 6))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.plot(history.history["loss"], label="Training Loss")
plt.title("Transfer Learning Training Results")
plt.xlabel("Epoch")
plt.legend()
plt.savefig("curves.png")
print("Plot saved: curves.png")
