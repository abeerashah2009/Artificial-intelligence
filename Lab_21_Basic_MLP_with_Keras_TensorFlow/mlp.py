import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Input

# Reproducible results
tf.keras.utils.set_random_seed(42)

# Build the Sequential MLP
model = Sequential([
    Input(shape=(28, 28)),
    Flatten(),
    Dense(128, activation="relu"),
    Dense(10, activation="softmax")
])

print("===== MODEL SUMMARY =====")
model.summary()

# Load and normalize MNIST
print("\n===== LOAD MNIST DATASET =====")
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

print("Training samples:", len(x_train))
print("Testing samples:", len(x_test))
print("Image shape:", x_train.shape[1:])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train for five epochs
print("\n===== TRAIN MODEL =====")
model.fit(x_train, y_train, epochs=5, verbose=2)

# Evaluate on test data
print("\n===== EVALUATE MODEL =====")
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)

print(f"\nTest loss: {test_loss:.4f}")
print(f"Test accuracy: {test_acc:.4f}")

if test_acc >= 0.95:
    print("TASK CHECK: Test accuracy target passed (>= 0.95)")
else:
    print("TASK CHECK: Test accuracy target not reached")
