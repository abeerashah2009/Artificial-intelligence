import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

tf.keras.utils.set_random_seed(42)

iris = load_iris()
X = iris.data
y = iris.target.reshape(-1, 1)
y_encoded = OneHotEncoder(sparse_output=False).fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

def act_layer(name):
    if name == "leaky_relu":
        return layers.LeakyReLU(negative_slope=0.01)
    return layers.Activation(name)

def build_model(name):
    model = keras.Sequential([
        keras.Input(shape=(4,)),
        layers.Dense(64),
        act_layer(name),
        layers.Dense(64),
        act_layer(name),
        layers.Dense(3, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

rows = []

for name in ["sigmoid", "tanh", "relu", "leaky_relu"]:
    print(f"\n===== TRAINING {name.upper()} =====")
    tf.keras.utils.set_random_seed(42)
    model = build_model(name)

    model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=5,
        validation_split=0.1,
        verbose=0
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"{name}: Test Accuracy: {acc:.4f}")

    rows.append({
        "activation": name,
        "test_loss": round(float(loss), 4),
        "test_accuracy": round(float(acc), 4)
    })

print("\n===== ACTIVATION COMPARISON =====")
print(pd.DataFrame(rows).to_string(index=False))
