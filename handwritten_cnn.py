import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report

# 1. Load MNIST dataset (auto download)
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
print("Train images:", x_train.shape)
print("Test images:", x_test.shape)

# 2. Preprocess (0-255 pixels -> 0-1)
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)

# 3. Build CNN model
model = keras.Sequential([
    keras.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax"),
])
model.summary()

model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# 4. Train
history = model.fit(x_train, y_train, epochs=5, batch_size=128,
                    validation_split=0.1)

# 5. Evaluate on test data
loss, acc = model.evaluate(x_test, y_test)
print("\nTest Accuracy:", round(acc, 4))

pred = np.argmax(model.predict(x_test), axis=1)
print(classification_report(y_test, pred))

# 6. Accuracy graph
plt.plot(history.history["accuracy"], label="Train")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Model Accuracy")
plt.legend()
plt.savefig("accuracy_plot.png")
plt.show()

# 7. Sample predictions
plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap="gray")
    plt.title(f"Pred: {pred[i]} / True: {y_test[i]}")
    plt.axis("off")
plt.tight_layout()
plt.savefig("sample_predictions.png")
plt.show()

# 8. Save model
model.save("mnist_cnn_model.keras")
print("Model saved!")