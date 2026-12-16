import tkinter as tk
import numpy as np
from PIL import Image, ImageDraw
from tensorflow import keras

model = keras.models.load_model("mnist_cnn_model.keras")

SIZE = 280


class App:
    def __init__(self, root):
        root.title("Handwritten Digit Recognition - CodeAlpha")
        self.canvas = tk.Canvas(root, width=SIZE, height=SIZE, bg="black")
        self.canvas.grid(row=0, column=0, columnspan=2, padx=10, pady=10)
        self.canvas.bind("<B1-Motion>", self.draw)

        self.image = Image.new("L", (SIZE, SIZE), 0)
        self.pen = ImageDraw.Draw(self.image)

        tk.Button(root, text="Predict", width=12, command=self.predict).grid(row=1, column=0)
        tk.Button(root, text="Clear", width=12, command=self.clear).grid(row=1, column=1)

        self.label = tk.Label(root, text="Draw a digit (0-9)", font=("Arial", 16))
        self.label.grid(row=2, column=0, columnspan=2, pady=10)

    def draw(self, e):
        r = 10
        self.canvas.create_oval(e.x - r, e.y - r, e.x + r, e.y + r, fill="white", outline="white")
        self.pen.ellipse([e.x - r, e.y - r, e.x + r, e.y + r], fill=255)

    def clear(self):
        self.canvas.delete("all")
        self.pen.rectangle([0, 0, SIZE, SIZE], fill=0)
        self.label.config(text="Draw a digit (0-9)")

    def predict(self):
        img = self.image.resize((28, 28))
        arr = np.array(img).astype("float32") / 255.0
        arr = arr.reshape(1, 28, 28, 1)
        probs = model.predict(arr, verbose=0)[0]
        digit = int(np.argmax(probs))
        self.label.config(text=f"Prediction: {digit}  ({probs[digit] * 100:.1f}% confidence)")


root = tk.Tk()
App(root)
root.mainloop()