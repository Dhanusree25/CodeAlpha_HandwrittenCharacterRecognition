# CodeAlpha Handwritten Character Recognition

## Objective
Identify handwritten digits (0-9) using image processing and deep learning.

## Dataset
MNIST (60,000 training and 10,000 test images of handwritten digits)

## Model
Convolutional Neural Network (CNN):
- 2 Conv2D layers with MaxPooling
- Dropout (0.5)
- Dense layers with softmax output

## Results
Test Accuracy: 99% (precision, recall and F1-score are 0.99 on 10,000 test images)

## Accuracy Graph
![Accuracy](accuracy_plot.png)

## Sample Predictions
![Predictions](sample_predictions.png)

## Live Demo App (Draw a Digit)
Draw any digit with your mouse and the trained CNN predicts it in real time.
```
python draw_app.py
```

## How to Run
```
pip install tensorflow matplotlib scikit-learn numpy
python handwritten_cnn.py
```