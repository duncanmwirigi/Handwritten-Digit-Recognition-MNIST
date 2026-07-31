# Handwritten Digit Recognition — MNIST

CSC 821 Module 6 Assignment: train a simple neural network to classify handwritten digits (0–9).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python mnist_digit_recognition.py
```

The script will:
1. Download and load the MNIST train/test sets
2. Normalize pixel values to `[0, 1]` and reshape images for the network
3. Train a feedforward neural network (784 → 128 → 64 → 10)
4. Report test loss and accuracy, and save `training_curves.png` and `sample_predictions.png`

## Notebooks

- `mnist_digit_recognition.ipynb` — PyTorch walkthrough (local)
- `mnist_digit_recognition_tensorflow_colab.ipynb` — TensorFlow / Keras version for **Google Colab**

### Open in Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/duncanmwirigi/Handwritten-Digit-Recognition-MNIST/blob/main/mnist_digit_recognition_tensorflow_colab.ipynb)

**Direct link:** [Open TensorFlow notebook in Google Colab](https://colab.research.google.com/github/duncanmwirigi/Handwritten-Digit-Recognition-MNIST/blob/main/mnist_digit_recognition_tensorflow_colab.ipynb)

TensorFlow is already installed in Colab — click the badge, then **Runtime → Run all**.
