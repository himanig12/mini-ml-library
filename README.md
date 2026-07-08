# Mini-ML Library & Custom Autograd Engine

A lightweight machine learning library built from scratch in Python, inspired by **Scikit-Learn** and **PyTorch**. The project includes reusable preprocessing utilities, classical machine learning algorithms, a reverse-mode automatic differentiation engine, and a minimal neural network framework capable of training models on real-world datasets.

## Features

- Modular machine learning library with a Scikit-Learn-style API
- Logistic Regression (IRLS and SGD implementations)
- StandardScaler, Polynomial Features, and Gaussian Basis Features
- Train/Validation/Test splitting and K-Fold Cross Validation
- Reverse-mode Automatic Differentiation (Autograd)
- Neural network framework with:
  - Linear layers
  - ReLU
  - Sigmoid
  - Sequential container
  - Cross Entropy Loss
  - SGD Optimizer
- Computation graph visualization using Graphviz
- Model serialization and loading
- Experiments on the Spambase and Fashion-MNIST datasets

---

## Project Structure

```
mini_ml_library/
│
├── data/
│   ├── spambase.data
│   ├── fashion-mnist_train.csv
│   └── fashion-mnist_test.csv
│
├── my_ml_lib/
│   ├── datasets/
│   ├── linear_models/
│   ├── model_selection/
│   ├── naive_bayes/
│   ├── preprocessing/
│   └── nn/
│
├── saved_models/
│   └── best_mlp.npz
│
├── run_spam_experiment.py
├── train_model.py
├── visualize.py
├── plot_losses.py
├── create_best_model.py
└── README.md
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/<your-username>/MiniML-Library.git
cd MiniML-Library
```

Install dependencies

```bash
pip install numpy matplotlib graphviz
```

Install **Graphviz** separately and ensure the `dot` executable is available in your system PATH.

---

## Dataset

Place the following files inside the `data/` directory:

```
spambase.data
fashion-mnist_train.csv
fashion-mnist_test.csv
```

---

## Running the Project

### Spam Classification

```bash
python run_spam_experiment.py
```

Runs Logistic Regression experiments on the Spambase dataset with feature scaling and cross-validation.

---

### Computation Graph Visualization

```bash
python visualize.py
```

Generates

```
example_computational_graph.png
```

showing the computation graph built by the custom autograd engine.

---

### Fashion-MNIST Experiments

```bash
python train_model.py
```

Supported models:

| ID | Model |
|----|-----------------------------|
| 1 | OvR Logistic Regression |
| 2 | Softmax Regression |
| 3 | Softmax + Polynomial Features |
| 4 | Softmax + Gaussian (RBF) Features |
| 5 | Multi-Layer Perceptron |

---

## Command Line Arguments

| Argument | Default | Description |
|-----------|---------|-------------|
| `--model` | `all` | Models to train (`1-5` or `all`) |
| `--epochs` | `20` | Number of training epochs |
| `--batch-size` | `64` | Mini-batch size |
| `--lr` | `0.05` | Learning rate |
| `--hidden` | `128` | Hidden layer size for MLP |
| `--rbf-centers` | `784` | Number of Gaussian centers |
| `--data-folder` | `data/` | Dataset directory |

Example:

```bash
python train_model.py --model 5 --epochs 30 --lr 0.01
```

---

## Best Performing Model

**Architecture**

```
Input (784)
      ↓
Linear (784 → 128)
      ↓
ReLU
      ↓
Linear (128 → 10)
```

Training Configuration

- Optimizer: SGD
- Learning Rate: 0.1
- Batch Size: 64
- Epochs: 20

The trained model weights are available in

```
saved_models/best_mlp.npz
```

---

## Technologies Used

- Python
- NumPy
- Matplotlib
- Graphviz

---

## Future Improvements

- Additional optimizers (Adam, RMSProp)
- Convolutional Neural Networks
- Dropout and Batch Normalization
- More classical ML algorithms
- GPU acceleration
- Additional datasets

---
