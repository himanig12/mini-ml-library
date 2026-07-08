# train_model.py
import argparse
import numpy as np
import os
import time
import pickle
import sys


# ARGPARSE — CLI

parser = argparse.ArgumentParser(
    description="A3: Fashion-MNIST Experiments ",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter
)

parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
parser.add_argument('--lr', type=float, default=0.05, help='Learning rate')
parser.add_argument('--hidden', type=int, default=128, help='MLP hidden size')
parser.add_argument('--rbf-centers', type=int, default=784, help='RBF centers')
parser.add_argument('--data-folder', type=str,
                    default=r"C:\Users\Lenovo\Downloads\AI24BTECH11011_A3\data",
                    help='Data folder')

# 1=OvR Logistic, 2=Softmax, 3=Softmax+Poly, 4=Softmax+Gaussian, 5=MLP
parser.add_argument(
    '--model',
    type=str,
    default='all',
    help="Which models to run: 'all' or comma-separated list of 1-5 "
         "(1=OvR,2=Softmax,3=Poly,4=Gaussian,5=MLP). Example: --model 1,3,5"
)

args = parser.parse_args()

def parse_models_flag(flag: str):
    if flag.strip().lower() == 'all':
        return {1, 2, 3, 4, 5}
    try:
        nums = {int(x.strip()) for x in flag.split(',') if x.strip()}
    except ValueError:
        print("ERROR: --model must be 'all' or a comma-separated list of integers in 1..5", file=sys.stderr)
        sys.exit(2)
    bad = [n for n in nums if n not in {1,2,3,4,5}]
    if bad:
        print(f"ERROR: invalid model ids: {bad}. Allowed: 1..5 or 'all'", file=sys.stderr)
        sys.exit(2)
    return nums

MODELS_TO_RUN = parse_models_flag(args.model)

print(
    f"Config: epochs={args.epochs}, batch={args.batch_size}, lr={args.lr}, "
    f"hidden={args.hidden}, rbf_centers={args.rbf_centers}, models={sorted(MODELS_TO_RUN)}"
)


#  Configuration from args

EPOCHS = args.epochs
BATCH_SIZE = args.batch_size
LEARNING_RATE = args.lr
HIDDEN_DIM = args.hidden
RBF_CENTERS = args.rbf_centers
DATA_FOLDER = args.data_folder
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

N_CLASSES = 10
N_FEATURES = 784

os.makedirs("saved_models", exist_ok=True)

#  Imports

try:
    from my_ml_lib.datasets import load_fashion_mnist, DatasetNotFoundError
    from my_ml_lib.model_selection import train_test_val_split
    from my_ml_lib.preprocessing import GaussianBasisFeatures
    from my_ml_lib.linear_models.classification import LogisticRegression
    from my_ml_lib.linear_models.classification import LogisticRegressionSGD
    from my_ml_lib.nn.autograd import Value
    from my_ml_lib.nn.modules.linear import Linear
    from my_ml_lib.nn.modules.activations import ReLU
    from my_ml_lib.nn.modules.containers import Sequential
    from my_ml_lib.nn.losses import CrossEntropyLoss
    from my_ml_lib.nn.optim import SGD
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure you are in the A3_FoML/ folder and my_ml_lib/ has correct _init_.py files.")
    raise


# Load Data

print("\n Loading Fashion-MNIST data")
try:
    X_data, y_data = load_fashion_mnist(data_folder=DATA_FOLDER, kind='train', normalize=True)
    print(f"Data loaded. X shape: {X_data.shape}, y shape: {y_data.shape}")
except DatasetNotFoundError as e:
    print(e)
    sys.exit(1)


#  Split

print("\n Splitting ")
X_train, X_val, X_test, y_train, y_val, y_test = train_test_val_split(
    X_data, y_data,
    train_size=0.70,
    val_size=0.15,
    test_size=0.15,
    shuffle=True,
    random_state=RANDOM_STATE
)
print(f"X_train_size: {X_train.shape}, X_val_size: {X_val.shape}, X_test_size: {X_test.shape}")


#  Helper Functions

def get_batches(X, y, batch_size):
    n = X.shape[0]
    idx = np.random.permutation(n)
    X_shuf, y_shuf = X[idx], y[idx]
    for i in range(0, n, batch_size):
        yield X_shuf[i:i+batch_size], y_shuf[i:i+batch_size]

def calculate_nn_accuracy(model, X, y):
    Xv = Value(X)
    logits = model(Xv)
    preds = np.argmax(logits.data, axis=1)
    return np.mean(preds == y)

def train_nn_model(model, loss_fn, optimizer, X_tr, y_tr, X_vl, y_vl,
                   name="Model", loss_save_path=None):
    print(f"\nTraining: {name} ")
    best_val = 0.0
    epoch_losses = []

    for epoch in range(EPOCHS):
        t0 = time.time()
        loss_sum = 0.0
        batches = 0

        for Xb, yb in get_batches(X_tr, y_tr, BATCH_SIZE):
            Xb_v = Value(Xb)
            logits = model(Xb_v)
            loss = loss_fn(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.data.item()
            batches += 1

        avg_loss = loss_sum / batches
        epoch_losses.append(avg_loss)
        val_acc = calculate_nn_accuracy(model, X_vl, y_vl)

        print(f"Epoch {epoch+1:02d}/{EPOCHS} | Time: {time.time()-t0:5.2f}s | "
              f"Train Loss: {avg_loss:7.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_val:
            best_val = val_acc

    if loss_save_path:
        with open(loss_save_path, "wb") as f:
            pickle.dump(epoch_losses, f)

    print(f"Training complete. Best Val Acc: {best_val:.4f}")
    return best_val, model, epoch_losses


#  Experiments 

results = {}

#(i) OvR Logistic Regression 
if 1 in MODELS_TO_RUN:
    print("\nExperiment 1: OvR Logistic Regression ")
    t0 = time.time()
    ovr_models = []
    print("Training 10 binary classifiers")
    for i in range(N_CLASSES):
        print(f"  class {i}", end="")
        y_bin = (y_train == i).astype(int)
        clf = LogisticRegressionSGD(alpha=0.1, max_iter=200, tol=1e-4,random_state=RANDOM_STATE)
        clf.fit(X_train, y_bin)
        ovr_models.append(clf)
        print(" done")
    print(f"OvR training time: {time.time()-t0:.2f}s")

    def predict_ovr(X, models):
        probas = np.column_stack([m.predict_proba(X)[:, 1] for m in models])
        return np.argmax(probas, axis=1)

    val_acc = np.mean(predict_ovr(X_val, ovr_models) == y_val)
    test_acc = np.mean(predict_ovr(X_test, ovr_models) == y_test)
    results["1. OvR Logistic (Q2)"] = {"val_acc": val_acc, "test_acc": test_acc}
else:
    print("\n[Skip] Experiment 1: OvR Logistic Regression")

# (ii) Softmax (Raw NN) 
if 2 in MODELS_TO_RUN:
    softmax = Sequential(Linear(N_FEATURES, N_CLASSES))
    loss_fn = CrossEntropyLoss(reduction='mean')
    opt = SGD(softmax.parameters(), lr=LEARNING_RATE)

    val_acc, softmax_model, _ = train_nn_model(
        softmax, loss_fn, opt,
        X_train, y_train, X_val, y_val,
        "Softmax Regression (Raw)",
        loss_save_path="softmax_losses.pkl"
    )
    test_acc = calculate_nn_accuracy(softmax_model, X_test, y_test)
    results["2. Softmax (Raw NN)"] = {"val_acc": val_acc, "test_acc": test_acc}
else:
    print("\n[Skip] Experiment 2: Softmax (Raw NN)")

# (iii) Softmax + Poly(d=2) → SKIPPED 
if 3 in MODELS_TO_RUN:
    print("\n--- Experiment 3: Softmax + Poly(d=2) ---")
    print("SKIPPED ")
    results["3. Softmax+Poly(d=2)"] = {"val_acc": 0.0, "test_acc": 0.0}
else:
    print("\n[Skip] Experiment 3: Softmax + Poly(d=2)")

#  (iv) Softmax + RBF (Gaussian) 
if 4 in MODELS_TO_RUN:
    print("\n--- Experiment 4: Softmax + Gaussian (RBF) ---")
    gauss = GaussianBasisFeatures(n_centers=RBF_CENTERS, sigma=5.0, random_state=RANDOM_STATE)
    X_train_rbf = gauss.fit_transform(X_train)
    X_val_rbf = gauss.transform(X_val)
    X_test_rbf = gauss.transform(X_test)
    print(f"RBF feature space: {X_train_rbf.shape}")

    rbf_model = Sequential(Linear(RBF_CENTERS, N_CLASSES))
    loss_fn = CrossEntropyLoss(reduction='mean')
    opt = SGD(rbf_model.parameters(), lr=LEARNING_RATE)

    val_acc, rbf_model_trained, _ = train_nn_model(
        rbf_model, loss_fn, opt,
        X_train_rbf, y_train, X_val_rbf, y_val,
        "Softmax + RBF",
        loss_save_path="rbf_losses.pkl"
    )
    test_acc = calculate_nn_accuracy(rbf_model_trained, X_test_rbf, y_test)
    results["4. Softmax+Gaussian"] = {"val_acc": val_acc, "test_acc": test_acc}
else:
    print("\n[Skip] Experiment 4: Softmax + Gaussian (RBF)")

# (v) 5. MLP 
mlp_trained = None
if 5 in MODELS_TO_RUN:
    mlp = Sequential(
        Linear(N_FEATURES, HIDDEN_DIM),
        ReLU(),
        Linear(HIDDEN_DIM, N_CLASSES)
    )
    loss = CrossEntropyLoss(reduction='mean')
    opt = SGD(mlp.parameters(), lr=LEARNING_RATE)

    val_acc, mlp_trained, _ = train_nn_model(
        mlp, loss, opt, X_train, y_train, X_val, y_val,
        "MLP (1 Hidden Layer)", loss_save_path="mlp_losses.pkl"
    )
    test_acc = calculate_nn_accuracy(mlp_trained, X_test, y_test)
    results["5. MLP (Raw NN)"] = {"val_acc": val_acc, "test_acc": test_acc}
else:
    print("\n[Skip] Experiment 5: MLP (1 Hidden Layer)")


#  Find and Save the SINGLE Best Model

print("\n Finding and Saving Best Model")

# Find the model name with the highest validation accuracy
best_model_name = max(results, key=lambda k: results[k]['val_acc'])
best_val_acc = results[best_model_name]['val_acc']

print(f"Best model determined by validation set: {best_model_name} (Val Acc: {best_val_acc:.4f})")

# Clear the saved_models directory to ensure only one model is saved
os.makedirs("saved_models", exist_ok=True)
for f in os.listdir("saved_models"):
    os.remove(os.path.join("saved_models", f))


if best_model_name == "1. OvR Logistic (Q2)":
    # ovr_models should still be in memory
    save_path = "saved_models/best_model.pkl"
    with open(save_path, "wb") as f:
        pickle.dump(ovr_models, f)
    print(f"Model saved to {save_path}")

elif best_model_name == "2. Softmax (Raw NN)":
    # softmax_model should still be in memory
    save_path = "saved_models/best_model.npz"
    params = list(softmax_model.parameters())
    np.savez(
        save_path,
        layer_0_weight=params[0].data,
        layer_0_bias=params[1].data,
    )
    print(f"Model saved to {save_path}")

elif best_model_name == "4. Softmax+Gaussian":
    # rbf_model_trained should still be in memory
    save_path = "saved_models/best_model.npz"
    params = list(rbf_model_trained.parameters())
    np.savez(
        save_path,
        layer_0_weight=params[0].data,
        layer_0_bias=params[1].data,
        # IMPORTANT: Also save the RBF centers, as they are part of the model!
        rbf_centers=gauss.centers_
    )
    print(f"Model saved to {save_path}")

elif best_model_name == "5. MLP (Raw NN)":
    # mlp_trained should still be in memory
    save_path = "saved_models/best_model.npz"
    params = list(mlp_trained.parameters())
    np.savez(
        save_path,
        layer_0_weight=params[0].data,
        layer_0_bias=params[1].data,
        layer_2_weight=params[2].data,
        layer_2_bias=params[3].data,
    )
    print(f"Model saved to {save_path}")

else:
    print(f"Warning: Best model '{best_model_name}' has no defined save logic.")




print("\n\nFinal Experiment Summary ")
print(f"{'Model':<27} | {'Best Validation Accuracy'} | {'Final Test Accuracy'}")
print(f"{'-'*27}+{'-'*14}+{'-'*16}")
for name, res in results.items():
    print(f"{name:<27} | {res['val_acc']:12.4f} {' '*12}| {res['test_acc']:14.4f}")
