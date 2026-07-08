import matplotlib.pyplot as plt
import pickle
import sys

print("Generating training loss plot...")

# --- Load the saved loss curves ---
# These files are created by train_model.py
try:
    with open('softmax_losses.pkl', 'rb') as f:
        softmax_losses = pickle.load(f)
except FileNotFoundError:
    print("Warning: 'softmax_losses.pkl' not found. Skipping.")
    softmax_losses = None

try:
    with open('rbf_losses.pkl', 'rb') as f:
        rbf_losses = pickle.load(f)
except FileNotFoundError:
    print("Warning: 'rbf_losses.pkl' not found. Skipping.")
    rbf_losses = None

try:
    with open('mlp_losses.pkl', 'rb') as f:
        mlp_losses = pickle.load(f)
except FileNotFoundError:
    print("Warning: 'mlp_losses.pkl' not found. Skipping.")
    mlp_losses = None

if not any([softmax_losses, rbf_losses, mlp_losses]):
    print("Error: No .pkl loss files found. Run 'train_model.py' first.")
    sys.exit(1)

# --- Create the plot ---
plt.figure(figsize=(10, 6))

if softmax_losses:
    plt.plot(softmax_losses, label='Softmax (Raw)')
    
if rbf_losses:
    plt.plot(rbf_losses, label='Softmax + RBF')

if mlp_losses:
    plt.plot(mlp_losses, label='MLP')



plt.title('Training Loss Curves for Autograd Models')
plt.xlabel('Epochs')
plt.ylabel('Average Training Loss (Cross-Entropy)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

# Save the plot to a file
output_filename = 'autograd_loss_curves.png'
plt.savefig(output_filename)

print(f"Plot saved successfully as '{output_filename}'")