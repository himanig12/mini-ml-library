A3-Foundations of Machine learning(FoML)

Name: Himani
Roll NO: AI24BTECH11011
Course code: AI2000

data/  -> this is empty , put spambase, fashion-mist_test.csv and fashion-mist_test here
my_ml_lib/  
│   The complete Python package containing all implemented modules:  
│   ├── datasets/          → Data loading utilities  
│   ├── linear_models/     → Logistic Regression, LDA, etc. 
                              • Added LogisticRegressionSGD in /classification/._logistic.py for stochastic gradient descent-based training.  
│   ├── model_selection/   → Train-test-validation splitting  
│   ├── naive_bayes/       → Naive Bayes classifiers  
│   ├── preprocessing/     → Polynomial and Gaussian feature transformers  
│   └── nn/                → Custom neural network framework (autograd, modules, optimizers)  

saved_models/  
│   Contains the saved best-performing model file:  
│   └── best_mlp.npz  

run_spam_experiment.py  
│   code for Question 3 (Spambase experiment).  
│   Run this script directly to reproduce the spam classification results.  

visualize.py  
│   code for Question 4 — generates and saves the computational graph visualization as  
│   example_computational_graph.png.  

train_model.py  
│   code for Question 5 (Fashion-MNIST).  
│   Implements and compares five models:  
│   - OvR Logistic Regression  
│   - Softmax Regression (Raw NN)  
│   - Softmax + Polynomial (skipped for high dimensionality)  
│   - Softmax + Gaussian (RBF)  
│   - MLP (1 hidden layer)  
│  
│   This is the CLI version (Option B). 
│   Additionally, it saves:  
│   - Loss curves for each NN model (.pkl files)  
│   - The best MLP model weights in saved_models/best_mlp.npz.

plot_losses.py
| generates final loss plot

create_best_model.py
| A helper script that defines and initializes the best model architecture (MLP) for loading the saved weights.


How to run:

Prerequisites:

pip install numpy matplotlib graphviz

You also need to install Graphviz and ensure its dot executable is available in your system PATH.

Q3: Spambase Experiment
    
    python run_spam_experiments.py

Q4: Visualization

    python visualize.py
This will create example_computational_graph.png

Q5: Capstone Showdown
    
    COMMAND LINE ARGUMENTS:


   The train_model.py script can be run with several customizable parameters.  
   tHIS is the full list of available command-line arguments:

| Argument      | Type| Default | Description |
|---------------|-----|---------|--------------|
| --model       | str | "all" | Models to run. Options: 'all' or comma-separated list of model IDs (1,2,3,4,5). <br> → 1=OvR Logistic, 2=Softmax, 3=Poly, 4=Gaussian (RBF), 5=MLP. |
| --epochs      | int | 20    | Number of training epochs. |
| --batch-size  | int | 64    | Mini-batch size for training. |
| --lr          |float| 0.05   | Learning rate for optimizers. |
| --hidden      | int | 128   | Hidden layer size for the MLP model. |
| --rbf-centers | int | 784   | Number of centers used for RBF (Gaussian) features. |
| --data-folder | str | path to 'data/' folder | Path to the folder containing Fashion-MNIST and Spambase datasets. |




| ID | Model | Description |
|----|--------|-------------|
| 1 | OvR Logistic Regression | One-vs-Rest binary classifiers (10 total). |
| 2 | Softmax Regression | Single-layer neural network with softmax output. |
| 3 | Poly (degree=2) | Polynomial feature expansion (skipped by default). |
| 4 | Softmax + Gaussian (RBF) | RBF features followed by a linear classifier. |
| 5 | MLP (1 Hidden Layer) | Multilayer Perceptron with ReLU activation. |


For loss curve: python plot_losses.py

Best Model Architecture:

Best Model: MLP with layers [784, 128, ReLU, 10]
- Input: 784 (flattened Fashion-MNIST image)  
- Hidden Layer: 128 units  
- Activation: ReLU  
- Output: 10 (one per class)

This model was implemented using the custom Autograd framework and trained with SGD (lr = 0.1, batch = 64, epochs = 20).
It achieved the highest validation and test accuracy across all experiments.
The exact architecture is defined in create_best_model.py within the initialize_best_model() function and matches the weights saved in saved_models/best_model.npz.