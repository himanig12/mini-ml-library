import numpy as np
import pandas as pd
import os # Useful for joining paths

class DatasetNotFoundError(Exception):
    """Custom exception for when a dataset file is not found."""
    pass

def load_spambase(data_folder="data", filename="spambase.data", download_url=None):
    """
    Loads the UCI Spambase dataset from a local file.

    Args:
        data_folder (str): The folder where dataset files are stored.
        filename (str): The name of the spambase data file.
        download_url (str, optional): URL to download from if file not found.
                                       (Implementation of download is optional).

    Returns:
        tuple: (X, y) numpy arrays, features and labels.

    Raises:
        DatasetNotFoundError: If the dataset file cannot be found.
    """
    file_path = os.path.join(data_folder, filename)
    if not os.path.exists(file_path):
        # Optional: Add code here to download from download_url if provided
        raise DatasetNotFoundError(
            f"Dataset file not found at {file_path}. "
            f"Please download it from the UCI ML Repository and place it in the '{data_folder}' directory."
        )

    # The spambase data has no header and is comma-separated
    # TODO: Load data using np.loadtxt or pd.read_csv
    df = pd.read_csv(file_path, header=None)

    features = df.iloc[:, :-1].to_numpy()
    labels = df.iloc[:, -1].to_numpy() 

    return features, labels

def load_fashion_mnist(data_folder="data", kind="train", normalize=True):
    
    path = os.path.join(data_folder, "fashion-mnist_train.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found: {path}\nPut fashion-mnist_train.csv in data/")

    print(f"Loading {path}...")
    data = np.loadtxt(path, delimiter=',', skiprows=1)
    X = data[:, 1:].astype(np.float32)
    y = data[:, 0].astype(int)

    if normalize:
        X = X / 255.0

    print(f"Loaded X: {X.shape}, y: {y.shape}")
    return X, y