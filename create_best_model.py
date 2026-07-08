# create_best_model.py
from my_ml_lib.nn.modules.linear import Linear
from my_ml_lib.nn.modules.activations import ReLU
from my_ml_lib.nn.modules.containers import Sequential



# The required initialization function

def initialize_best_model():
    """
    This function MUST return an instance of  best model's architecture.
    It must match the architecture that was saved in 'best_model.npz'.
    """
    
 
    N_FEATURES = 784
    N_CLASSES = 10
    
    
    HIDDEN_DIM = 128 
    

    model = Sequential(
        Linear(N_FEATURES, HIDDEN_DIM),
        ReLU(),
        Linear(HIDDEN_DIM, N_CLASSES)
    )
    
    return model