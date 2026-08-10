import sys
from pathlib import Path

# Add Libs_ANN to sys.path so we can import it
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import Libs_ANN.Dense as Dense
import Libs_ANN.Activation as Activation
import Libs_ANN.Loss as Loss

import Libs_ANN.Accuracy as Accuracy
import Libs_ANN.Model_Batch as Model_Batch

def build_ann(n_inputs=3, n_hidden=2, n_outputs=1, learning_rate=0.01, seed=42):
    """
    Builds the 3-2-1 custom ANN regressor as specified in the paper and requirements.
    Input layer: 3 neurons
    Hidden layer: n_hidden neurons, Tanh activation (Xavier initialized)
    Output layer: 1 neuron, Linear activation
    Loss: Mean Squared Error
    Optimizer: Adam
    """
    import numpy as np
    
    # Try to set cupy seed if it's being used, otherwise numpy
    try:
        import cupy as cp
        cp.random.seed(seed)
    except Exception:
        pass
    np.random.seed(seed)
    
    model = Model_Batch.Model()
    
    # Hidden layer
    hidden_layer = Dense.Dense(n_inputs, n_hidden, weight_init='xavier')
    model.add(hidden_layer)
    model.add(Activation.Activation_Tanh())
    
    # Output layer
    output_layer = Dense.Dense(n_hidden, n_outputs) # Default random init
    model.add(output_layer)
    model.add(Activation.Activation_Linear())
    
    # Config
    loss_function = Loss.Loss_MeanSquaredError()
    accuracy = Accuracy.Accuracy_Regression()
    
    model.set(loss=loss_function, optimizer=None, accuracy=accuracy)
    model.finalize()
    
    return model
