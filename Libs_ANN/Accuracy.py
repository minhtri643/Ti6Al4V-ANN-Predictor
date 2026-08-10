try:
    import cupy as np
    # Test cuBLAS initialization early to catch Windows DLL Lazy-Load errors
    _ = np.tensordot(np.ones((2, 2)), np.ones((2, 2)), axes=1)
except Exception as e:
    import warnings
    warnings.warn(f"CuPy failed to load GPU core library (cuBLAS): {e}\n=> Automatically switched to NumPy (CPU). Please install 'cupy-cuda12x' to fix this.")
    import numpy as np
import math

class Accuracy:
    def calculate(self, predictions, y):
        comparisons = self.compare(predictions,y)
        self.accumulated_sum += float(np.sum(comparisons))
        self.accumulated_count += len(comparisons)
        accuracy = np.mean(comparisons)
        return accuracy
        
    def calculate_accumulated(self):
        accuracy = self.accumulated_sum / (self.accumulated_count + 1)
        return accuracy
        
    def new_pass(self):
        self.accumulated_sum = 0
        self.accumulated_count = 0
        
class Accuracy_Regression(Accuracy):
    def __init__(self):
        self.precision = None
        self.accumulated_sum = 0
        self.accumulated_count = 0
        
    def init(self, y, reinit = False):
        if self.precision is None or reinit:
            self.precision = np.std(y) / 250
            
    def compare(self, predictions, y):
        return np.absolute(predictions - y) < self.precision
        
class Accuracy_Categorical(Accuracy):
    def init(self,y):
        self.accumulated_sum = 0
        self.accumulated_count = 0
        
    def compare(self, predictions, y):
        output = predictions
        predictions = np.argmax(output, axis = 1)
        
        if len(y.shape) == 2:
            y = np.argmax(y, axis = 1)
            
        return (predictions == y)