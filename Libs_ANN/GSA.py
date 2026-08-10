import numpy as np

class GravitationalSearchAlgorithm:
    def __init__(self, model, X_train, y_train, X_val, y_val, pop_size=50, iterations=100, G0=100, alpha=20):
        self.model = model
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.pop_size = pop_size
        self.iterations = iterations
        self.G0 = G0
        self.alpha = alpha
        
        self.chromosome_length = len(model.get_flat_parameters())
        
        # Position and Velocity Initialization
        self.X = np.random.randn(self.pop_size, self.chromosome_length) * 0.1
        self.V = np.zeros((self.pop_size, self.chromosome_length))
        
        self.fitness = np.zeros(self.pop_size)
        
        self.best_solution = None
        self.best_fitness = np.inf # For GSA, we usually minimize, so lower is better (MSE)
        self.history = {'loss': [], 'val_loss': []}

    def evaluate_fitness(self, position, is_val=False):
        self.model.set_flat_parameters(position)
        
        X = self.X_val if is_val else self.X_train
        y = self.y_val if is_val else self.y_train
        
        output = self.model.forward(X, training=False)
        mse = np.mean((output - y)**2)
        return mse

    def run(self):
        print(f"Starting GSA Optimization: Pop={self.pop_size}, Iter={self.iterations}")
        
        for iter in range(self.iterations):
            # 1. Evaluate fitness
            for i in range(self.pop_size):
                self.fitness[i] = self.evaluate_fitness(self.X[i], is_val=False)
                
                if self.fitness[i] < self.best_fitness:
                    self.best_fitness = self.fitness[i]
                    self.best_solution = self.X[i].copy()
            
            # Validation tracking
            val_fitness = self.evaluate_fitness(self.best_solution, is_val=True)
            self.history['loss'].append(self.best_fitness)
            self.history['val_loss'].append(val_fitness)
            
            print(f"\rGSA Iter {iter+1}/{self.iterations} - Train MSE: {self.best_fitness:.6f} - Val MSE: {val_fitness:.6f}", end="")
            
            # 2. Update G
            G = self.G0 * np.exp(-self.alpha * iter / self.iterations)
            
            # 3. Calculate Mass
            best = np.min(self.fitness)
            worst = np.max(self.fitness)
            
            # Avoid division by zero
            if best == worst:
                M = np.ones(self.pop_size)
            else:
                m = (self.fitness - worst) / (best - worst)
                M = m / np.sum(m)
            
            # 4. Calculate Force and Acceleration
            F = np.zeros((self.pop_size, self.chromosome_length))
            for i in range(self.pop_size):
                for j in range(self.pop_size):
                    if i != j:
                        dist = np.linalg.norm(self.X[i] - self.X[j])
                        # Small epsilon to prevent division by zero
                        force = G * (M[i] * M[j]) / (dist + np.finfo(float).eps) * (self.X[j] - self.X[i])
                        F[i] += np.random.rand() * force
            
            # Acceleration a = F / M (M is inertial mass, we assume M_a = M_i)
            # To avoid division by zero, we use F directly or F/M[i] safely
            a = np.zeros_like(F)
            for i in range(self.pop_size):
                if M[i] > 0:
                    a[i] = F[i] / M[i]
                else:
                    a[i] = F[i]
            
            # 5. Update Velocity and Position
            r1 = np.random.rand(self.pop_size, self.chromosome_length)
            self.V = r1 * self.V + a
            self.X = self.X + self.V
            
        print("\nGSA Optimization Complete.")
        
        # Apply the best position back to the model
        self.model.set_flat_parameters(self.best_solution)
        self.model.history = self.history
