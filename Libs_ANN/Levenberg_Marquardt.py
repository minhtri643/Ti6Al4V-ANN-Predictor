import numpy as np

class LevenbergMarquardt:
    def __init__(self, model, initial_damping=0.001, damping_inc=10.0, damping_dec=0.1, max_damping=1e10, min_damping=1e-8):
        self.model = model
        self.mu = initial_damping
        self.damping_inc = damping_inc
        self.damping_dec = damping_dec
        self.max_damping = max_damping
        self.min_damping = min_damping
        self.history = {'loss': [], 'val_loss': []}

    def compute_jacobian_analytic(self, X):
        """
        Computes the Jacobian matrix analytically.
        J_ij = d(residual_i) / d(theta_j) = - d(y_pred_i) / d(theta_j)
        """
        N = X.shape[0]
        n_params = len(self.model.get_flat_parameters())
        J = np.zeros((N, n_params))
        
        for i in range(N):
            x_i = X[i:i+1] # Shape (1, n_inputs)
            self.model.forward(x_i, training=False)
            
            # Backpropagate -1.0 to get - d(y_pred) / d(theta)
            self.model.backward_for_jacobian(np.array([[-1.0]]))
            
            flat_grads = []
            for layer in self.model.trainable_layers:
                flat_grads.extend(layer.dweights.flatten())
                flat_grads.extend(layer.dbiases.flatten())
            
            J[i, :] = np.array(flat_grads)
            
        return J

    def compute_jacobian_fd(self, X, y, epsilon=1e-5):
        """
        Computes the Jacobian matrix using finite differences (for testing).
        """
        N = X.shape[0]
        flat_params = self.model.get_flat_parameters()
        n_params = len(flat_params)
        J = np.zeros((N, n_params))
        
        y_pred = self.model.forward(X, training=False)
        e_base = (y - y_pred).flatten()
        
        for j in range(n_params):
            params_plus = flat_params.copy()
            params_plus[j] += epsilon
            self.model.set_flat_parameters(params_plus)
            y_pred_plus = self.model.forward(X, training=False)
            e_plus = (y - y_pred_plus).flatten()
            
            J[:, j] = (e_plus - e_base) / epsilon
            
        self.model.set_flat_parameters(flat_params)
        return J

    def evaluate_mse(self, X, y):
        y_pred = self.model.forward(X, training=False)
        return np.mean((y - y_pred)**2)

    def train(self, X_train, y_train, X_val, y_val, max_epochs=1000, performance_goal=0.0, max_val_fails=6, min_grad=1e-5):
        best_val_loss = float('inf')
        best_weights = self.model.get_flat_parameters()
        val_fails = 0
        
        print("Starting Levenberg-Marquardt Optimization")
        
        for epoch in range(max_epochs):
            # 1. Forward pass & compute residuals
            y_pred = self.model.forward(X_train, training=False)
            e = y_train - y_pred
            current_mse = np.mean(e**2)
            
            # Record history
            val_mse = self.evaluate_mse(X_val, y_val)
            self.history['loss'].append(current_mse)
            self.history['val_loss'].append(val_mse)
            
            print(f"\rLM Epoch {epoch+1}/{max_epochs} - Train MSE: {current_mse:.6f} - Val MSE: {val_mse:.6f} - mu: {self.mu:.1e}", end="")
            
            # Check stopping criteria
            if current_mse <= performance_goal:
                print("\n[Early Stopping] Performance goal met.")
                break
                
            if val_mse < best_val_loss:
                best_val_loss = val_mse
                best_weights = self.model.get_flat_parameters()
                val_fails = 0
            else:
                val_fails += 1
                if val_fails >= max_val_fails:
                    print(f"\n[Early Stopping] Validation fails reached {max_val_fails}.")
                    break
            
            # 2. Compute Jacobian
            J = self.compute_jacobian_analytic(X_train)
            
            # 3. Compute LM update
            # H = J^T J + mu * I
            # g = J^T e
            # H * delta = g
            JTJ = np.dot(J.T, J)
            JTe = np.dot(J.T, e).flatten()
            
            # Check gradient norm for stopping
            if np.linalg.norm(JTe) < min_grad:
                print("\n[Early Stopping] Minimum gradient reached.")
                break
                
            I = np.eye(JTJ.shape[0])
            
            step_accepted = False
            while not step_accepted:
                H_lm = JTJ + self.mu * I
                try:
                    delta = np.linalg.solve(H_lm, -JTe)
                except np.linalg.LinAlgError:
                    # Fallback to pseudo-inverse if singular/ill-conditioned
                    delta, _, _, _ = np.linalg.lstsq(H_lm, -JTe, rcond=None)
                
                # Propose new weights
                current_weights = self.model.get_flat_parameters()
                new_weights = current_weights + delta
                
                # Evaluate new weights
                self.model.set_flat_parameters(new_weights)
                y_pred_new = self.model.forward(X_train, training=False)
                new_mse = np.mean((y_train - y_pred_new)**2)
                
                if new_mse < current_mse:
                    # Success: accept step, decrease damping
                    self.mu = max(self.mu * self.damping_dec, self.min_damping)
                    step_accepted = True
                else:
                    # Failure: reject step, increase damping, try again
                    self.model.set_flat_parameters(current_weights) # Revert
                    self.mu = min(self.mu * self.damping_inc, self.max_damping)
                    if self.mu >= self.max_damping:
                        print("\n[Early Stopping] Maximum damping reached.")
                        step_accepted = True # Break loop to stop training
                        break
            
            if self.mu >= self.max_damping:
                break
                
        print("\nLM Optimization Complete.")
        self.model.set_flat_parameters(best_weights)
        self.model.history = self.history
