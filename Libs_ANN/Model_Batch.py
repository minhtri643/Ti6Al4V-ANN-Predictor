try:
    import cupy as np
    # Test cuBLAS initialization early to catch Windows DLL Lazy-Load errors
    _ = np.tensordot(np.ones((2, 2)), np.ones((2, 2)), axes=1)
except Exception as e:
    import warnings
    warnings.warn(f"CuPy failed to load GPU core library (cuBLAS): {e}\n=> Automatically switched to NumPy (CPU). Please install 'cupy-cuda12x' to fix this.")
    import numpy as np
import math
import pickle
import sys

# Create an class Input Layer to execute a Forward Pass
class Input_Layer:
    # Just perform a forward pass
    def forward(self, inputs):
        self.output = inputs

# Class Model
class Model:
    def __init__(self):
        # Create an empty list of layers
        self.layers = []
        self.softmax_classifier_output = None

    def add(self, layer):
        self.layers.append(layer)

    def set(self, *, loss, optimizer, accuracy):
        #def set(self, *, optimizer):
        self.loss = loss
        self.optimizer = optimizer
        self.accuracy = accuracy

    def finalize(self):
        # Create an input layer
        self.input_layer = Input_Layer()
        # Count the number of layers in the model:
        layers_count = len(self.layers)
        # Init the list of trainable layers:
        self.trainable_layers = []
        for i in range(layers_count):
            if i == 0:
                self.layers[i].previous = self.input_layer
                self.layers[i].next = self.layers[i+1]
            elif i < (layers_count - 1):
                self.layers[i].previous = self.layers[i-1]
                self.layers[i].next = self.layers[i+1]
            else:
                self.layers[i].previous = self.layers[i-1]
                self.layers[i].next = self.loss
                self.output_layer_activation = self.layers[i]
            if hasattr(self.layers[i], 'weights'):
                self.trainable_layers.append(self.layers[i])
        # Update loss object with trainable layers
        self.loss.remember_trainable_layers(self.trainable_layers)

    def forward(self, X, training=True):
        # Ensure Input data is pushed to GPU (if using CuPy)
        X = np.asarray(X)
        #perform the forward pass in the model
        self.input_layer.forward(X)
        for layer in self.layers:
            layer.training = training
            layer.forward(layer.previous.output)
        return layer.output

    def backward(self, output, y):
        self.loss.backward(output, y)
        for layer in reversed(self.layers):
            layer.backward(layer.next.dinputs)

    def backward_for_jacobian(self, initial_dinputs):
        """
        Backpropagate a specific gradient (e.g. 1.0) to compute derivatives
        of the output w.r.t parameters (Jacobian row).
        """
        for layer in reversed(self.layers):
            if layer == self.layers[-1]:
                layer.backward(initial_dinputs)
            else:
                layer.backward(layer.next.dinputs)

    def train(self, X, y, validation_data_P=None, validation_data_L=None, epochs=1, batch_size=None, print_every=1, patience=15):
        self.accuracy.init(y)
        train_steps = 1
        if validation_data_P is not None:
            validation_steps = 1
            X_val, y_val = validation_data_P, validation_data_L
        if batch_size is not None:
            train_steps = len(X) // batch_size
            if train_steps * batch_size < len(X):
                train_steps += 1
            if validation_data_P is not None:
                validation_steps = len(X_val) // batch_size
                if validation_steps * batch_size < len(X_val):
                    validation_steps += 1
        
        best_val_loss = float('inf')
        epochs_no_improve = 0
        best_parameters = None
        self.history = {'loss': [], 'val_loss': []}

        # Main training loop
        for epoch in range(1, epochs + 1):
            self.loss.new_pass()
            self.accuracy.new_pass()
            self.optimizer.current_learning_rate = self.optimizer.learning_rate # Re-initilize LR
            self.optimizer.step = 0 # Re-initilize LR by putting step to 0
            
            for step in range(train_steps):
                if batch_size is None:
                    batch_X = X
                    batch_y = y
                else:
                    batch_X = X[step*batch_size:(step+1)*batch_size]
                    batch_y = y[step*batch_size:(step+1)*batch_size]
                
                # Push batch_X to GPU (if using CuPy) before applying Augmentation
                batch_X = np.asarray(batch_X)

                batch_y = np.asarray(batch_y)
                output = self.forward(batch_X, training=True)
                
                # Calculate loss
                data_loss, regularization_loss = self.loss.calculate(output, batch_y, include_regularization=True)
                loss = data_loss + regularization_loss
                
                # Calculate predictions and accuracy
                predictions = self.output_layer_activation.predictions(output)
                accuracy = self.accuracy.calculate(predictions, batch_y)
                
                # Back_propagate
                self.backward(output, batch_y)
                
                # Optimization
                self.optimizer.pre_update_params()
                for layer in self.trainable_layers:
                    self.optimizer.update_params(layer)
                self.optimizer.post_update_params()
                
                # --- Print progress bar ---
                progress = int((step + 1) / train_steps * 20)
                bar = "[" + "=" * progress + " " * (20 - progress) + "]"
                print(f"\rEpoch {epoch}/{epochs} {bar} - step {step+1}/{train_steps} - LR: {self.optimizer.current_learning_rate:.6f}", end="")
                sys.stdout.flush()

            epoch_data_loss, epoch_regularization_loss = self.loss.calculate_accumulated(include_regularization=True)
            epoch_loss = epoch_data_loss + epoch_regularization_loss
            epoch_accuracy = self.accuracy.calculate_accumulated()

            # if there is a validation data:
            if validation_data_P is not None:
                self.loss.new_pass()
                self.accuracy.new_pass()
                for step in range(validation_steps):
                    if batch_size is None:
                        batch_X = X_val
                        batch_y = y_val
                    else:
                        batch_X = X_val[step*batch_size:(step+1)*batch_size]
                        batch_y = y_val[step*batch_size:(step+1)*batch_size]
                    batch_y = np.asarray(batch_y)
                    output = self.forward(batch_X, training=False)
                    self.loss.calculate(output, batch_y, include_regularization=False)
                    predictions = self.output_layer_activation.predictions(output)
                    self.accuracy.calculate(predictions, batch_y)
                
                validation_loss = self.loss.calculate_accumulated()
                validation_accuracy = self.accuracy.calculate_accumulated()
                
                # Early Stopping Logic
                if float(validation_loss) < best_val_loss:
                    best_val_loss = float(validation_loss)
                    best_parameters = self.get_parameters()
                    epochs_no_improve = 0
                    val_improved = "(*)"  # Mark epoch with improvement
                else:
                    epochs_no_improve += 1
                    val_improved = ""

                # Final epoch summary with validation
                print(f"\rEpoch {epoch}/{epochs} [====================] - "
                      f"loss: {float(epoch_loss):.4f} - acc: {float(epoch_accuracy):.4f} - "
                      f"val_loss: {float(validation_loss):.4f} - val_acc: {float(validation_accuracy):.4f} {val_improved}")
                      
                self.history['loss'].append(float(epoch_loss))
                self.history['val_loss'].append(float(validation_loss))
               
                # stop train
                if epochs_no_improve >= patience:
                    print(f"\n[Early Stopping] Training stopped early at Epoch {epoch} because val_loss did not improve for {patience} epochs.")
                    break
            else:
                # Final epoch summary without validation
                print(f"\rEpoch {epoch}/{epochs} [====================] - "
                      f"loss: {float(epoch_loss):.4f} - acc: {float(epoch_accuracy):.4f}")

        # Restore weights of the best model if validation data exists
        if validation_data_P is not None and best_parameters is not None:
            self.set_parameters(best_parameters)
            print(f"Restored best model parameters (val_loss: {best_val_loss:.4f}).")

    def get_parameters(self):
        parameters = []
        for layer in self.trainable_layers:
            parameters.append(layer.get_parameters())
        return parameters

    def set_parameters(self, parameters):
        for parameters_set, layer in zip(parameters, self.trainable_layers):
            # Automatically push weights from Numpy (CPU) back to CuPy (GPU) when Loading model
            parameters_set = [np.asarray(p) for p in parameters_set]
            layer.set_parameters(*parameters_set)

    def get_flat_parameters(self):
        flat_params = []
        for layer in self.trainable_layers:
            weights, biases = layer.get_parameters()
            flat_params.extend(weights.flatten())
            flat_params.extend(biases.flatten())
        return np.array(flat_params)

    def set_flat_parameters(self, flat_array):
        idx = 0
        for layer in self.trainable_layers:
            weights, biases = layer.get_parameters()
            w_shape = weights.shape
            b_shape = biases.shape
            w_size = np.prod(w_shape)
            b_size = np.prod(b_shape)
            
            new_weights = flat_array[idx:idx+w_size].reshape(w_shape)
            idx += w_size
            new_biases = flat_array[idx:idx+b_size].reshape(b_shape)
            idx += b_size
            
            layer.set_parameters(np.asarray(new_weights), np.asarray(new_biases))

    def save_parameters(self, path):
        # Open a file in the binary write mode and save parameters to it
        with open(path, 'wb') as f:
            params = self.get_parameters()
            # Pull weights from CuPy (GPU) to Numpy (CPU) so Pickle can Save
            try:
                import cupy as cp
                def to_numpy(obj):
                    if isinstance(obj, cp.ndarray):
                        return cp.asnumpy(obj)
                    elif isinstance(obj, list):
                        return [to_numpy(x) for x in obj]
                    elif isinstance(obj, tuple):
                        return tuple(to_numpy(x) for x in obj)
                    return obj
                params = to_numpy(params)
            except Exception:
                pass
            pickle.dump(params, f)

    def load_parameters(self, path):
        # Open a file in the binary write mode and load its parameters
        with open(path, 'rb') as f:
            self.set_parameters(pickle.load(f))