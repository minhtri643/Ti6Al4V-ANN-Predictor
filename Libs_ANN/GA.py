import numpy as np

class GeneticAlgorithm:
    def __init__(self, model, X_train, y_train, X_val, y_val, pop_size=50, generations=100, mutation_rate=0.1):
        self.model = model
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        
        # Determine chromosome length based on the current model parameters
        self.chromosome_length = len(model.get_flat_parameters())
        
        # Initialize population
        self.population = np.random.randn(self.pop_size, self.chromosome_length) * 0.1
        self.fitness = np.zeros(self.pop_size)
        self.best_chromosome = None
        self.best_fitness = -np.inf
        self.history = {'loss': [], 'val_loss': []}

    def evaluate_fitness(self, chromosome, is_val=False):
        self.model.set_flat_parameters(chromosome)
        
        X = self.X_val if is_val else self.X_train
        y = self.y_val if is_val else self.y_train
        
        output = self.model.forward(X, training=False)
        self.model.loss.calculate(output, y, include_regularization=False)
        mse = np.mean((output - y)**2)
        
        return -mse  # We maximize fitness, so we return negative MSE

    def prepare_selection(self):
        # Ranking selection probabilities
        # Sort indices by fitness (ascending, so best is at the end)
        sorted_indices = np.argsort(self.fitness)
        ranks = np.zeros(self.pop_size)
        for rank, idx in enumerate(sorted_indices):
            ranks[idx] = rank + 1  # Ranks 1 to N (N is best)
        
        total_rank = np.sum(ranks)
        self.selection_probs = ranks / total_rank

    def select(self):
        # Ranking selection
        idx = np.random.choice(self.pop_size, p=self.selection_probs)
        return self.population[idx]

    def crossover(self, parent1, parent2):
        # Single point crossover
        pt = np.random.randint(1, self.chromosome_length)
        child1 = np.concatenate([parent1[:pt], parent2[pt:]])
        child2 = np.concatenate([parent2[:pt], parent1[pt:]])
        return child1, child2

    def mutate(self, chromosome):
        mask = np.random.rand(self.chromosome_length) < self.mutation_rate
        mutations = np.random.randn(self.chromosome_length) * 0.1
        chromosome[mask] += mutations[mask]
        return chromosome

    def run(self):
        print(f"Starting GA Optimization: Pop={self.pop_size}, Gen={self.generations}")
        for gen in range(self.generations):
            # Evaluate fitness
            for i in range(self.pop_size):
                self.fitness[i] = self.evaluate_fitness(self.population[i], is_val=False)
                
                if self.fitness[i] > self.best_fitness:
                    self.best_fitness = self.fitness[i]
                    self.best_chromosome = self.population[i].copy()
            
            # Validation tracking for the best individual
            val_fitness = self.evaluate_fitness(self.best_chromosome, is_val=True)
            self.history['loss'].append(-self.best_fitness)
            self.history['val_loss'].append(-val_fitness)
            
            print(f"\rGA Gen {gen+1}/{self.generations} - Train MSE: {-self.best_fitness:.6f} - Val MSE: {-val_fitness:.6f}", end="")
            
            self.prepare_selection()
            
            # Create new population
            new_population = [self.best_chromosome.copy()]  # Elitism
            
            while len(new_population) < self.pop_size:
                p1 = self.select()
                p2 = self.select()
                c1, c2 = self.crossover(p1, p2)
                new_population.append(self.mutate(c1))
                if len(new_population) < self.pop_size:
                    new_population.append(self.mutate(c2))
                    
            self.population = np.array(new_population)
            
        print("\nGA Optimization Complete.")
        
        # Apply the best chromosome back to the model
        self.model.set_flat_parameters(self.best_chromosome)
        
        # Add history to model so it can be saved/plotted
        self.model.history = self.history
