import cgp
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


# Load in the data
def load_data():
    filepath = os.path.join('data', 'iris.data')
    df = pd.read_csv(filepath, header=None, names=['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'class'])
    # Map classes to integers
    class_mapping = {'Iris-setosa': 0, 'Iris-versicolor': 1, 'Iris-virginica': 2}
    df['class'] = df['class'].map(class_mapping)

    values = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']].values

    labels = df['class'].values

    # This splits ensures there is some number of samples of each class
    X_train, X_test, y_train, y_test = train_test_split(values, labels, test_size=0.2, stratify=labels, random_state=42)
    return X_train, X_test, y_train, y_test 

X_train, X_test, y_train, y_test = load_data()

# Fitness function
def objective(individual):
    # Already has score
    if not individual.fitness_is_None():
        return individual

    # Compile the graph, into a function that does take numpy input
    f = individual.to_numpy()

    # Pass in the data and compute the grpah function
    outputs = f(X_train[:, 0], X_train[:, 1], X_train[:, 2], X_train[:, 3])

    # To list, and look for constants
    processed_outputs = []
    for y_out in outputs:
        # Safety catch: If any specific output node wired itself to a ConstantFloat
        if np.isscalar(y_out):
            y_out = np.full(y_train.shape, y_out)
        processed_outputs.append(y_out)

    # Stack the 3 arrays
    y_pred_matrix = np.column_stack(processed_outputs)
    
    # Argmax on the values on the prediction
    predicted_classes = np.argmax(y_pred_matrix, axis=1)
    
    # Fitness is classification accuracy
    accuracy = np.mean(y_train == predicted_classes)
    
    # Assign it to property
    individual.fitness = accuracy
    return individual


# Parameters
n_parents = 10
seed = 44

genome_params = {
    "n_inputs": 4,
    "n_outputs": 3,
    "n_columns": 12,       
    "n_rows": 6,
    "levels_back": 12,     
    "primitives": (cgp.Add, cgp.Sub, cgp.Mul, cgp.Div, cgp.ConstantFloat),
}

ea_params = {"n_offsprings": 15, "tournament_size": 2, "n_processes": 1, "mutation_rate": 0.1}
evolve_params = {"max_generations": 300, "termination_fitness": 1.0}

if __name__ == "__main__":
    print("Initializing Population")
    population = cgp.Population(n_parents,seed, genome_params=genome_params)
    ea = cgp.ea.MuPlusLambda(**ea_params)


    print("Starting evolution")
    cgp.evolve(population, objective, ea, **evolve_params, print_progress=True)
    
    train_acc = population.champion.fitness * 100
    print(f"\nEvolution Complete... Training Accuracy: {train_acc:.2f}%")

    # Veryfing on testing dataset
    best_f = population.champion.to_numpy()

    outputs_test = best_f(X_test[:, 0], X_test[:, 1], X_test[:, 2], X_test[:, 3])
    
    processed_test = []
    for y_out in outputs_test:
        if np.isscalar(y_out):
            y_out = np.full(y_test.shape, y_out)
        processed_test.append(y_out)

    y_pred_matrix_test = np.column_stack(processed_test)
    predicted_classes_test = np.argmax(y_pred_matrix_test, axis=1)
    
    # Calculate Test Accuracy
    test_acc = np.mean(y_test == predicted_classes_test) * 100
    print(f"Final Test Accuracy: {test_acc:.2f}%")