import cgp
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import KBinsDiscretizer
import matplotlib.pyplot as plt
import random


# Defining custom Logic gates
# We need to set the np.int() so it passes some check
class LogicAnd(cgp.OperatorNode):
    _arity = 2
    _def_output = "np.bitwise_and(np.int8(x_0), np.int8(x_1))"
    _def_numpy_output = "np.bitwise_and(np.int8(x_0), np.int8(x_1))"

class LogicOr(cgp.OperatorNode):
    _arity = 2
    _def_output = "np.bitwise_or(np.int8(x_0), np.int8(x_1))"
    _def_numpy_output = "np.bitwise_or(np.int8(x_0), np.int8(x_1))"

class LogicXor(cgp.OperatorNode):
    _arity = 2
    _def_output = "np.bitwise_xor(np.int8(x_0), np.int8(x_1))"
    _def_numpy_output = "np.bitwise_xor(np.int8(x_0), np.int8(x_1))"

class LogicNot(cgp.OperatorNode):
    _arity = 1
    # XOR with 15 (1111 in binary) flips 4-bit numbers
    # Using 15 and not 252 is crutial, so it doesnt flip the first 4 bits
    _def_output = "np.bitwise_xor(np.int8(x_0), 15)"
    _def_numpy_output = "np.bitwise_xor(np.int8(x_0), 15)"

# Register custom gates into the hal-cgp system
cgp.node.register(LogicAnd)
cgp.node.register(LogicOr)
cgp.node.register(LogicXor)
cgp.node.register(LogicNot)



def convergence_graph(history):
    plt.figure(figsize=(8, 5))
    
    plt.plot(history, label="Best Fitness", color="red", linewidth=2)
    
    plt.title("CGP Fitness Convergence (4-Bit Architecture)")
    plt.xlabel("Generation")
    plt.ylabel("Fitness (Accuracy)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    
    plt.savefig("convergence_4bit.png", dpi=300)
    print("Saved graph.")


def load_4bit_data():
    filepath = os.path.join('data', 'iris.data')
    df = pd.read_csv(filepath, header=None, names=['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'class'])
    # Map classes to integers
    class_mapping = {'Iris-setosa': 0, 'Iris-versicolor': 1, 'Iris-virginica': 2}
    df['class'] = df['class'].map(class_mapping)

    values = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']].values

    labels = df['class'].values
    

    # Split the feature naumbers into 16 bins, with equal number of samples, and us it as quantization
    est = KBinsDiscretizer(n_bins=16, encode='ordinal', strategy='quantile')
    X_quantized = est.fit_transform(values).astype(np.int8)


    # This splits ensures there is some number of samples of each class
    X_train, X_test, y_train, y_test = train_test_split(X_quantized, labels, test_size=0.2, stratify=labels, random_state=42)
    return X_train, X_test, y_train, y_test

X_train, X_test, y_train, y_test = load_4bit_data()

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


n_parents = 10

genome_params = {
    "n_inputs": 4,
    "n_outputs": 3,
    "n_columns": 25,
    "n_rows": 6,
    "levels_back": 25,
    "primitives": (LogicAnd, LogicOr, LogicXor, LogicNot),
}

ea_params = {"n_offsprings": 10, "tournament_size": 2, "n_processes": 1, "mutation_rate": 0.3}
evolve_params = {"max_generations": 400, "termination_fitness": 1.0}

CONVERGENCE_GRAPH = False

if __name__ == "__main__":
    NUM_RUNS = 30
    print(f"Starting {NUM_RUNS} runs for 4-bit CGP")
    print("-" * 50)

    results = {
        "Seed": [],
        "Train_Acc": [],
        "Test_Acc": []
    }
    for i in range(NUM_RUNS):
        current_seed = random.randint(1, 999999)

        population = cgp.Population(n_parents, current_seed, genome_params=genome_params)
        ea = cgp.ea.MuPlusLambda(**ea_params)

        if CONVERGENCE_GRAPH:
            # Callback function to get data for fitness convergenca graph
            history = []
            def recording_callback(pop):
                history.append(pop.champion.fitness)

            cgp.evolve(population, objective, ea, **evolve_params, print_progress=False,callback=recording_callback)
        else:
            cgp.evolve(population, objective, ea, **evolve_params, print_progress=False)
        train_acc = population.champion.fitness * 100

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
        
        test_acc = np.mean(y_test == predicted_classes_test) * 100

        if CONVERGENCE_GRAPH:
            convergence_graph(history)

        # Save results
        results["Seed"].append(current_seed)
        results["Train_Acc"].append(train_acc)
        results["Test_Acc"].append(test_acc)
        
        print(f"Run {i+1:02d}/{NUM_RUNS} | Seed: {current_seed:06d} | Train: {train_acc:.2f}% | Test: {test_acc:.2f}%")

    print("-" * 50)
    print("All runs completed")

    # Get the statistics
    df_results = pd.DataFrame(results)
    print("--- STATISTICAL SUMMARY TABLE ---")
    print(df_results[['Train_Acc', 'Test_Acc']].describe().round(2))
    
    # Generate the Boxplot
    plt.figure(figsize=(7, 6))
    
    box_data = [df_results["Train_Acc"], df_results["Test_Acc"]]
    
    box = plt.boxplot(box_data, labels=["Training Accuracy", "Testing Accuracy"], patch_artist=True)
    
    colors = ["#88b4c3", "#cd9099"]
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
        
    plt.title(f"CGP Accuracy Distribution over {NUM_RUNS} Runs (4-Bit)")
    plt.ylabel("Accuracy (%)")
    
    # Tick ever 5
    plt.yticks(np.arange(0, 101, 5))

    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    plt.ylim(0, 100)
    
    plt.tight_layout()
    plt.savefig("boxplot_4bit.png", dpi=300)
    print("Saved boxplot")
    
    plt.show()