# 🧬 Cartesian Genetic Programming – Iris Classification

This project explores **Cartesian Genetic Programming (CGP)** for classifying the Iris dataset. Instead of using a conventional machine learning classifier, the model evolves a computational graph whose structure and operations are optimized through evolutionary search.

Two approaches were implemented:

* **Floating-point CGP** using arithmetic operations such as addition, subtraction, multiplication, and division.
* **4-bit CGP** using custom digital logic gates (`AND`, `OR`, `XOR`, `NOT`) after quantizing the Iris features into 4-bit values.

The CGP models use the four flower measurements as inputs and produce three outputs corresponding to the three Iris classes. The predicted class is selected using `argmax`, while **classification accuracy** is used as the fitness function.

## 4-bit CGP

For the digital-logic variant, the continuous Iris features are quantized into 16 equal-frequency bins, giving each input a value from `0` to `15`. The evolved graphs then operate using only bitwise logic operations.

The 4-bit version was evaluated over **30 independent evolutionary runs**:

| Statistic | Test Accuracy |
| --------- | ------------: |
| Mean      |         85.3% |
| Median    |         86.7% |
| Best      |         93.3% |

For comparison, the floating-point CGP baseline achieved approximately **93%** test accuracy, while the restricted 4-bit logical architecture achieved approximately **85%**.

## Technologies

* Python
* [hal-cgp](https://github.com/lm2-poly/hal-cgp)
* NumPy
* Pandas
* scikit-learn
* Matplotlib

The project was created as part of the **Bio-Inspired Computers (BIN)** course.
