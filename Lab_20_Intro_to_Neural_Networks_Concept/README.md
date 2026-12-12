# Lab 20: Intro to Neural Networks (Concept)

## Objective

Understand the basic structure of a neural network, how neurons process inputs, and how activation functions such as Sigmoid and ReLU work.

## 1. Neural Network Concepts

A neural network is a computing model inspired by the way biological brains process information. It consists of connected neurons arranged in layers.

### Neuron

A neuron receives input values, multiplies them by weights, adds a bias, and applies an activation function.

The weighted sum is:

\[
z = w_1x_1 + w_2x_2 + w_3x_3 + b
\]

The activation function transforms this result into the neuron's output.

### Activation Functions

**Sigmoid**

\[
\sigma(x)=\frac{1}{1+e^{-x}}
\]

- Produces values between 0 and 1.
- Commonly used in binary classification output layers.

**ReLU (Rectified Linear Unit)**

\[
ReLU(x)=\max(0,x)
\]

- Returns zero for negative inputs.
- Returns the input itself for positive values.
- Commonly used in hidden layers.

### Layers

- **Input layer:** Receives the input features.
- **Hidden layer:** Processes information using weights, biases, and activation functions.
- **Output layer:** Produces the final result or prediction.

## 2. Three-Layer Network Diagram

The generated diagram represents:

- Input layer: 3 neurons.
- Hidden layer: 2 neurons.
- Output layer: 1 neuron.
- Total: 6 neurons and 8 connections.

See `neural_network_diagram.svg`.

## 3. Terminology Summary

| Term | Explanation |
|---|---|
| Neuron | A processing unit that calculates an output from its inputs, weights, and bias. |
| Activation function | A function applied to a neuron's weighted sum to produce its output. |
| Input layer | The layer that receives the original data or features. |
| Hidden layer | The layer that learns patterns from the input. |
| Output layer | The layer that produces the network's final prediction. |
| Weight | A value that controls the influence of an input. |
| Bias | An additional value that shifts the neuron's weighted sum. |

## 4. Practical Validation

Executed `neural_network_concepts.py` using Python's standard library.

Actual results:

- Positive weighted sum: 2.3500
- Sigmoid activation: 0.9129
- ReLU activation: 2.3500
- Negative weighted sum: -2.1500
- Sigmoid activation: 0.1043
- ReLU activation: 0.0000
- Architecture: 3 input → 2 hidden → 1 output
- Neurons: 6
- Connections: 8

## 5. Files

- `neural_network_concepts.py` — activation function calculations and diagram generation.
- `neural_network_diagram.svg` — three-layer neural network diagram.
- `evidence/task_results.txt` — actual execution results.
- `README.md` — concepts, terminology, and practical summary.

## 6. Task Completion

- [x] Reviewed neurons, activation functions, and layers.
- [x] Implemented and checked Sigmoid and ReLU calculations.
- [x] Generated the required three-layer network diagram.
- [x] Summarized the required terminology.
- [x] Saved practical execution evidence.

**Conclusion:** The neural network concepts were reviewed and demonstrated through working Python calculations and a generated network diagram.
