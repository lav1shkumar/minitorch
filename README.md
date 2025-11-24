# minitorch

**Automatic Differentiation Engine & Mini Neural Network Library**

`minitorch` is a small, educational library for building neural networks and understanding automatic differentiation. It provides a PyTorch-like interface for tensor operations and building computation graphs.

## Features

- **Automatic Differentiation**: Supports reverse-mode autodiff (backpropagation).
- **Tensor Operations**: Basic tensor arithmetic and operations.
- **Neural Network Layers**: Includes implementations of `Linear`, `ReLU`, and `Sigmoid` layers.
- **Visualization**: Tools for visualizing computation graphs and decision boundaries.

## Installation

To install the required dependencies, run:

```bash
pip install -r requirements.txt
```

## Usage

### Running the Demo

The `demo.ipynb` notebook demonstrates how to use `minitorch` to train a simple neural network on a classification task.

To run the demo:

1.  Ensure you have installed the dependencies.
2.  Open `demo.ipynb` in Jupyter Notebook or JupyterLab.
3.  Run the cells to train the model and visualize the results.

### Example Code

```python
from minitorch.engine import Value
from minitorch.nn import MLP

# Initialize a model
model = MLP(2, [16, 16, 1]) # 2-layer neural network

# Forward pass
x = [Value(1.0), Value(2.0)]
output = model(x)
print(output)
```

## License

This project is open-source.
