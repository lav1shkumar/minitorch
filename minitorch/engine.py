class Value:
    """Stores a single scalar value and its gradient, supporting autograd."""

    def __init__(self, data, _children=(), _op=''):
        self.data = data
        self.grad = 0.0

        # For autograd graph construction
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op  # operation label (for debugging)

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward

        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward

        return out

    def __pow__(self, exponent):
        assert isinstance(exponent, (int, float)), "Exponent must be int/float."
        out = Value(self.data ** exponent, (self,), f'**{exponent}')

        def _backward():
            self.grad += exponent * (self.data ** (exponent - 1)) * out.grad
        out._backward = _backward

        return out

    def relu(self):
        out = Value(self.data if self.data > 0 else 0.0, (self,), 'ReLU')

        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward

        return out

    def backward(self):
        """Backpropagate gradients through the computation graph."""
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # Seed gradient
        self.grad = 1.0

        # Backprop in reverse topological order
        for node in reversed(topo):
            node._backward()

    # unary ops
    def __neg__(self): 
        return self * -1
    
    # addition family
    def __radd__(self, other): 
        return self + other

    def __sub__(self, other): 
        return self + (-other)

    def __rsub__(self, other): 
        return other + (-self)

    # multiplication family
    def __rmul__(self, other): 
        return self * other

    # division family
    def __truediv__(self, other): 
        return self * (other ** -1)

    def __rtruediv__(self, other): 
        return other * (self ** -1)

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"
