import math
import random

# ============================================================================
# 1. THE CORE ENGINE (Value Object with Autograd)
# ============================================================================

class Value:
    """ Stores a single scalar value and its gradient """
    
    def __init__(self, data, _children=(), _op='', label=''):
        self.data = data
        self.grad = 0.0          # Keeps track of the derivative of the output w.r.t this node
        self._prev = set(_children)
        self._op = _op
        self.label = label
        self._backward = lambda: None # Default empty function for leaf nodes

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        
        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        
        return out

    def __radd__(self, other): # Handles cases like: 2 + Value()
        return self + other

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        
        return out

    def __rmul__(self, other): # Handles cases like: 2 * Value()
        return self * other

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data**other, (self,), f'**{other}')

        def _backward():
            self.grad += (other * (self.data ** (other - 1))) * out.grad
        out._backward = _backward

        return out

    def __sub__(self, other): # self - other
        return self + (-other)

    def __rsub__(self, other): # other - self
        return other + (-self)

    def __truediv__(self, other): # self / other
        return self * (other**-1)

    def __rtruediv__(self, other): # other / self
        return other * (self**-1)

    def __neg__(self): # -self
        return self * -1

    def tanh(self):
        x = self.data
        t = (math.exp(2*x) - 1) / (math.exp(2*x) + 1)
        out = Value(t, (self,), 'tanh')
        
        def _backward():
            self.grad += (1 - t**2) * out.grad
        out._backward = _backward
        
        return out

    def exp(self):
        x = self.data
        out = Value(math.exp(x), (self,), 'exp')
        
        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        
        return out

    def backward(self):
        """ Executes the backpropagation using topological sorting """
        topo = []
        visited = set()
        
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
                
        build_topo(self)
        
        # Set base case gradient to 1
        self.grad = 1.0
        # Backprop through the sorted graph in reverse order
        for node in reversed(topo):
            node._backward()


# ============================================================================
# 2. NEURAL NETWORK MODULES (Neuron, Layer, MLP)
# ============================================================================

class Module:
    """ Base class to handle parameter zeroing and collection """
    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self):
        return []

class Neuron(Module):
    """ A single artificial neuron with weights and bias """
    def __init__(self, nin):
        # Initialize random weights between -1 and 1
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))

    def __call__(self, x):
        # raw activation: w * x + b
        act = sum((wi*xi for wi, xi in zip(self.w, x)), self.b)
        out = act.tanh()
        return out

    def parameters(self):
        return self.w + [self.b]

class Layer(Module):
    """ A layer containing multiple neurons """
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]

class MLP(Module):
    """ Multi-Layer Perceptron network """
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i+1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


# ============================================================================
# 3. TRAINING LOOP EXAMPLE (The Final Segment of the Video)
# ============================================================================

if __name__ == "__main__":
    # 1. Initialize a 3-input Multi-Layer Perceptron (2 hidden layers of 4 neurons, 1 output neuron)
    model = MLP(3, [4, 4, 1])

    # 2. Setup a tiny binary classification dataset
    xs = [
        [2.0, 3.0, -1.0],
        [3.0, -1.0, 0.5],
        [0.5, 1.0, 1.0],
        [1.0, 1.0, -1.0],
    ]
    ys = [1.0, -1.0, -1.0, 1.0] # Intended ground-truth targets

    print("--- Starting Optimization Loop ---")
    
    # 3. Optimization Step
    for k in range(20):
        
        # Forward pass: Compute predictions
        ypred = [model(x) for x in xs]
        
        # Calculate Loss (Mean Squared Error)
        loss = sum([(yout - ygt)**2 for ygt, yout in zip(ys, ypred)])
        
        # Backward pass: Reset gradients and calculate new ones
        model.zero_grad()
        loss.backward()
        
        # Update Weights & Biases (Gradient Descent)
        learning_rate = 0.05
        for p in model.parameters():
            p.data += -learning_rate * p.grad
            
        print(f"Step {k:2d} | Loss: {loss.data:.6f}")

    print("\nFinal predictions after training:")
    for i, x in enumerate(xs):
        print(f"Input: {x} -> Predicted: {model(x).data:.4f} (Target: {ys[i]})")