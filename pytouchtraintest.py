import torch
import torch.nn as nn
import torch.optim as optim

# ============================================================================
# PART 1: COMPARING THE BASIC SCALAR ENGINE TO PYTORCH
# (The manual Tensor comparison shown in the video)
# ============================================================================

def torch_scalar_comparison():
    print("--- Running PyTorch Scalar Comparison ---")
    
    # We must explicitly cast to float64 (double) to exactly match Python's float precision
    x1 = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
    x2 = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    w1 = torch.tensor([-3.0], dtype=torch.float64, requires_grad=True)
    w2 = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([6.8813735870195432], dtype=torch.float64, requires_grad=True)

    # Forward pass through the same mathematical graph
    n = x1*w1 + x2*w2 + b
    o = torch.tanh(n)

    # Backward pass
    o.backward()

    print("o (output)   :", o.data.item())
    print("x1.grad      :", x1.grad.item())
    print("w1.grad      :", w1.grad.item())
    print("x2.grad      :", x2.grad.item())
    print("w2.grad      :", w2.grad.item())
    print("-" * 40 + "\n")


# ============================================================================
# PART 2: THE ENTIRE MLP & TRAINING LOOP IN PYTORCH
# (Modern PyTorch implementation of the exact micrograd model)
# ============================================================================

# Define the exact same MLP topology using PyTorch's native NN framework
class TorchMLP(nn.Module):
    def __init__(self):
        super().__init__()
        # 3 inputs -> 4 hidden -> 4 hidden -> 1 output
        self.mlp = nn.Sequential(
            nn.Linear(3, 4),
            nn.Tanh(),
            nn.Linear(4, 4),
            nn.Tanh(),
            nn.Linear(4, 1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.mlp(x)


def run_pytorch_training_loop():
    print("--- Starting PyTorch Optimization Loop ---")
    
    # 1. Initialize the model
    model = TorchMLP()

    # 2. Setup the exact dataset from the video
    # Inputs: 4 samples, 3 features each
    xs = torch.tensor([
        [2.0, 3.0, -1.0],
        [3.0, -1.0, 0.5],
        [0.5, 1.0, 1.0],
        [1.0, 1.0, -1.0],
    ], dtype=torch.float32)
    
    # Targets: Shape needs to match the model output shape [4, 1]
    ys = torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float32).unsqueeze(1)

    # 3. Setup SGD optimizer (mirroring the manual learning rate step)
    optimizer = optim.SGD(model.parameters(), lr=0.05)

    # 4. Optimization Loop
    for k in range(20):
        
        # Forward pass: compute predictions
        ypred = model(xs)
        
        # Calculate Loss (Mean Squared Error)
        # Using native PyTorch operations to match sum((yout - ygt)**2)
        loss = torch.sum((ypred - ys) ** 2)
        
        # Backward pass: Clear old gradients, compute new ones
        optimizer.zero_grad()
        loss.backward()
        
        # Update weights
        optimizer.step()
        
        print(f"Step {k:2d} | Loss: {loss.item():.6f}")

    # Print final results
    print("\nFinal predictions after training:")
    with torch.no_grad(): # Disable gradient tracking for inference
        predictions = model(xs)
        for i in range(len(xs)):
            print(f"Input: {xs[i].tolist()} -> Predicted: {predictions[i].item():.4f} (Target: {ys[i].item()})")


if __name__ == "__main__":
    # Run the scalar math example
    torch_scalar_comparison()
    
    # Run the complete model training pipeline
    run_pytorch_training_loop()
    