import torch

# Standard Python float (64-bit)
python_num = 3.14 

# PyTorch tensor default (32-bit / Single Precision)
tensor_num = torch.tensor([3.14]) 

print(tensor_num.dtype) 
# Output: torch.float32