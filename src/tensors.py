# Day 15: tensors and matmul in PyTorch, reproducing the NumPy results of days 3 and 4.
# Run from the project root:  venv_gpt/bin/python src/tensors.py

import numpy as np
import torch

# Day 3: vector, length, dot product.
a = torch.tensor([3.0, 4.0])
print("a:", a, "| shape:", a.shape)
print("length of a:", a.norm().item())  # same as sqrt(3*3 + 4*4)
assert a.norm().item() == 5.0

x = torch.tensor([1, 2, 3])
y = torch.tensor([4, 5, 6])
print("\ndot:", torch.dot(x, y).item())  # 1*4 + 2*5 + 3*6
assert torch.dot(x, y).item() == 32

# Day 4: matrix multiply, shapes, transpose.
A = torch.tensor([[1, 2], [3, 4]])
B = torch.tensor([[5, 6], [7, 8]])
print("\nA @ B:\n", A @ B)
assert (A @ B == torch.tensor([[19, 22], [43, 50]])).all()

C = torch.tensor([[1, 2, 3], [4, 5, 6]])  # shape (2, 3)
D = torch.tensor([[1, 0], [0, 1], [1, 1]])  # shape (3, 2)
print("C", tuple(C.shape), "@ D", tuple(D.shape), "->", tuple((C @ D).shape))
try:
    C @ C
except RuntimeError:  # PyTorch raises RuntimeError where NumPy raised ValueError
    print("C @ C fails: inner sizes 3 and 2 differ")
print("C @ C.T:\n", C @ C.T)
assert (C @ C.T == torch.tensor([[14, 32], [32, 77]])).all()

# Data types: whole numbers are int64, decimals float32 (NumPy uses float64).
print("\ndtypes:", torch.tensor([1, 2]).dtype, torch.tensor([1.0]).dtype, "| numpy:", np.array([1.0]).dtype)

# NumPy and PyTorch convert into each other, so earlier results can be checked directly.
np_A, np_B = np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[5.0, 6.0], [7.0, 8.0]])
from_torch = (torch.from_numpy(np_A) @ torch.from_numpy(np_B)).numpy()
assert np.allclose(from_torch, np_A @ np_B)  # allclose: equal up to tiny rounding
print("torch and numpy agree on A @ B:", from_torch.tolist())
