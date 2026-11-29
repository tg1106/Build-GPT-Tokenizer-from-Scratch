# Day 16: PyTorch autograd, checked against our own Value engine from days 8-10.
# Run from the project root:  venv_gpt/bin/python src/autograd.py

import torch

from value import Value  # our own engine, from the same folder


# Each expression is written once. It works on Value and on torch tensors,
# because both support *, +, **, .exp() and .tanh().
def simple(a, b, c):
    return a * b + c


def neuron(x, w, b):
    return (x * w + b).tanh()


def branching(x):
    return (x**2 + x.exp()).tanh()  # x feeds two paths


def torch_grads(f, values):
    # requires_grad=True: "track every operation on this". float64 to match Python's decimals.
    ts = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in values]
    out = f(*ts)  # * unpacks the list into separate arguments
    out.backward()  # fills .grad on every input
    return [t.grad.item() for t in ts]


def value_grads(f, values):
    vs = [Value(v) for v in values]
    f(*vs).backward()
    return [v.grad for v in vs]


for name, f, values in [
    ("a*b + c", simple, [2.0, -3.0, 10.0]),
    ("tanh(x*w + b)", neuron, [0.5, 2.0, -0.5]),
    ("tanh(x^2 + e^x)", branching, [0.3]),
]:
    mine, theirs = value_grads(f, values), torch_grads(f, values)
    print(f"{name:16} Value: {[round(g, 4) for g in mine]}  torch: {[round(g, 4) for g in theirs]}")
    for m, t in zip(mine, theirs):
        assert abs(m - t) < 1e-9

# grad_fn is the remembered operation, like our _op.
x = torch.tensor(2.0, requires_grad=True)
d = x * 3 + 1
print("\nd =", d.item(), "| grad_fn:", d.grad_fn.name())  # name() prints the operation's name

# .grad accumulates, as in our Value. Rebuild the graph and call backward again: the grads add up.
for _ in range(2):
    (x * 3).backward()
print("x.grad after two backward calls:", x.grad.item())  # 3 + 3
assert x.grad.item() == 6.0
x.grad.zero_()  # reset: the trailing _ means "changes the tensor in place"
print("after zero_():", x.grad.item())
assert x.grad.item() == 0.0
