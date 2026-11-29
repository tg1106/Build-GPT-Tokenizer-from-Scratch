# Day 17: the bigram model in PyTorch: embedding table, cross_entropy, optimizer, training loop.
# Run from the project root:  venv_gpt/bin/python src/bigram_torch.py

import torch
import torch.nn as nn
import torch.nn.functional as F  # F holds functions such as cross_entropy and softmax

torch.manual_seed(1)  # fixed seed: same starting table and same batches every run

with open("data/input.txt", encoding="utf-8") as f:
    text = f.read()
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
V = len(chars)  # 65

ids = torch.tensor([stoi[ch] for ch in text])
xs, ys = ids[:-1], ids[1:]  # input characters and the characters that follow them

# nn.Embedding(V, V) is a V x V table of numbers that PyTorch can train.
# Looking up row x gives the logits for the next character (day 13: W[x]).
emb = nn.Embedding(V, V)

# Check: looking up a row is the same as one-hot @ table.
x = torch.tensor([stoi["t"]])
one_hot = F.one_hot(x, V).float()  # shape (1, 65): a single 1 at the id of 't'
assert torch.allclose(one_hot @ emb.weight, emb(x))


# Loss over all pairs. no_grad() tells PyTorch not to record a graph: we only measure here.
# The 65x65 log-probability table avoids building a 1.1-million-row matrix.
def full_loss():
    with torch.no_grad():
        logp = F.log_softmax(emb.weight, dim=1)  # dim=1: softmax along each row
        return -logp[xs, ys].mean().item()


print(f"start loss {full_loss():.4f}  (blind guess is {torch.log(torch.tensor(float(V))).item():.4f})")

# SGD is plain gradient descent: p -= lr * p.grad, as on day 13.
opt = torch.optim.SGD(emb.parameters(), lr=100.0)
batch = 16384
for step in range(1, 1001):
    pick = torch.randint(len(xs), (batch,))  # random pair numbers
    logits = emb(xs[pick])  # forward: scores for the next character
    loss = F.cross_entropy(logits, ys[pick])  # softmax and -log p in one call
    opt.zero_grad()  # reset the grads (they accumulate)
    loss.backward()  # backward: fills .grad on the table
    opt.step()  # step: p -= lr * p.grad
    if step % 200 == 0:
        print(f"step {step:4}  loss {full_loss():.4f}")

print(f"\ncounting model (day 12): 2.4526 | trained here: {full_loss():.4f}")
assert full_loss() < 2.49  # day 13's hand-written version reached 2.4639


# Sample text: look up the row of the last character, softmax, draw the next one.
def sample(start, n):
    out = [stoi[start]]
    with torch.no_grad():
        for _ in range(n):
            probs = F.softmax(emb(torch.tensor([out[-1]])), dim=1)  # shape (1, 65)
            out.append(torch.multinomial(probs, num_samples=1).item())  # draw one id by its probability
    return "".join(itos[i] for i in out)


print("\nsampled text:")
print(sample("\n", 200))
