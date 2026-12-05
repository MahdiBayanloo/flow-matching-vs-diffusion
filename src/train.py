"""
train.py -- One generic training loop used by BOTH methods.

The only difference between training a flow-matching model and a DDPM is the
loss function called on each minibatch; everything else (batching, optimizer,
logging, seeding) is identical. Keeping a single loop guarantees that our
method comparison uses the exact same training budget and schedule.
"""

import time
import numpy as np
import torch


def set_seed(seed):
    """Seed random generators; not a guarantee of bitwise determinism."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(model, data, loss_fn, epochs=200, batch_size=256, lr=1e-3,
          device="cpu", log_every=50, seed=0, opt=None, start_epoch=0):
    """Train `model` on tensor `data` with `loss_fn(model, batch) -> scalar`.

    loss_fn is either flow_matching.flow_matching_loss or DDPM(...).loss.
    opt/start_epoch allow resuming from a checkpoint (used by the sweep
    scripts on time-limited machines); by default training starts fresh.
    Returns list of per-epoch mean losses (for the epochs run in this call).
    """
    if start_epoch == 0:
        set_seed(seed)
    model.to(device).train()
    if opt is None:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(data)
    history = []
    t0 = time.time()
    for ep in range(start_epoch + 1, epochs + 1):
        perm = torch.randperm(n)
        ep_loss, n_batches = 0.0, 0
        for i in range(0, n, batch_size):
            xb = data[perm[i:i + batch_size]].to(device)
            loss = loss_fn(model, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item()
            n_batches += 1
        history.append(ep_loss / n_batches)
        if ep % log_every == 0 or ep == start_epoch + 1:
            print(f"  epoch {ep:4d}/{epochs}  loss {history[-1]:.4f}  "
                  f"({time.time() - t0:.0f}s)")
    return history
