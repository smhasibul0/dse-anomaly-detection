"""LSTM encoder-decoder autoencoder (Malhotra et al., 2016) and its training loop.

The encoder reads a window and keeps its last hidden state as the code. The decoder gets
the code at every step and rebuilds the window. The anomaly score of a window is the
squared reconstruction error of its last day, so each day is scored by the window that
ends on it.
"""
import copy

import numpy as np
import torch
from torch import nn

from src.seeds import set_seed


class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features: int = 1, hidden: int = 32, layers: int = 1, dropout: float = 0.0):
        super().__init__()
        drop = dropout if layers > 1 else 0.0
        self.encoder = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=drop)
        self.decoder = nn.LSTM(hidden, hidden, layers, batch_first=True, dropout=drop)
        self.out = nn.Linear(hidden, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.encoder(x)
        code = h[-1].unsqueeze(1).repeat(1, x.shape[1], 1)
        dec, _ = self.decoder(code)
        return self.out(dec)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_ae(train_x: np.ndarray, val_x: np.ndarray, seed: int, hidden: int = 32, layers: int = 1,
             lr: float = 1e-3, batch: int = 64, max_epochs: int = 100, patience: int = 10,
             model: LSTMAutoencoder | None = None, verbose: bool = False):
    """Train on train_x, early-stop on mean validation reconstruction loss.

    Pass `model` to continue training an existing network (fine-tuning). Returns the
    model with the best validation loss and a list of (epoch, train_loss, val_loss).
    """
    set_seed(seed)
    dev = device()
    if model is None:
        model = LSTMAutoencoder(train_x.shape[2], hidden, layers)
    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    tx = torch.from_numpy(train_x)
    vx = torch.from_numpy(val_x).to(dev)

    best, best_state, wait, log = np.inf, None, 0, []
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(tx), generator=gen)
        total = 0.0
        for i in range(0, len(tx), batch):
            xb = tx[perm[i:i + batch]].to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(vx), vx).item()
        log.append((epoch, total / len(tx), val_loss))
        if verbose:
            print(f"  epoch {epoch:3d}  train {total / len(tx):.4f}  val {val_loss:.4f}")
        if val_loss < best - 1e-6:
            best, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, log


@torch.no_grad()
def last_day_errors(model: LSTMAutoencoder, x: np.ndarray, batch: int = 1024) -> np.ndarray:
    """Squared reconstruction error of the last day of each window, one column per input."""
    model.eval()
    dev = next(model.parameters()).device
    out = [(model(xb) - xb)[:, -1, :].pow(2).cpu().numpy()
           for xb in (torch.from_numpy(x[i:i + batch]).to(dev) for i in range(0, len(x), batch))]
    return np.concatenate(out).astype(float) if out else np.empty((0, x.shape[2]))


@torch.no_grad()
def score(model: LSTMAutoencoder, x: np.ndarray, batch: int = 1024) -> np.ndarray:
    """Squared reconstruction error of the last day of each window."""
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i:i + batch]).to(dev)
        err = (model(xb) - xb)[:, -1, :].pow(2).sum(dim=1)
        out.append(err.cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)
