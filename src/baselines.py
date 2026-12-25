"""Reference detectors that read the same windows as the autoencoder (thesis Section 3.8.1).

Every detector here and the autoencoder reduce a window to the squared error of its last
day, one value per input. `day_score` divides each input's error by its mean over the
training windows and adds them up, so no input dominates because its errors are larger.
"""
import numpy as np


def day_score(err: np.ndarray, train_err: np.ndarray) -> np.ndarray:
    return (err / train_err.mean(axis=0)).sum(axis=1)


def magnitude_errors(x: np.ndarray) -> np.ndarray:
    """Squared input of the last day: the error of a model that reconstructs nothing."""
    return x[:, -1, :].astype(float) ** 2


class LinearAE:
    """Linear autoencoder: projection of the flattened window on its first `code` principal
    components, fitted on the training windows. Deterministic."""

    def __init__(self, train_x: np.ndarray, code: int):
        f = train_x.reshape(len(train_x), -1).astype(float)
        self.mean = f.mean(axis=0)
        self.comp = np.linalg.svd(f - self.mean, full_matrices=False)[2][:code]

    def errors(self, x: np.ndarray) -> np.ndarray:
        f = x.reshape(len(x), -1).astype(float) - self.mean
        e = (f - f @ self.comp.T @ self.comp).reshape(x.shape)
        return e[:, -1, :] ** 2
