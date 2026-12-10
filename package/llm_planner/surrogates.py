"""The two surrogate models: fitting, prediction over the pool, and the driver's acquisition rule."""
from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

import numpy as np

MODELS = ("dkgp", "gpr")
MODEL_LABELS = {"dkgp": "DKL", "gpr": "GPR"}       # display labels for figures and tables; ids stay "dkgp"/"gpr"

#: engagegp.fit_dkgp settings. "dkgp" is the untuned deep-kernel GP (default learning rates);
#: "gpr" has no feature extractor, i.e. a plain GP on its 2-D input.
FIT_SETTINGS = {"dkgp": {"feature_dim": 4, "extractor_type": "fc"}, "gpr": {"extractor_type": None}}
DEFAULT_EPOCHS = 2000

_SEED_PRIME, _INT32_MAX = 100003, 2 ** 31 - 1


def fit_seed(seed: int, n_measured: int) -> int:
    """Deterministic RNG seed for the fit made with ``n_measured`` points in run ``seed``."""
    return (seed * _SEED_PRIME + n_measured) % _INT32_MAX


def set_seeds(s: int) -> None:
    import torch

    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def fit_model(X: np.ndarray, y: np.ndarray, model: str, epochs: int = DEFAULT_EPOCHS):
    """Train one surrogate from scratch on (X, y)."""
    from engagegp import fit_dkgp

    _, _, fitted, _ = fit_dkgp(X, y, num_epochs=epochs, verbose=False, device="cpu", **FIT_SETTINGS[model])
    return fitted


def predict(fitted, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Posterior (mean, std) at ``X`` in response units.

    The GP's input transform is applied to the extracted features before the model is called, so that
    test points live in the same geometry as the training points.
    """
    import torch

    fitted.eval()
    with torch.no_grad():
        feats = fitted.feature_extractor(torch.from_numpy(np.array(X, dtype=float)))
        mvn = fitted.gp_model(fitted.gp_model.input_transform(feats))
        mean = mvn.mean.cpu().numpy().squeeze()
        std = mvn.variance.clamp_min(0.0).sqrt().cpu().numpy().squeeze()
    return mean, std


def fit_predict(problem: dict, selected: Sequence[int], seed: int,
                epochs: int = DEFAULT_EPOCHS) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Refit both models on the measured pixels; return each model's (mean, std) over the whole pool."""
    sel = list(selected)
    fields = {}
    for m in MODELS:
        set_seeds(fit_seed(seed, len(sel)))
        fields[m] = predict(fit_model(problem["X"][m][sel], problem["y"][sel], m, epochs), problem["X"][m])
    return fields


def proposals(mean: np.ndarray, std: np.ndarray, beta: float, selected: Sequence[int], k: int = 1) -> List[int]:
    """The ``k`` unmeasured pixels with the lowest mu - beta * sigma. The first is the driver's choice."""
    acq = np.asarray(mean, dtype=float) - beta * np.asarray(std, dtype=float)
    acq[np.asarray(list(selected), dtype=int)] = np.inf
    return [int(i) for i in np.argsort(acq, kind="stable")[:k]]
