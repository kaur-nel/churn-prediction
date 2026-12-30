"""PyTorch MLP with a scikit-learn interface, so it runs through the same CV, pipeline and calibration code.

Early stopping uses a stratified slice of the rows given to `fit`, so the held-out CV fold is never seen.
"""

from pathlib import Path
from typing import Any

import numpy as np
import torch
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import build_preprocessor


class TorchModelError(Exception):
    """Raised when the network cannot be trained, saved or loaded."""


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def build_network(n_features: int, hidden: list[int], dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = n_features
    for size in hidden:
        layers += [nn.Linear(width, size), nn.BatchNorm1d(size), nn.ReLU(), nn.Dropout(dropout)]
        width = size
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


def _matrix(X: Any) -> np.ndarray:
    values = np.asarray(X, dtype=np.float32)
    if values.ndim != 2 or len(values) == 0:
        raise ValueError("X must be a non-empty 2-D table")
    if not np.isfinite(values).all():
        raise ValueError("X contains NaN or infinite values")
    return values


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """MLP with BatchNorm and dropout, weighted BCE loss, AdamW, LR scheduling and early stopping on PR-AUC."""

    def __init__(
        self,
        hidden: tuple[int, ...] = (64, 32),
        dropout: float = 0.3,
        lr: float = 0.001,
        weight_decay: float = 0.01,
        batch_size: int = 64,
        max_epochs: int = 100,
        patience: int = 12,
        validation_fraction: float = 0.15,
        seed: int = 42,
        device: str = "auto",
    ) -> None:
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.seed = seed
        self.device = device

    def fit(self, X: Any, y: Any) -> "TorchMLPClassifier":
        values, labels = _matrix(X), np.asarray(y)
        if len(labels) != len(values) or set(np.unique(labels).tolist()) != {0, 1}:
            raise ValueError("y must match X in length and contain both classes 0 and 1")
        if self.batch_size < 2:
            raise ValueError("batch_size must be at least 2 (BatchNorm needs two rows)")
        torch.manual_seed(self.seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        device = pick_device(self.device)
        x_fit, x_val, y_fit, y_val = train_test_split(
            values, labels, test_size=self.validation_fraction, stratify=labels, random_state=self.seed
        )
        # A leftover batch of one row would break BatchNorm, so drop it.
        loader = DataLoader(
            TensorDataset(torch.from_numpy(x_fit), torch.from_numpy(y_fit.astype(np.float32))),
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=len(x_fit) % self.batch_size == 1,
            generator=torch.Generator().manual_seed(self.seed),
        )
        model = build_network(values.shape[1], list(self.hidden), self.dropout).to(device)
        pos_weight = torch.tensor(float((y_fit == 0).sum() / (y_fit == 1).sum()), device=device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4)
        x_val_t = torch.from_numpy(x_val).to(device)
        best, best_state, best_epoch, waited = -1.0, None, 0, 0
        for epoch in range(1, self.max_epochs + 1):
            model.train()
            for xb, yb in loader:
                opt.zero_grad()
                loss = loss_fn(model(xb.to(device)).squeeze(1), yb.to(device))
                if not torch.isfinite(loss):
                    raise ValueError(f"loss is not finite at epoch {epoch}; lower the learning rate")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                score = float(average_precision_score(y_val, model(x_val_t).squeeze(1).cpu().numpy()))
            scheduler.step(score)
            if score > best + 1e-4:
                best, best_epoch, waited = score, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                waited += 1
                if waited >= self.patience:
                    break
        model.load_state_dict(best_state)
        self.model_ = model.eval()
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = values.shape[1]
        self.best_epoch_ = best_epoch
        self.best_val_pr_auc_ = best
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """(n, 2) array of [P(stay), P(churn)]. With pos_weight these are not calibrated probabilities."""
        if not hasattr(self, "model_"):
            raise TorchModelError("This model is not fitted yet")
        values = _matrix(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {values.shape[1]} features, the model was fitted on {self.n_features_in_}")
        device = next(self.model_.parameters()).device
        with torch.no_grad():
            p = torch.sigmoid(self.model_(torch.from_numpy(values).to(device))).squeeze(1).cpu().numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def save(self, path: str | Path) -> None:
        """Save the best checkpoint."""
        if not hasattr(self, "model_"):
            raise TorchModelError("This model is not fitted yet")
        params = {**self.get_params(), "hidden": list(self.hidden)}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        state = {k: v.cpu() for k, v in self.model_.state_dict().items()}
        torch.save({"params": params, "n_features": self.n_features_in_, "state": state}, path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "TorchMLPClassifier":
        """Load onto `device`, whatever device the file was saved from."""
        if not Path(path).is_file():
            raise TorchModelError(f"Checkpoint not found: {path}")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        out = cls(**{**saved["params"], "hidden": tuple(saved["params"]["hidden"]), "device": device})
        model = build_network(saved["n_features"], list(out.hidden), out.dropout)
        model.load_state_dict(saved["state"])
        out.model_ = model.to(pick_device(device)).eval()
        out.classes_ = np.array([0, 1])
        out.n_features_in_ = saved["n_features"]
        return out


def build_torch_pipeline(cfg: dict[str, Any]) -> ImbPipeline:
    """The same preprocessing as the other models (fitted on the training part only), then the network."""
    params = dict(cfg["torch_model"])
    params["hidden"] = tuple(params["hidden"])
    drop = cfg["models"].get("logreg_drop_columns", [])
    steps = list(build_preprocessor(drop).steps)
    steps.append(("model", TorchMLPClassifier(seed=cfg["project"]["random_seed"], **params)))
    return ImbPipeline(steps)
