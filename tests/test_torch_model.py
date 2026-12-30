import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.torch_compare import NAME, markdown, merge_row  # noqa: E402
from src.torch_model import TorchMLPClassifier, TorchModelError, build_network  # noqa: E402


def data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5)).astype("float32")
    return X, (X[:, 0] + X[:, 1] > 0).astype(int)


def small(**kwargs):
    return TorchMLPClassifier(hidden=(8,), max_epochs=4, batch_size=32, device="cpu", **kwargs)


def test_forward_shape():
    assert build_network(5, [8, 4], 0.1)(torch.zeros(3, 5)).shape == (3, 1)


def test_probabilities_are_valid_and_repeatable():
    X, y = data()
    a = small().fit(X, y).predict_proba(X)
    b = small().fit(X, y).predict_proba(X)
    assert a.shape == (len(X), 2)
    np.testing.assert_allclose(a.sum(axis=1), 1, rtol=1e-6)
    np.testing.assert_allclose(a, b)


def test_save_load_roundtrip(tmp_path):
    X, y = data()
    model = small().fit(X, y)
    model.save(tmp_path / "m.pt")
    loaded = TorchMLPClassifier.load(tmp_path / "m.pt", device="cpu")
    np.testing.assert_allclose(loaded.predict_proba(X), model.predict_proba(X))


def test_a_leftover_batch_of_one_row_does_not_break_batchnorm():
    X, y = data(100)
    # 100 rows, 15% held out leaves 85 = 7 * 12 + 1
    TorchMLPClassifier(hidden=(8,), max_epochs=1, batch_size=12, device="cpu").fit(X, y)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_input_is_rejected(bad):
    X, y = data()
    X[0, 0] = bad
    with pytest.raises(ValueError, match="NaN or infinite"):
        small().fit(X, y)


def test_bad_inputs_and_unfitted_use(tmp_path):
    X, y = data()
    with pytest.raises(ValueError, match="both classes"):
        small().fit(X, np.zeros(len(X)))
    with pytest.raises(TorchModelError, match="not fitted"):
        small().predict_proba(X)
    with pytest.raises(TorchModelError, match="not found"):
        TorchMLPClassifier.load(tmp_path / "missing.pt")
    with pytest.raises(ValueError, match="features"):
        small().fit(X, y).predict_proba(X[:, :3])


def test_merge_row_replaces_and_markdown_reports_a_loss():
    base = pd.DataFrame([{"model": "logreg", "strategy": "baseline", "pr_auc": 0.7, "pr_auc_fold_std": 0.01,
                          "roc_auc": 0.8, "fit_seconds": 1.0}])
    row = {**base.iloc[0].to_dict(), "model": NAME, "pr_auc": 0.6}
    table = merge_row(merge_row(base, row), row)
    assert table["model"].tolist() == ["logreg", NAME]
    cal = pd.DataFrame([{"method": "none", "pr_auc": 0.6, "brier": 0.2, "ece": 0.1}])
    text = markdown(table, cal)
    assert "ranks 2 of 2" in text and "behind by more than" in text
