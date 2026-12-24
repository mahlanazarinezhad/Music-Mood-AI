from pathlib import Path
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "music_mood_model.joblib"

def test_model_bundle_structure():
    bundle = joblib.load(MODEL_PATH)
    assert isinstance(bundle, dict)
    assert {"model", "features", "targets"} <= set(bundle)
    assert len(bundle["features"]) == 260
    assert len(set(bundle["features"])) == 260
    assert bundle["targets"][:2] == ["valence_mean", "arousal_mean"]
    assert getattr(bundle["model"], "n_features_in_", None) == 260

def test_model_prediction_shape():
    bundle = joblib.load(MODEL_PATH)
    # Structural smoke test only; synthetic input does not validate real-song accuracy.
    x = np.zeros((1, 260), dtype=float)
    y = np.asarray(bundle["model"].predict(x), dtype=float)
    assert y.ndim == 2
    assert y.shape[0] == 1
    assert y.shape[1] >= 2
    assert np.isfinite(y[:, :2]).all()
