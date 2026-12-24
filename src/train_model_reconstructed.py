"""
Reconstructed training and evaluation script for Music Mood AI.

IMPORTANT:
- This is a reconstructed script based on the documented project pipeline.
- It is not claimed to be the original missing training script.
- It assumes each DEAM song-level feature CSV contains frameTime plus
  260 numeric feature columns. The 260 columns are aggregated by their
  mean to create one feature vector per song.
- Verify that this aggregation matches the exact preprocessing used to
  create the existing models/music_mood_model.joblib before replacing it.
"""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
FEATURES_DIR = ROOT / "data" / "raw" / "features"
ANNOTATIONS_DIR = (
    ROOT / "data" / "raw" / "annotations"
    / "annotations averaged per song" / "song_level"
)
ANNOTATION_FILES = [
    ANNOTATIONS_DIR / "static_annotations_averaged_songs_1_2000.csv",
    ANNOTATIONS_DIR / "static_annotations_averaged_songs_2000_2058.csv",
]
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_PATH = MODEL_DIR / "music_mood_model.joblib"
REPORT_PATH = REPORT_DIR / "model_evaluation_reconstructed.txt"

TARGETS = ["valence_mean", "arousal_mean"]
EXPECTED_FEATURE_COUNT = 260
CLASS_NAMES = [
    "Happy / Energetic",
    "Calm / Pleasant",
    "Angry / Tense",
    "Sad / Melancholic",
]


def read_csv_flexible(path):
    """Read CSV while accommodating the delimiters used in source files."""
    try:
        df = pd.read_csv(path, sep=";")
        if df.shape[1] == 1:
            df = pd.read_csv(path, sep=",")
        return df
    except Exception:
        return pd.read_csv(path, sep=",")


def load_annotations():
    frames = []
    for path in ANNOTATION_FILES:
        if not path.exists():
            raise FileNotFoundError(f"Annotation file not found: {path}")
        df = pd.read_csv(path)
        df.columns = [str(c).strip() for c in df.columns]

        required = {"song_id", *TARGETS}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

        frames.append(df[["song_id", *TARGETS]].copy())

    annotations = pd.concat(frames, ignore_index=True)
    annotations["song_id"] = pd.to_numeric(
        annotations["song_id"], errors="coerce"
    )
    for target in TARGETS:
        annotations[target] = pd.to_numeric(
            annotations[target], errors="coerce"
        )

    annotations = annotations.dropna(subset=["song_id", *TARGETS])
    annotations["song_id"] = annotations["song_id"].astype(int)
    annotations = annotations.drop_duplicates("song_id", keep="first")
    return annotations


def extract_song_features(csv_path):
    """
    Build one song-level feature vector by averaging each numeric feature
    column over the rows in that song's feature CSV.
    """
    df = read_csv_flexible(csv_path)
    df.columns = [str(c).strip() for c in df.columns]

    # Exclude time/index columns; retain numeric acoustic feature columns.
    excluded = {"frametime", "time", "timestamp", "song_id", "unnamed: 0"}
    candidates = [
        c for c in df.columns
        if c.strip().lower() not in excluded
    ]

    numeric = df[candidates].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.dropna(axis=1, how="all")

    if numeric.empty:
        raise ValueError(f"No numeric feature columns found in {csv_path.name}")

    # Mean aggregation creates one value per feature for each song.
    return numeric.mean(axis=0)


def build_dataset():
    if not FEATURES_DIR.exists():
        raise FileNotFoundError(f"Feature directory not found: {FEATURES_DIR}")

    annotations = load_annotations()
    rows = []
    failed = []

    for feature_file in sorted(FEATURES_DIR.glob("*.csv")):
        try:
            song_id = int(feature_file.stem)
        except ValueError:
            continue

        try:
            feature_values = extract_song_features(feature_file)
            feature_values.name = song_id
            rows.append(feature_values)
        except Exception as exc:
            failed.append((feature_file.name, str(exc)))

    if not rows:
        raise RuntimeError("No song feature files could be processed.")

    X = pd.DataFrame(rows)
    X.index.name = "song_id"
    X = X.sort_index()

    # Keep only songs that have both features and target annotations.
    common_ids = X.index.intersection(annotations["song_id"])
    X = X.loc[common_ids]
    y = (
        annotations.set_index("song_id")
        .loc[common_ids, TARGETS]
        .astype(float)
    )

    # Remove columns that contain no usable values.
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.dropna(axis=1, how="all")

    if X.shape[1] != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} features, but found "
            f"{X.shape[1]}. Check the feature CSV structure and aggregation."
        )

    if len(X) != len(y):
        raise RuntimeError("Feature and target row counts do not match.")

    print(f"Final feature matrix: {X.shape}")
    print(f"Final target matrix: {y.shape}")
    print(f"Songs without usable features: {len(failed)}")
    if failed:
        print("First feature-processing errors:")
        for item in failed[:10]:
            print(" -", item)

    return X, y


def mood_from_values(valence, arousal, threshold=5.0):
    """Map continuous Valence/Arousal predictions to four project labels."""
    if valence >= threshold and arousal >= threshold:
        return CLASS_NAMES[0]
    if valence >= threshold and arousal < threshold:
        return CLASS_NAMES[1]
    if valence < threshold and arousal >= threshold:
        return CLASS_NAMES[2]
    return CLASS_NAMES[3]


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    X, y = build_dataset()

    estimator = make_pipeline(
        SimpleImputer(strategy="median"),
        MultiOutputRegressor(
            HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.05,
                l2_regularization=1,
                random_state=42,
            )
        ),
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    predictions = cross_val_predict(estimator, X, y, cv=cv)

    valence_mae = mean_absolute_error(y["valence_mean"], predictions[:, 0])
    arousal_mae = mean_absolute_error(y["arousal_mean"], predictions[:, 1])
    valence_r2 = r2_score(y["valence_mean"], predictions[:, 0])
    arousal_r2 = r2_score(y["arousal_mean"], predictions[:, 1])

    actual_moods = [
        mood_from_values(v, a)
        for v, a in zip(y["valence_mean"], y["arousal_mean"])
    ]
    predicted_moods = [
        mood_from_values(v, a)
        for v, a in zip(predictions[:, 0], predictions[:, 1])
    ]

    accuracy = accuracy_score(actual_moods, predicted_moods)
    macro_f1 = f1_score(
        actual_moods, predicted_moods,
        labels=CLASS_NAMES, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        actual_moods, predicted_moods,
        labels=CLASS_NAMES, average="weighted", zero_division=0
    )
    report = classification_report(
        actual_moods, predicted_moods,
        labels=CLASS_NAMES, zero_division=0
    )
    matrix = confusion_matrix(
        actual_moods, predicted_moods, labels=CLASS_NAMES
    )

    # Train the final model on all available labeled songs.
    estimator.fit(X, y)

    # Preserve the structure expected by the application, if compatible.
    model_bundle = {
        "model": estimator,
        "features": X.columns.tolist(),
        "targets": TARGETS,
    }
    joblib.dump(model_bundle, MODEL_PATH)

    lines = [
        "Music Mood AI – Reconstructed Model Evaluation",
        "================================================",
        "",
        "This report was generated by the reconstructed training script.",
        "The evaluation metrics below are 5-fold cross-validation estimates,",
        "not results from an independent held-out test set.",
        "",
        f"Number of songs: {len(X)}",
        f"Number of input features: {X.shape[1]}",
        "",
        "Regression metrics",
        "------------------",
        f"Valence MAE: {valence_mae:.4f}",
        f"Valence R2:  {valence_r2:.4f}",
        f"Arousal MAE: {arousal_mae:.4f}",
        f"Arousal R2:  {arousal_r2:.4f}",
        f"Mean MAE:    {(valence_mae + arousal_mae) / 2:.4f}",
        "",
        "Derived four-class metrics",
        "--------------------------",
        f"Accuracy:    {accuracy:.4f}",
        f"Macro F1:    {macro_f1:.4f}",
        f"Weighted F1: {weighted_f1:.4f}",
        "",
        "Classification report",
        "---------------------",
        report,
        "",
        "Confusion matrix (rows=true, columns=predicted)",
        "Class order: " + " | ".join(CLASS_NAMES),
        str(matrix),
        "",
        "Model configuration",
        "-------------------",
        "SimpleImputer(strategy='median')",
        "MultiOutputRegressor(HistGradientBoostingRegressor(",
        "    max_iter=200, learning_rate=0.05,",
        "    l2_regularization=1, random_state=42))",
        "",
        "Feature construction assumption",
        "-------------------------------",
        "Each per-song feature CSV was reduced to one vector by taking",
        "the mean of each numeric feature column across its rows.",
        "Confirm this is identical to the preprocessing used for the",
        "existing deployed model before replacing that model file.",
    ]

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "\n".join(lines))
    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved evaluation report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
