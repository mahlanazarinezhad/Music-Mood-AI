# Music Mood AI

Desktop application for estimating the emotional dimensions of a music track using
**Valence** and **Arousal**, then mapping the estimates to four descriptive mood
quadrants.

## Project contents

- `main.py` — CustomTkinter desktop application, audio playback, OpenSMILE feature
  extraction, model inference, and mood mapping.
- `models/music_mood_model.joblib` — supplied trained model bundle.
- `src/train_model_reconstructed.py` — reconstructed training/evaluation script.
- `requirements.txt` — Python dependencies.
- `run.bat` — Windows launcher.
- `tests/test_model_bundle.py` — basic model-bundle integrity test.

## Setup (Windows)

Use Python 3.14 only if all pinned dependencies install successfully in that
environment. The supplied model was serialized with scikit-learn 1.9.1, so use
that exact version when loading it.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

Alternatively, double-click `run.bat` after installing the dependencies and
placing the model in `models/`.

## Training and evaluation

The original training script used to create the supplied model was not among the
provided files. The script in `src/` is explicitly a **reconstructed** script
based on the documented pipeline. It expects the DEAM data in this layout:

```text
data/
  raw/
    features/
    annotations/
      annotations averaged per song/
        song_level/
          static_annotations_averaged_songs_1_2000.csv
          static_annotations_averaged_songs_2000_2058.csv
```

Run it from the project root:

```powershell
python src/train_model_reconstructed.py
```

**Important:** Do not run this script over the supplied model unless you have
verified that its feature construction exactly matches the preprocessing used
for the existing model. The script writes a new model to `models/` and an
evaluation report to `reports/`. Its evaluation is 5-fold cross-validation,
not an independent held-out test-set evaluation.

## Model and prediction logic

The model bundle contains:
- `model`: scikit-learn Pipeline (`SimpleImputer` + `MultiOutputRegressor`)
- `features`: 260 expected input feature names
- `targets`: `valence_mean`, `arousal_mean`

The application checks the feature names, order, count, finite values, and
prediction output shape before displaying results.

Mood mapping uses a threshold of 5 on the DEAM 1–9 annotation scale:
- High Valence + High Arousal: Happy / Energetic
- High Valence + Low Arousal: Calm / Pleasant
- Low Valence + High Arousal: Angry / Tense
- Low Valence + Low Arousal: Sad / Melancholic

## Known validation limits

- The provided training script is reconstructed, not confirmed as the original
  script that generated the supplied model.
- A matching feature count/name/order is a structural check; it does not by
  itself prove that training-time and inference-time feature values have the
  same numerical distribution.
- No independent untouched test-set result was provided in the supplied files.
- Audio playback depends on the platform and codecs supported by pygame.

These limits are documented deliberately; they should not be represented as
completed tests without evidence.
