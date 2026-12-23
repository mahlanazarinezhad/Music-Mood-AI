# 🎵 Music Mood AI
### An Intelligent Music Emotion Recognition System Using Machine Learning

## 📌 Project Overview

Music Mood AI is a Python-based application designed to analyze the emotional characteristics of music using Machine Learning techniques.

The system predicts two emotional dimensions, **Valence** and **Arousal**, and maps them into four mood categories.

## 🎯 Project Objectives

- Analyze the emotional characteristics of music.
- Predict Valence and Arousal values.
- Classify music into four emotional categories.
- Provide an easy-to-use graphical interface.
- Demonstrate the application of Machine Learning in music emotion recognition.

## 🧠 Emotion Recognition Model

The project uses the Valence-Arousal model:

| Dimension | Description |
|---|---|
| Valence | Represents the positive or negative emotional character of music. |
| Arousal | Represents the level of energy or intensity. |

The predicted values are mapped into four categories:

| Valence | Arousal | Mood |
|---|---|---|
| High | High | Happy / Energetic |
| High | Low | Calm / Pleasant |
| Low | High | Angry / Tense |
| Low | Low | Sad / Melancholic |

The threshold used for this mapping is 5.

## 📊 Dataset

The model was developed using the **DEAM (Database for Emotional Analysis of Music)** dataset.

- Number of samples: 1,802
- Number of input features: 260
- Target variables: Valence and Arousal

Dataset website: https://cvml.unige.ch/databases/DEAM/

## ⚙️ Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- OpenSMILE
- Librosa
- CustomTkinter
- Joblib

## 🤖 Machine Learning Model

The regression model uses:

- HistGradientBoostingRegressor
- MultiOutputRegressor
- SimpleImputer (Median Strategy)

The model predicts continuous Valence and Arousal values rather than directly predicting mood categories.

## 📈 Model Evaluation

Five-fold cross-validation results:

| Metric | Valence | Arousal |
|---|---:|---:|
| MAE | 0.6633 | 0.6492 |
| R² | 0.492 | 0.588 |

Four-class evaluation:

| Metric | Score |
|---|---:|
| Accuracy | 0.64 |
| Macro F1-score | 0.49 |
| Weighted F1-score | 0.62 |

These results indicate that the model has moderate predictive performance, with differences in performance across emotional categories.

## 🖥️ Application Features

- Select an audio file.
- Play music.
- Extract audio features.
- Predict Valence and Arousal.
- Display the predicted mood category.
- Present results through a graphical user interface.

## 📂 Project Structure

```text
Music-Mood-AI/
│
├── models/
│   └── music_mood_model.joblib
│
├── src/
│
├── main.py
├── requirements.txt
├── run.bat
├── .gitignore
└── README.md
```

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/USERNAME/Music-Mood-AI.git
cd Music-Mood-AI
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python main.py
```

## ⚠️ Limitations

- Model performance depends on the quality and distribution of training data.
- The four mood categories are derived from continuous Valence and Arousal predictions.
- Some emotional categories have fewer training samples.
- Further validation of feature compatibility between training and inference pipelines is necessary.
- Performance may vary across different music genres and recording conditions.

## 🔮 Future Improvements

- Improve feature extraction consistency.
- Increase training data diversity.
- Improve recognition of underrepresented mood categories.
- Evaluate additional Machine Learning algorithms.
- Develop a more comprehensive music emotion recognition system.

## 👩‍💻 Project Information

**Project:** Music Mood AI  
**Field:** Computer Engineering  
**Programming Language:** Python  
**Application Type:** Desktop Application  
**Machine Learning Task:** Multi-output Regression and Mood Classification
