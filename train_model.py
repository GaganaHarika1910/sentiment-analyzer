# train_model.py
"""
Train a TF-IDF + Logistic Regression baseline.
Saves a sklearn Pipeline with vectorizer+model to tfidf_logreg.joblib
"""

import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import numpy as np
import random

# ---------------- CONFIG ----------------
TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"
TEXT_COL = "text_clean"   # cleaned text from preprocess.py
LABEL_COL = "label"       # numeric labels created earlier
MODEL_OUT = "tfidf_logreg.joblib"
RANDOM_SEED = 42

# Reproducibility seeds
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# ---------------- LOAD DATA ----------------
print("Loading train/test CSVs...")
train = pd.read_csv(TRAIN_FILE)
test = pd.read_csv(TEST_FILE)
print("Train shape:", train.shape)
print("Test shape:", test.shape)

# Quick class distribution
print("\nClass distribution (train):")
print(train[LABEL_COL].value_counts(normalize=True))

# ---------------- BUILD PIPELINE ----------------
# Pipeline holds TF-IDF vectorizer + Logistic Regression classifier.
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=20000,    # top 20k tokens by TF-IDF score
        ngram_range=(1,2),     # unigrams + bigrams
        min_df=5,              # ignore terms that appear in <5 docs
        strip_accents='unicode',
        sublinear_tf=True      # use sublinear scaling tf = 1 + log(tf)
    )),
    ("clf", LogisticRegression(
        solver="liblinear",    # good for small/medium datasets and L2
        C=1.0,                 # inverse regularization strength
        max_iter=1000,
        class_weight=None      # set to 'balanced' if classes are highly imbalanced
    ))
])

# ---------------- TRAIN ----------------
print("\nPreparing training data...")
X_train = train[TEXT_COL].astype(str).tolist()
y_train = train[LABEL_COL].astype(int).tolist()

print("Training pipeline (this may take a minute)...")
pipeline.fit(X_train, y_train)
print("Training finished.")

# ---------------- EVALUATE ----------------
X_test = test[TEXT_COL].astype(str).tolist()
y_test = test[LABEL_COL].astype(int).tolist()

y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test) if hasattr(pipeline, "predict_proba") else None

print("\nEvaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred, digits=4))
print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))

# ---------------- SAVE MODEL ----------------
joblib.dump(pipeline, MODEL_OUT)
print(f"\nSaved pipeline to: {MODEL_OUT}")

