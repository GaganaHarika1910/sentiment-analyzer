# tune_model.py
"""
Phase 5: Model Optimization - Grid Search CV (robust)
- auto-detects cleaned_train/cleaned_test or train/test
- prints helpful diagnostics
- maps string labels to numeric if necessary
- runs GridSearchCV and saves the best pipeline and cv results
"""

import os
import sys
import pandas as pd
import joblib
from sklearn.model_selection import GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
import numpy as np

# ---------- CONFIG ----------
CANDIDATE_TRAIN_FILES = ["cleaned_train.csv", "train.csv"]
CANDIDATE_TEST_FILES = ["cleaned_test.csv", "test.csv"]

TEXT_COL = "text_clean"   # column with cleaned text (update if different)
LABEL_COLS_POSSIBLE = ["label", "sentiment"]  # prefer 'label' numeric, fallback to 'sentiment' (strings)

OUTPUT_MODEL = "tfidf_logreg_tuned.joblib"
CV_RESULTS_CSV = "grid_search_results.csv"
RANDOM_STATE = 42

# ---------- helper functions ----------
def find_existing_file(candidates):
    for f in candidates:
        if os.path.isfile(f):
            return f
    return None

def load_dataframe(path):
    print(f"Loading: {path}")
    df = pd.read_csv(path, low_memory=False)
    print(" -> shape:", df.shape)
    print(" -> columns:", df.columns.tolist())
    return df

def get_label_series(df):
    # prefer numeric 'label' column
    for c in LABEL_COLS_POSSIBLE:
        if c in df.columns:
            ser = df[c]
            # if already numeric, return as int
            if pd.api.types.is_numeric_dtype(ser):
                return ser.astype(int)
            # if strings like 'positive','negative','neutral', map them
            if ser.dtype == object:
                unique_vals = ser.dropna().unique().tolist()
                # create mapping preserving ordering (negative->0, positive->1, neutral->2) if present
                mapping = {}
                # common mapping preferences
                pref = ["negative", "positive", "neutral"]
                for i, val in enumerate(pref):
                    if val in [u.lower() for u in unique_vals]:
                        mapping[val] = len(mapping)  # 0,1,2
                # then add remaining unique values in sorted order
                for u in sorted(unique_vals):
                    key = u.lower()
                    if key not in mapping:
                        mapping[key] = len(mapping)
                # build a mapping for original cases
                final_map = {orig: mapping[orig.lower()] for orig in unique_vals}
                print("Label mapping (string->int):", final_map)
                return ser.map(final_map).astype(int)
    raise KeyError(f"None of expected label columns found: {LABEL_COLS_POSSIBLE}")

# ---------- Main ----------
def main():
    # 1) find files
    train_file = find_existing_file(CANDIDATE_TRAIN_FILES)
    test_file = find_existing_file(CANDIDATE_TEST_FILES)

    if train_file is None or test_file is None:
        print("ERROR: Could not find train/test files. Expected one of:")
        print(" Train candidates:", CANDIDATE_TRAIN_FILES)
        print(" Test candidates:", CANDIDATE_TEST_FILES)
        print("Files present in current folder:", os.listdir("."))
        sys.exit(1)

    # 2) load
    train_df = load_dataframe(train_file)
    test_df = load_dataframe(test_file)

    # 3) verify text column exists
    if TEXT_COL not in train_df.columns:
        print(f"ERROR: TEXT_COL '{TEXT_COL}' not found in train columns.")
        print("Train columns:", train_df.columns.tolist())
        # try to guess common alternatives
        suggestions = [c for c in train_df.columns if "text" in c.lower() or "tweet" in c.lower() or "review" in c.lower()]
        if suggestions:
            print("Possible text-like columns:", suggestions)
        sys.exit(1)

    # 4) build X,y
    X_train = train_df[TEXT_COL].astype(str).tolist()
    X_test = test_df[TEXT_COL].astype(str).tolist()

    try:
        y_train = get_label_series(train_df)
        y_test = get_label_series(test_df)
    except KeyError as e:
        print("ERROR:", e)
        print("Train columns:", train_df.columns.tolist())
        sys.exit(1)

    print("\nTrain label distribution:\n", pd.Series(y_train).value_counts(normalize=True))
    print("Test label distribution:\n", pd.Series(y_test).value_counts(normalize=True))

    # 5) Define pipeline and param grid
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words='english', strip_accents='unicode')),
        ("clf", LogisticRegression(max_iter=1000, multi_class='multinomial', solver='lbfgs', random_state=RANDOM_STATE))
    ])

    param_grid = {
        "tfidf__max_features": [5000, 10000],        # smaller grid to save time; expand if you want
        "tfidf__ngram_range": [(1,1), (1,2)],
        "clf__C": [0.5, 1.0, 5.0]
    }

    print("\nGrid search parameter grid:")
    print(param_grid)

    grid = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=3,
        verbose=2,
        n_jobs=-1,
        scoring="f1_macro",   # macro F1 is a good metric for multi-class balance
        error_score="raise"   # raise errors so we catch misconfigurations
    )

    # 6) Fit
    print("\nStarting GridSearchCV (this may take minutes)...")
    try:
        grid.fit(X_train, y_train)
    except Exception as e:
        print("\nGrid search failed with exception:")
        raise

    # 7) Show best params and CV score
    print("\nBest parameters found:", grid.best_params_)
    print("Best cross-validation score:", grid.best_score_)

    # 8) Evaluate on test set
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc:.4f}")
    print("\nClassification report (test):\n")
    print(classification_report(y_test, y_pred, digits=4))

    # 9) Save model and cv results
    joblib.dump(best_model, OUTPUT_MODEL)
    print(f"\nSaved tuned model to: {OUTPUT_MODEL}")

    # Save grid results to CSV for inspection
    cvres = pd.DataFrame(grid.cv_results_)
    cvres.to_csv(CV_RESULTS_CSV, index=False)
    print(f"Saved GridSearchCV results to: {CV_RESULTS_CSV}")

if __name__ == "__main__":
    main()
