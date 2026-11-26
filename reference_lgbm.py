"""Reference (not a level): LightGBM on the same features as Level 1.

    python reference_lgbm.py           writes results/reference_lgbm_val.json and _test.json
    python reference_lgbm.py --smoke   40,000 training rows, validation only, saves nothing

A strong tree model on the same inputs shows how far the neural network is from a standard tabular
method. Library defaults, except a learning rate of 0.05; the number of trees is chosen by early
stopping on validation PR-AUC (average precision). With these settings LightGBM uses no random
sampling, so one run is the whole result. The threshold is chosen on validation.
"""
import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import HISTORY_COLUMNS, TabularEncoder, add_history_features, by_group, card_key
from fraud import TARGET, choose_threshold, evaluate, load_splits
from mustcite import save_results

LEARNING_RATE = 0.05
MAX_TREES = 5000
EARLY_STOPPING = 100  # stop when validation PR-AUC has not improved for this many trees
SMOKE_ROWS = 40_000

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

train, val, test = add_history_features(*load_splits())
seen_cards = set(card_key(train))
if args.smoke:
    train = train.sample(SMOKE_ROWS, random_state=0).reset_index(drop=True)

# The same columns as Level 1. Trees need no scaling, so numeric columns stay raw (missing stays
# missing); categorical columns get the Level 1 training vocabulary codes (0 rare/unseen, 1 missing).
encoder = TabularEncoder().fit(train, extra_numeric=HISTORY_COLUMNS)


def matrix(df):
    _, codes = encoder.transform(df)
    X = df[encoder.numeric].copy()
    for j, column in enumerate(encoder.categorical):
        X[column] = codes[:, j]
    return X


X_train, X_val = matrix(train), matrix(val)
model = lgb.LGBMClassifier(learning_rate=LEARNING_RATE, n_estimators=MAX_TREES, verbose=-1)
start = time.time()
model.fit(X_train, train[TARGET], eval_set=[(X_val, val[TARGET])], eval_metric="average_precision",
          categorical_feature=encoder.categorical,
          callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False), lgb.log_evaluation(100)])
seconds = time.time() - start
print(f"fitted in {seconds:.0f}s, best number of trees {model.best_iteration_}")

val_score = model.predict_proba(X_val, num_iteration=model.best_iteration_)[:, 1]
threshold = choose_threshold(val[TARGET], val_score)
val_metrics = evaluate(val[TARGET], val_score, threshold)
if args.smoke:
    print("smoke test, nothing saved:", {k: round(v, 4) for k, v in val_metrics.items()})
else:
    val_metrics["by_group"] = by_group(val, val_score, threshold, seen_cards)
    config = {
        "model": "LightGBM (reference, not a level)", "learning_rate": LEARNING_RATE, "max_trees": MAX_TREES,
        "early_stopping_rounds": EARLY_STOPPING, "best_number_of_trees": int(model.best_iteration_),
        "other_settings": "LightGBM defaults", "fit_seconds": round(seconds, 1), "train_rows": len(train),
        "numeric_columns": len(encoder.numeric), "categorical_columns": len(encoder.categorical),
        "history_columns": HISTORY_COLUMNS, "trees_and_threshold_chosen_on": "validation",
        "versions": {"lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    save_results("reference_lgbm_val", val_metrics, config)
    test_score = model.predict_proba(matrix(test), num_iteration=model.best_iteration_)[:, 1]
    test_metrics = evaluate(test[TARGET], test_score, threshold)
    test_metrics["by_group"] = by_group(test, test_score, threshold, seen_cards)
    save_results("reference_lgbm_test", test_metrics, config)
