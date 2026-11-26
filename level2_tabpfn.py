"""Level 2: TabPFN, a pretrained tabular Transformer, before and after fine-tuning.

Needs a GPU (the Colab T4): TabPFN refuses the CPU for more than 1,000 training rows.

    python level2_tabpfn.py --smoke      code check on any machine: tiny sample, part of validation, saves nothing
    python level2_tabpfn.py --time       on the GPU: times prediction and one fine-tuning epoch, estimates a run
    python level2_tabpfn.py --tune-base  seed 0, full validation: natural fraud share or 10% fraud in the rows
    python level2_tabpfn.py --tune-ft    seed 0, full validation: the fine-tuning learning rate
    python level2_tabpfn.py --seed 0     final: before and after fine-tuning, validation and test (also 1, 2)

Professor's feedback: only training rows are subsampled, and every score is on the FULL validation
set (88,581 rows) and the full test set, with fraud.evaluate, so Level 2 compares with Levels 0 and 1.
The model before and after fine-tuning sees the same training rows with the same settings; only the
weights differ. All choices (fraud share, learning rate, epochs, threshold) are made on validation.

From Level 1 (README 7d): the rows come from the most recent training weeks, the features keep the
high-cardinality columns, and the history features are left out (they did not help Level 1 on validation).
"""
import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import tabpfn
import torch
from sklearn.metrics import average_precision_score
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
from tabpfn.finetuning import EvalResult, FinetunedTabPFNClassifier
from tabpfn.finetuning.train_util import clone_model_for_evaluation

from features import SECONDS_PER_DAY, TabularEncoder, by_group, card_key
from fraud import NOT_FEATURES, ROOT, TARGET, TIME, choose_threshold, evaluate, load_splits
from mustcite import save_results

# The open v2 weights. Later versions (2.5, 2.6, 3, 3.5) need their license accepted on Hugging Face.
MODEL_VERSION = ModelVersion.V2
CONTEXT_ROWS = 10_000  # v2 is pretrained on at most 10,000 rows (and 500 features) per forward pass
SAMPLE_ROWS = 30_000   # training rows both models get; each ensemble member uses CONTEXT_ROWS of them
N_ESTIMATORS = 4       # ensemble size, the same before, during and after fine-tuning
PREDICT_CHUNK = 25_000  # rows scored per call, to bound GPU memory
RECENT_DAYS = 30       # rows come from the last 30 days of the training split (98,496 rows, 3,883 fraud)
# Share of fraud in the sampled rows, chosen on validation (None = as it comes, about 4%)
ROW_RULES = {"recent_natural": None, "recent_fraud10": 0.10}
LEARNING_RATES = (1e-5, 3e-6)
MAX_EPOCHS = 10        # one epoch = every sampled row once, in chunks of CONTEXT_ROWS (80% context, 20% query)
PATIENCE = 3           # stop after 3 epochs without a better validation PR-AUC
TIME_LIMIT = 20 * 60   # seconds for the fine-tuning loop, leaving time to score validation and test
SEEDS = (0, 1, 2)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict(model, X):
    """Fraud probability for every row of X, scored in chunks."""
    return np.concatenate([model.predict_proba(X[i:i + PREDICT_CHUNK])[:, 1] for i in range(0, len(X), PREDICT_CHUNK)])


class Inputs:
    """The reduced feature set as numbers: the named columns, i.e. all but the 339 anonymous V columns,
    including the high-cardinality categorical columns, and no history features. Numeric values stay raw
    (TabPFN scales them itself, and handles missing values); categorical columns become their Level 1
    training-vocabulary codes (0 rare or unseen, 1 missing)."""

    def __init__(self, train):
        self.columns = [c for c in train.columns if c not in NOT_FEATURES and not c.startswith("V")]
        self.encoder = TabularEncoder().fit(train)  # vocabularies from the training split only
        self.categorical = [i for i, c in enumerate(self.columns) if c in self.encoder.categorical]

    def matrix(self, df):
        _, codes = self.encoder.transform(df)
        X = df[self.columns].copy()
        for j, column in enumerate(self.encoder.categorical):
            X[column] = codes[:, j]
        return X.to_numpy(np.float32)


def sample_rows(train, rule, n, seed):
    """n rows from the last RECENT_DAYS of training, by a rule from ROW_RULES. Validation and test rows
    are never sampled."""
    fraud_share = ROW_RULES[rule]
    pool = train[train[TIME] > train[TIME].max() - RECENT_DAYS * SECONDS_PER_DAY]
    rng = np.random.default_rng(seed)
    if fraud_share is None:
        rows = rng.choice(pool.index, size=n, replace=False)
    else:
        fraud, legit = pool.index[pool[TARGET] == 1], pool.index[pool[TARGET] == 0]
        n_fraud = int(n * fraud_share)
        assert len(fraud) >= n_fraud, f"{rule}: {len(fraud)} fraud rows in the pool, {n_fraud} needed"
        rows = np.concatenate([rng.choice(fraud, n_fraud, replace=False), rng.choice(legit, n - n_fraud, replace=False)])
    return train.loc[np.sort(rows)]


def base_model(inputs, seed):
    """TabPFN with its pretrained weights, set up exactly like the fine-tuning wrapper's final model."""
    return TabPFNClassifier.create_default_for_version(
        MODEL_VERSION, device=DEVICE, n_estimators=N_ESTIMATORS, random_state=seed,
        categorical_features_indices=inputs.categorical, ignore_pretraining_limits=True,
        inference_config={"SUBSAMPLE_SAMPLES": CONTEXT_ROWS, "ENABLE_GPU_PREPROCESSING": False},
    )


class FinetunedForPRAUC(FinetunedTabPFNClassifier):
    """TabPFN's own fine-tuning loop, with two changes: each validation check scores PR-AUC on the full
    validation set (the library checks ROC-AUC), so early stopping keeps the epoch with the best PR-AUC;
    and every check is logged. The library restores the pretrained weights if no epoch beats them."""

    def _evaluate_model(self, eval_config, X_train, y_train, X_val, y_val):
        model = clone_model_for_evaluation(self.finetuned_estimator_, eval_config, TabPFNClassifier)
        model.fit(X_train, y_train)
        pr_auc = float(average_precision_score(y_val, predict(model, X_val)))
        return EvalResult(primary=pr_auc, secondary={"pr_auc": pr_auc})

    def _log_epoch_evaluation(self, epoch, eval_result, mean_train_loss):
        # epoch -1 is the check before any fine-tuning
        self.epoch_log_.append({"epoch": epoch + 1, "train_loss": mean_train_loss, "val_pr_auc": eval_result.primary})
        loss = "-" if mean_train_loss is None else f"{mean_train_loss:.4f}"
        print(f"  epoch {epoch + 1:2d}  train loss {loss}  val PR-AUC {eval_result.primary:.4f}", flush=True)


def finetuned_model(inputs, seed, lr, epochs=None):
    model = FinetunedForPRAUC(
        device=DEVICE, epochs=epochs or MAX_EPOCHS, learning_rate=lr, time_limit=TIME_LIMIT, random_state=seed,
        validation_split_ratio=None,  # never split the training sample: validation is our validation split
        n_finetune_ctx_plus_query_samples=CONTEXT_ROWS, finetune_ctx_query_split_ratio=0.2,
        n_inference_subsample_samples=CONTEXT_ROWS, early_stopping=True, early_stopping_patience=PATIENCE,
        n_estimators_finetune=N_ESTIMATORS, n_estimators_validation=N_ESTIMATORS,
        n_estimators_final_inference=N_ESTIMATORS, save_checkpoint_interval=None,
        extra_classifier_kwargs={"categorical_features_indices": inputs.categorical}, model_version=MODEL_VERSION,
    )
    model.epoch_log_ = []
    return model


def kept_epoch(epoch_log, min_delta=1e-4):
    """The epoch whose weights the library keeps: the last one that beat the best so far by min_delta."""
    best, kept = epoch_log[0]["val_pr_auc"], 0
    for entry in epoch_log[1:]:
        if entry["val_pr_auc"] > best + min_delta:
            best, kept = entry["val_pr_auc"], entry["epoch"]
    return kept


def run(kind, splits, inputs, rule, seed, lr=None, score_test=False):
    """Fit one model (kind "base" or "ft"), score validation (and test), return metrics and config."""
    set_seed(seed)
    train, val, test = splits["train"], splits["val"], splits["test"]
    sample = sample_rows(train, rule, SAMPLE_ROWS, seed)
    X, y = inputs.matrix(sample), sample[TARGET].to_numpy()
    X_val = inputs.matrix(val)
    start = time.time()
    if kind == "base":
        model = base_model(inputs, seed)
        model.fit(X, y)
    else:
        model = finetuned_model(inputs, seed, lr)
        model.fit(X, y, X_val=X_val, y_val=val[TARGET].to_numpy())
    fit_seconds = time.time() - start
    val_score = predict(model, X_val)
    threshold = choose_threshold(val[TARGET], val_score)
    results = {"val": evaluate(val[TARGET], val_score, threshold)}
    results["val"]["by_group"] = by_group(val, val_score, threshold, splits["seen_cards"])
    if score_test:
        test_score = predict(model, inputs.matrix(test))
        results["test"] = evaluate(test[TARGET], test_score, threshold)  # the validation threshold, unchanged
        results["test"]["by_group"] = by_group(test, test_score, threshold, splits["seen_cards"])
    config = {
        "model": f"TabPFN {MODEL_VERSION.value}, " + ("pretrained weights" if kind == "base" else "fine-tuned"),
        "seed": seed, "row_rule": rule, "sample_rows": SAMPLE_ROWS, "context_rows_per_estimator": CONTEXT_ROWS,
        "n_estimators": N_ESTIMATORS, "features": len(inputs.columns), "categorical_features": len(inputs.categorical),
        "feature_columns": inputs.columns, "sample_fraud_rate": float(y.mean()),
        "fit_seconds": round(fit_seconds, 1), "total_seconds": round(time.time() - start, 1), "device": DEVICE,
        "threshold_chosen_on": "validation", "scored_on": "full validation" + (" and full test" if score_test else ""),
        "versions": {"tabpfn": tabpfn.__version__, "torch": torch.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__},
    }
    if kind == "ft":
        config.update({"learning_rate": lr, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
                       "time_limit_seconds": TIME_LIMIT, "epoch_log": model.epoch_log_,
                       "kept_epoch": kept_epoch(model.epoch_log_), "early_stopping": "best validation PR-AUC"})
    print(f"  {kind} {rule} seed {seed}: val PR-AUC {results['val']['pr_auc']:.4f}, {config['total_seconds']:.0f}s",
          flush=True)
    return results, config


def best_tune(pattern, key):
    """The setting of the tune file with the highest validation PR-AUC."""
    files = sorted((ROOT / "results").glob(pattern))
    assert files, f"no results/{pattern}: run the tuning step first"
    records = [json.loads(f.read_text()) for f in files]
    best = max(records, key=lambda r: r["metrics"]["pr_auc"])
    print(f"chosen on validation: {key} = {best['config'][key]} ({best['name']}, PR-AUC {best['metrics']['pr_auc']:.4f})")
    return best["config"][key]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--time", action="store_true")
    mode.add_argument("--tune-base", action="store_true")
    mode.add_argument("--tune-ft", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="final run for one seed (default: all three)")
    args = parser.parse_args()
    print(f"device: {DEVICE}, TabPFN {tabpfn.__version__}, weights {MODEL_VERSION.value}")
    if DEVICE == "cpu" and not args.smoke:
        raise SystemExit("TabPFN needs a GPU for these sizes: run this on Colab with a T4 (see run_on_colab.ipynb)")

    train, val, test = load_splits()
    inputs = Inputs(train)
    splits = {"train": train, "val": val, "test": test, "seen_cards": set(card_key(train))}
    print(f"{len(inputs.columns)} features ({len(inputs.categorical)} categorical)")

    if args.smoke:
        # Tiny sizes so the CPU can run it: only checks that the code works end to end
        SAMPLE_ROWS, CONTEXT_ROWS, N_ESTIMATORS, MAX_EPOCHS = 600, 300, 1, 1
        splits["val"] = val.iloc[:2000].reset_index(drop=True)
        for kind in ("base", "ft"):
            results, config = run(kind, splits, inputs, "recent_natural", 0, lr=1e-5)
        print("smoke test, nothing saved. epoch log:", config["epoch_log"])

    elif args.time:
        sample = sample_rows(train, "recent_natural", SAMPLE_ROWS, 0)
        X, y = inputs.matrix(sample), sample[TARGET].to_numpy()
        X_val = inputs.matrix(val.iloc[:5000])
        model = base_model(inputs, 0).fit(X, y)
        start = time.time()
        predict(model, X_val)
        per_row = (time.time() - start) / len(X_val)
        model = finetuned_model(inputs, 0, LEARNING_RATES[0], epochs=1)
        start = time.time()
        model.fit(X, y)  # one epoch, no validation checks
        epoch = time.time() - start
        val_rows, test_rows = len(val), len(test)
        base_run = per_row * (val_rows + test_rows)
        ft_run = per_row * val_rows + MAX_EPOCHS * (epoch + per_row * val_rows) + per_row * (val_rows + test_rows)
        print(f"scoring: {per_row * 1000:.2f} ms per row -> {per_row * val_rows / 60:.1f} min for the full validation set")
        print(f"one fine-tuning epoch (no validation): {epoch:.0f} s")
        print(f"estimate: base run {base_run / 60:.0f} min; fine-tuned run at most {ft_run / 60:.0f} min "
              f"({MAX_EPOCHS} epochs, each with a full validation check). Both must stay under 30 min;")
        print("if not, lower N_ESTIMATORS or MAX_EPOCHS at the top of this file. TIME_LIMIT also stops fine-tuning early.")

    elif args.tune_base:
        for rule in ROW_RULES:
            results, config = run("base", splits, inputs, rule, 0)
            save_results(f"level2_tabpfn_tune_base_{rule}_val", results["val"], config)

    elif args.tune_ft:
        rule = best_tune("level2_tabpfn_tune_base_*_val.json", "row_rule")
        for lr in LEARNING_RATES:
            results, config = run("ft", splits, inputs, rule, 0, lr=lr)
            save_results(f"level2_tabpfn_tune_ft_lr{lr:g}_val", results["val"], config)

    else:
        rule = best_tune("level2_tabpfn_tune_base_*_val.json", "row_rule")
        lr = best_tune("level2_tabpfn_tune_ft_*_val.json", "learning_rate")
        for seed in [args.seed] if args.seed is not None else SEEDS:
            for kind in ("base", "ft"):
                results, config = run(kind, splits, inputs, rule, seed, lr=lr, score_test=True)
                for split in ("val", "test"):
                    save_results(f"level2_tabpfn_{kind}_seed{seed}_{split}", results[split], config)
