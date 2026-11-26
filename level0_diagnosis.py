"""Where does Level 0 lose PR-AUC between validation (0.410) and test (0.187)?

    python level0_diagnosis.py                 writes results/level0_diagnosis.json and figures/level0_weekly.png
    python level0_diagnosis.py --figure-only   redraws the figure from results/level0_diagnosis.json

My professor asked for this before Level 1: PR-AUC week by week across validation and test, and on
card keys seen and not seen in training, to tell drift apart from something in the test period.

Level 0 was already evaluated on test, once. This script refits the same deterministic model and
first checks that it reproduces the saved scores. It then only describes where the scores come
from. Nothing here is used to choose a Level 1 setting: Level 1 is chosen on validation only.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from features import SECONDS_PER_DAY, by_group, card_key, week
from fraud import ROOT, TARGET, TIME, choose_threshold, evaluate, load_splits
from level0_logreg import build_model
from mustcite import save_results

QUANTILES = [0.5, 0.9, 0.95, 0.99]
# lbfgs stops within a tolerance, so on another machine the weights (and the threshold) can differ
# in the 4th decimal. The refit must agree with the saved scores within these tolerances.
TOLERANCE = {"pr_auc": 0.001, "roc_auc": 0.001, "precision_at_threshold": 0.01, "recall_at_threshold": 0.01}
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8c8c8c"  # dataviz reference palette, slots 1-2
RESULTS_FILE = ROOT / "results" / "level0_diagnosis.json"
FIGURE_FILE = ROOT / "figures" / "level0_weekly.png"


def diagnose():
    train, val, test = load_splits()
    model, numeric, low_cardinality, _ = build_model(train)
    columns = numeric + low_cardinality
    print("refitting Level 0 (a few minutes)...")
    model.fit(train[columns], train[TARGET])
    scores = {"val": model.predict_proba(val[columns])[:, 1], "test": model.predict_proba(test[columns])[:, 1]}
    threshold = choose_threshold(val[TARGET], scores["val"])

    # 1. The refit must reproduce the saved Level 0 results, or nothing below describes that model.
    reproduction = {}
    for split, df in (("val", val), ("test", test)):
        saved = json.loads((ROOT / "results" / f"level0_logreg_{split}.json").read_text())["metrics"]
        refit = evaluate(df[TARGET], scores[split], threshold)
        reproduction[split] = {k: {"saved": saved[k], "refit": refit[k]} for k in list(TOLERANCE) + ["threshold"]}
        for k, tolerance in TOLERANCE.items():
            assert abs(refit[k] - saved[k]) < tolerance, (split, k, refit[k], saved[k])
    print("refit reproduces results/level0_logreg_{val,test}.json within", TOLERANCE)

    # 2. The same scores, broken down
    seen_cards = set(card_key(train))
    metrics = {"threshold": threshold}
    for split, df in (("val", val), ("test", test)):
        y, score = df[TARGET].to_numpy(), scores[split]
        weeks = week(df)
        not_fraud = score[y == 0]
        metrics[split] = {
            "overall": evaluate(y, score, threshold),
            "by_group": by_group(df, score, threshold, seen_cards),
            "first_day_of_week": {str(w): float(df[TIME][weeks == w].min() / SECONDS_PER_DAY)
                                  for w in np.unique(weeks)},
            # Do legitimate transactions score higher in one split? That lowers precision at a fixed
            # threshold even when the ranking (ROC-AUC) barely changes.
            "not_fraud_score_quantiles": {str(q): float(np.quantile(not_fraud, q)) for q in QUANTILES},
            "fraud_score_quantiles": {str(q): float(np.quantile(score[y == 1], q)) for q in QUANTILES},
            "not_fraud_share_flagged": float((not_fraud >= threshold).mean()),
            "share_of_rows_by_product": df["ProductCD"].astype(str).value_counts(normalize=True).to_dict(),
        }
    config = {
        "model": "Level 0 logistic regression, refit with level0_logreg.build_model (same settings)",
        "week": "floor(TransactionDT / 7 days), computed per split; a week can be split between val and test",
        "card_key": "card1 to card6 joined; seen = the key appears in the training split",
        "threshold_chosen_on": "validation",
        "purpose": "descriptive; not used to choose any later setting",
        "reproduction_tolerance": TOLERANCE,
        "reproduction_of_saved_level0": reproduction,
    }
    save_results("level0_diagnosis", metrics, config)


def plot_weekly():
    """Weekly PR-AUC (with its random-guessing baseline, the weekly fraud rate), and weekly precision
    and recall at the validation threshold. Read from the results file. One y-scale per panel."""
    metrics = json.loads(RESULTS_FILE.read_text())["metrics"]
    xs, pr_auc, fraud_rate, precision, recall = [], [], [], [], []
    for split in ("val", "test"):
        for w, m in metrics[split]["by_group"]["week"].items():
            xs.append(metrics[split]["first_day_of_week"][w])
            pr_auc.append(m["pr_auc"]); fraud_rate.append(m["fraud_rate"])
            precision.append(m["precision_at_threshold"]); recall.append(m["recall_at_threshold"])
    boundary = min(metrics["test"]["first_day_of_week"].values())  # the first test day

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    ax1.plot(xs, pr_auc, color=BLUE, lw=2, marker="o", ms=6, label="PR-AUC")
    ax1.plot(xs, fraud_rate, color=GRAY, lw=2, ls="--", label="random guessing (= fraud rate)")
    ax2.plot(xs, precision, color=BLUE, lw=2, marker="o", ms=6, label="precision")
    ax2.plot(xs, recall, color=ORANGE, lw=2, marker="s", ms=6, label="recall")
    ax2.axhline(0.5, color=GRAY, lw=1, ls=":")  # the precision target set on validation
    for ax, title in ((ax1, "Level 0 PR-AUC by week"), (ax2, "Precision and recall at the validation threshold")):
        ax.axvline(boundary, color=GRAY, lw=1)
        ax.text(boundary, 0.98, " test →", transform=ax.get_xaxis_transform(), va="top", color="#444444", fontsize=9)
        ax.text(boundary, 0.98, "← validation ", transform=ax.get_xaxis_transform(), va="top", ha="right",
                color="#444444", fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_xlabel("first day of the week (days from Kaggle's reference point)")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        # Upper right, below the split labels: the data stays under 0.65, so nothing is covered
        ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.9))
    # Direct labels at the right end of each line, in text color, so identity is not color alone
    for ax, series in ((ax1, [(pr_auc, "PR-AUC")]), (ax2, [(precision, "precision"), (recall, "recall")])):
        for values, name in series:
            ax.annotate(name, (xs[-1], values[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=9, color="#191919")
    fig.tight_layout()
    FIGURE_FILE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE_FILE, dpi=150)
    print(f"wrote {FIGURE_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--figure-only", action="store_true")
    if not parser.parse_args().figure_only:
        diagnose()
    plot_weekly()
