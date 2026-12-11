"""Level 3: how much does the way the data is split change the score of the same model?

The question: how much of a random split's advantage comes from seeing the same cards in training
and evaluation, and how much from ignoring change over time? The Level 1 MLP, with its final
settings (level1_mlp.FINAL), is trained on three splits that differ only in which rows go where:

    random         rows shuffled, then 70% / 15% / 15%
    card_disjoint  approximate card keys shuffled, then cut so about 70% / 15% / 15% of the rows go to
                   train / validation / test; every card is on one side only
    time           the project's split (fraud.load_splits): the first 70% in time, then 15%, then 15%

    random - card_disjoint   what seeing the same cards is worth
    card_disjoint - time     what ignoring time is worth, once repeat cards are removed

Everything else is held fixed: the same rows, the same history features (computed once, over all rows
in time order, from earlier rows only and never from labels, so a transaction has the same inputs in
every split), the same encoder fitted on each split's own training rows, the same network and
settings, early stopping and the alert threshold on each split's own validation rows, and seeds 0, 1, 2.
The split itself uses one fixed shuffle (SPLIT_SEED), so only the training seed changes between seeds.

    python level3_splits.py              9 runs: 3 splits x seeds 0, 1, 2, validation and test
    python level3_splits.py --summary    prints the Level 3 table and draws figures/level3_splits.png
"""
import argparse
import gc
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from features import add_history_features, by_group, card_key
from fraud import ROOT, TARGET, TEST_START, TIME, VAL_START, choose_threshold, evaluate, load_splits
from level1_mlp import DEVICE, FINAL, SEEDS, config_for, encode, predict_logits, train_one
from mustcite import save_results

SPLITS = ("random", "card_disjoint", "time")
SPLIT_SEED = 0  # one fixed shuffle for the random and card-disjoint splits


def make_splits(df):
    """Row positions of train / val / test for each of the three splits. df is in time order."""
    n = len(df)
    rng = np.random.default_rng(SPLIT_SEED)
    out = {}

    order = rng.permutation(n)
    a, b = int(n * VAL_START), int(n * TEST_START)
    out["random"] = (np.sort(order[:a]), np.sort(order[a:b]), np.sort(order[b:]))

    keys = card_key(df).to_numpy()
    unique_keys, key_index, key_rows = np.unique(keys, return_inverse=True, return_counts=True)
    shuffled = rng.permutation(len(unique_keys))
    cumulative = np.cumsum(key_rows[shuffled]) / n  # share of rows covered after each card
    side = np.empty(len(unique_keys), dtype=np.int8)
    side[shuffled] = np.where(cumulative <= VAL_START, 0, np.where(cumulative <= TEST_START, 1, 2))
    row_side = side[key_index]
    out["card_disjoint"] = tuple(np.flatnonzero(row_side == s) for s in range(3))

    val_start, test_start = df.attrs["val_start"], df.attrs["test_start"]
    t = df[TIME].to_numpy()
    out["time"] = (np.flatnonzero(t < val_start), np.flatnonzero((t >= val_start) & (t < test_start)),
                   np.flatnonzero(t >= test_start))
    return out


def run():
    print(f"device: {DEVICE}", flush=True)
    train, val, test = add_history_features(*load_splits())  # history from earlier rows only
    val_start, test_start = val[TIME].min(), test[TIME].min()
    df = pd.concat([train, val, test], ignore_index=True)  # still in time order
    del train, val, test
    df.attrs.update(val_start=val_start, test_start=test_start)
    splits = make_splits(df)
    df.attrs.clear()

    for split_name in SPLITS:
        parts = {name: df.iloc[rows].reset_index(drop=True)
                 for name, rows in zip(("train", "val", "test"), splits[split_name])}
        seen_cards = set(card_key(parts["train"]))
        overlap = {name: float(card_key(parts[name]).isin(seen_cards).mean()) for name in ("val", "test")}
        print(f"\n{split_name}: rows {[len(p) for p in parts.values()]}, "
              f"fraud rate {[round(float(p[TARGET].mean()), 4) for p in parts.values()]}, "
              f"rows with a card seen in train {overlap}", flush=True)
        cache = {}
        for seed in SEEDS:
            name = f"level3_{split_name}_seed{seed}"
            encoder, tensors = encode(FINAL, parts, cache)
            model, history, best_epoch, seconds = train_one(FINAL, encoder, tensors, seed)
            config = config_for(FINAL, encoder, model, seed, history, best_epoch, seconds, len(parts["train"]))
            config.update(split=split_name, split_seed=SPLIT_SEED,
                          split_rows={k: len(v) for k, v in parts.items()},
                          split_fraud_rate={k: float(v[TARGET].mean()) for k, v in parts.items()},
                          card_seen_in_train_share=overlap, gpu=torch.cuda.get_device_name(0)
                          if DEVICE == "cuda" else None)
            val_score = torch.sigmoid(predict_logits(model, *tensors["val"][:2])).cpu().numpy().astype(float)
            threshold = choose_threshold(parts["val"][TARGET], val_score)
            val_metrics = evaluate(parts["val"][TARGET], val_score, threshold)
            val_metrics["by_group"] = by_group(parts["val"], val_score, threshold, seen_cards)
            save_results(f"{name}_val", val_metrics, config)
            test_score = torch.sigmoid(predict_logits(model, *tensors["test"][:2])).cpu().numpy().astype(float)
            test_metrics = evaluate(parts["test"][TARGET], test_score, threshold)  # validation threshold
            test_metrics["by_group"] = by_group(parts["test"], test_score, threshold, seen_cards)
            save_results(f"{name}_test", test_metrics, config)
            print(f"{name}: best epoch {best_epoch}, {seconds:.0f} s, val PR-AUC {val_metrics['pr_auc']:.4f}, "
                  f"test PR-AUC {test_metrics['pr_auc']:.4f}", flush=True)
            del model
        del cache, encoder, tensors, parts
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()


def load(split_name, part):
    return [json.loads((ROOT / "results" / f"level3_{split_name}_seed{s}_{part}.json").read_text())
            for s in SEEDS]


def mean_sd(values):
    return float(np.mean(values)), float(np.std(values, ddof=1))


def summary():
    labels = {"random": "Random", "card_disjoint": "Card-disjoint", "time": "Time"}
    rows = {}
    print("| Split | Part | Rows | Fraud rate | Card seen in train | PR-AUC | ROC-AUC | Recall at threshold | Kept epochs |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for split_name in SPLITS:
        for part in ("val", "test"):
            runs = load(split_name, part)
            m = [r["metrics"] for r in runs]
            c = runs[0]["config"]
            pr, roc, rec = (mean_sd([x[k] for x in m]) for k in ("pr_auc", "roc_auc", "recall_at_threshold"))
            rows[(split_name, part)] = pr
            print(f"| {labels[split_name]} | {part} | {m[0]['rows']:,} | {m[0]['fraud_rate']:.3f} | "
                  f"{c['card_seen_in_train_share'][part]:.3f} | {pr[0]:.3f} ± {pr[1]:.3f} | "
                  f"{roc[0]:.3f} ± {roc[1]:.3f} | {rec[0]:.3f} ± {rec[1]:.3f} | "
                  f"{', '.join(str(r['config']['best_epoch']) for r in runs)} |")
    print()
    for part in ("val", "test"):
        r, c, t = (np.array([x["metrics"]["pr_auc"] for x in load(s, part)]) for s in SPLITS)
        print(f"{part}: random - card_disjoint = {(r - c).mean():.3f} ± {(r - c).std(ddof=1):.3f}  "
              f"card_disjoint - time = {(c - t).mean():.3f} ± {(c - t).std(ddof=1):.3f}  "
              f"random - time = {(r - t).mean():.3f} ± {(r - t).std(ddof=1):.3f}  (paired by seed)")
    print()
    print("Time split, test, by card seen in training (by_group):")
    for value in ("False", "True"):
        g = [x["metrics"]["by_group"]["card_seen_in_train"][value] for x in load("time", "test")]
        pr = mean_sd([x["pr_auc"] for x in g])
        print(f"  seen={value}: rows {g[0]['rows']:,}, fraud rate {g[0]['fraud_rate']:.3f}, "
              f"PR-AUC {pr[0]:.3f} ± {pr[1]:.3f}")
    print("Random split, test, by card seen in training (by_group):")
    for value in ("False", "True"):
        g = [x["metrics"]["by_group"]["card_seen_in_train"].get(value) for x in load("random", "test")]
        if g[0] is None:
            continue
        pr = mean_sd([x["pr_auc"] for x in g])
        print(f"  seen={value}: rows {g[0]['rows']:,}, fraud rate {g[0]['fraud_rate']:.3f}, "
              f"PR-AUC {pr[0]:.3f} ± {pr[1]:.3f}")

    # Figure: PR-AUC per split, validation and test, mean with the seed sd, and each split's fraud rate
    blue, orange, gray = "#257de0", "#f47230", "#8c8c8c"
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    x = np.arange(len(SPLITS))
    for offset, part, color in ((-0.18, "val", blue), (0.18, "test", orange)):
        means = [rows[(s, part)][0] for s in SPLITS]
        sds = [rows[(s, part)][1] for s in SPLITS]
        bars = ax.bar(x + offset, means, 0.34, yerr=sds, capsize=3, color=color,
                      label="validation" if part == "val" else "test")
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, m + 0.015, f"{m:.3f}", ha="center", fontsize=8)
        rates = [load(s, part)[0]["metrics"]["fraud_rate"] for s in SPLITS]
        ax.scatter(x + offset, rates, marker="_", s=250, color="#191919", zorder=3,
                   label="fraud rate (random guessing)" if part == "test" else None)
    ax.set_xticks(x, [labels[s] for s in SPLITS])
    ax.set_ylabel("PR-AUC (mean ± sd, seeds 0-2)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    path = ROOT / "figures" / "level3_splits.png"
    fig.savefig(path, dpi=200)
    print(f"wrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", action="store_true")
    if parser.parse_args().summary:
        summary()
    else:
        run()
