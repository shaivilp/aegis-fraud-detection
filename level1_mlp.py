"""Level 1: an MLP with learned embeddings for the categorical columns, plus my past-only history features.

    python level1_mlp.py --smoke    code check: 40,000 training rows, 2 epochs, validation only, saves nothing
    python level1_mlp.py --tune     choices on validation, seed 0: one setting changed at a time
    python level1_mlp.py            the final setting with seeds 0, 1, 2: validation and test, run once
    python level1_mlp.py --ablate   the final setting without history features, seeds 0, 1, 2, validation only
    python level1_mlp.py --figure-only   redraws figures/level1_mlp_seed0_curves.png from the seed 0 file

Everything that learns from data (medians, scaling, vocabularies, the network) uses the training split
only. The number of epochs is chosen by validation PR-AUC, and the alert threshold on validation.
"""
import argparse
import copy
import json
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from features import HISTORY_COLUMNS, TabularEncoder, add_history_features, by_group, card_key
from fraud import ROOT, TARGET, choose_threshold, evaluate, load_splits
from mustcite import save_results

# Starting point for tuning. Settings not in TUNE_RUNS are fixed and not tuned.
DEFAULT = {
    "lr": 1e-3, "hidden": 256, "dropout": 0.2, "pos_weight": 1.0,  # tuned below
    "history_features": True, "high_cardinality": True,  # tried without, below
    "weight_decay": 1e-5, "batch_size": 1024, "max_epochs": 30, "patience": 4, "min_count": 20,
}
# One setting changed at a time from DEFAULT; each run saves results/level1_mlp_tune_<name>_val.json
TUNE_RUNS = {
    "default": {},
    "lr_3e-4": {"lr": 3e-4}, "lr_3e-3": {"lr": 3e-3},
    "hidden_128": {"hidden": 128}, "hidden_512": {"hidden": 512},
    "dropout_0": {"dropout": 0.0}, "dropout_0.4": {"dropout": 0.4},
    "pos_weight_5": {"pos_weight": 5.0},
    "no_history": {"history_features": False},
    "no_high_cardinality": {"high_cardinality": False},
}
# Chosen on validation: the tune run with the highest validation PR-AUC was hidden_512
# (results/level1_mlp_tune_hidden_512_val.json). Every other setting stays at DEFAULT.
FINAL = dict(DEFAULT, hidden=512)
SEEDS = (0, 1, 2)
SMOKE_ROWS = 40_000
HIGH_CARDINALITY = 64  # the same cut as Level 0: columns with more training values than this
EVAL_BATCH = 8192
# Not Apple's MPS GPU: its embedding gradient has no deterministic version, so two runs with the same
# seed ended with different validation PR-AUC. On the M4 CPU, reruns are bit-identical and take a few
# seconds per epoch. On Colab, CUDA is used; GPU runs may differ slightly from the CPU files.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class EmbeddingMLP(nn.Module):
    """Each categorical column gets its own embedding table; the embeddings are concatenated with the
    numeric inputs and passed through two hidden layers to one logit (the log-odds of fraud)."""

    def __init__(self, n_numeric, cardinalities, hidden, dropout):
        super().__init__()
        # Small tables for columns with few values, at most 16 numbers per value
        self.embeddings = nn.ModuleList(nn.Embedding(n, min(16, (n + 1) // 2)) for n in cardinalities)
        width = n_numeric + sum(e.embedding_dim for e in self.embeddings)
        self.layers = nn.Sequential(
            nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, numeric, codes):
        embedded = [table(codes[:, j]) for j, table in enumerate(self.embeddings)]
        return self.layers(torch.cat([numeric] + embedded, dim=1)).squeeze(1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the GPU


def encode(settings, splits, cache):
    """Fit the encoder on train and encode every split, once per feature choice."""
    key = (settings["history_features"], settings["high_cardinality"], settings["min_count"])
    if key not in cache:
        train = splits["train"]
        high = [c for c in train.columns if isinstance(train[c].dtype, pd.CategoricalDtype)
                and train[c].nunique() > HIGH_CARDINALITY]
        encoder = TabularEncoder(min_count=settings["min_count"],
                                 drop_categorical=() if settings["high_cardinality"] else high)
        encoder.fit(train, extra_numeric=HISTORY_COLUMNS if settings["history_features"] else ())
        tensors = {}
        for name, df in splits.items():
            numeric, codes = encoder.transform(df)
            assert np.isfinite(numeric).all(), name
            tensors[name] = (torch.from_numpy(numeric).to(DEVICE), torch.from_numpy(codes).to(DEVICE),
                             torch.from_numpy(df[TARGET].to_numpy(np.float32)).to(DEVICE))
        cache[key] = (encoder, tensors)
    return cache[key]


@torch.no_grad()
def predict_logits(model, numeric, codes):
    model.eval()
    return torch.cat([model(numeric[i:i + EVAL_BATCH], codes[i:i + EVAL_BATCH])
                      for i in range(0, len(numeric), EVAL_BATCH)])


def train_one(settings, encoder, tensors, seed):
    """Train with early stopping on validation PR-AUC. Returns the best model and the per-epoch history."""
    set_seed(seed)
    numeric, codes, y = tensors["train"]
    val_numeric, val_codes, val_y = tensors["val"]
    model = EmbeddingMLP(numeric.shape[1], encoder.cardinalities(), settings["hidden"], settings["dropout"]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(settings["pos_weight"], device=DEVICE))
    order = torch.Generator().manual_seed(seed)  # the order of the training batches

    history, best_pr_auc, best_epoch, best_state = [], -1.0, 0, None
    start = time.time()
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train()
        permutation = torch.randperm(len(y), generator=order).to(DEVICE)
        total_loss = torch.zeros((), device=DEVICE)  # summed on the device: no slow sync per batch
        for i in range(0, len(y), settings["batch_size"]):
            batch = permutation[i:i + settings["batch_size"]]
            loss = loss_fn(model(numeric[batch], codes[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(batch)
        val_logits = predict_logits(model, val_numeric, val_codes)
        val_pr_auc = average_precision_score(val_y.cpu().numpy(), torch.sigmoid(val_logits).cpu().numpy())
        history.append({"epoch": epoch, "train_loss": total_loss.item() / len(y),
                        "val_loss": loss_fn(val_logits, val_y).item(), "val_pr_auc": float(val_pr_auc)})
        print(f"  epoch {epoch:2d}  train loss {history[-1]['train_loss']:.4f}  "
              f"val loss {history[-1]['val_loss']:.4f}  val PR-AUC {val_pr_auc:.4f}", flush=True)
        if val_pr_auc > best_pr_auc:
            best_pr_auc, best_epoch, best_state = val_pr_auc, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= settings["patience"]:
            break  # no improvement for `patience` epochs
    model.load_state_dict(best_state)
    return model, history, best_epoch, time.time() - start


def config_for(settings, encoder, model, seed, history, best_epoch, seconds, train_rows):
    return {
        "model": "embedding MLP", **settings, "seed": seed,
        "best_epoch": best_epoch, "epochs_run": len(history), "train_seconds": round(seconds, 1),
        "train_rows": train_rows, "device": DEVICE,
        "parameters": sum(p.numel() for p in model.parameters()),
        "numeric_inputs": len(encoder.numeric), "missing_indicators": len(encoder.indicator_columns),
        "categorical_columns": len(encoder.categorical), "embedding_dims": [e.embedding_dim for e in model.embeddings],
        "history_columns": HISTORY_COLUMNS if settings["history_features"] else [],
        "early_stopping": "best validation PR-AUC", "threshold_chosen_on": "validation",
        "epoch_log": history,
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__},
    }


def plot_curves(history, best_epoch, path):
    """Training and validation loss per epoch, and validation PR-AUC, with the kept epoch marked."""
    blue, orange, gray = "#257de0", "#f47230", "#8c8c8c"  # dataviz reference palette, slots 1-2
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax1.plot(epochs, [h["train_loss"] for h in history], color=blue, lw=2, marker="o", ms=6,
             label="training loss")
    ax1.plot(epochs, [h["val_loss"] for h in history], color=orange, lw=2, marker="s", ms=6,
             label="validation loss")
    ax2.plot(epochs, [h["val_pr_auc"] for h in history], color=blue, lw=2, marker="o", ms=6,
             label="validation PR-AUC")
    for ax, title in ((ax1, "Loss per epoch"), (ax2, "Validation PR-AUC per epoch")):
        ax.axvline(best_epoch, color=gray, lw=1, ls="--")
        ax.text(best_epoch, 0.02, f" kept: epoch {best_epoch}", transform=ax.get_xaxis_transform(),
                color="#444444", fontsize=9)
        ax.set_xlabel("epoch")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    # Two series on the left: a legend (in the empty band between the curves) and direct end labels.
    # One series on the right: the title names it, so no legend.
    ax1.legend(frameon=False, fontsize=9, loc="center right")
    for key, name in (("train_loss", "training"), ("val_loss", "validation")):
        ax1.annotate(name, (epochs[-1], history[-1][key]), xytext=(6, 0), textcoords="offset points",
                     va="center", fontsize=9, color="#191919")
    ax1.set_xlim(right=epochs[-1] + 2)  # room for the end labels
    ax1.set_xlabel("epoch\n(training loss: average over the epoch's batches, with dropout on)")
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--tune", action="store_true")
    mode.add_argument("--ablate", action="store_true")
    mode.add_argument("--figure-only", action="store_true")  # redraw the figure from the seed 0 file
    args = parser.parse_args()
    if args.figure_only:
        config = json.loads((ROOT / "results" / "level1_mlp_seed0_val.json").read_text())["config"]
        plot_curves(config["epoch_log"], config["best_epoch"], ROOT / "figures" / "level1_mlp_seed0_curves.png")
        raise SystemExit
    print(f"device: {DEVICE}")

    train, val, test = add_history_features(*load_splits())  # history uses earlier rows only
    seen_cards = set(card_key(train))
    if args.smoke:
        train = train.sample(SMOKE_ROWS, random_state=0).reset_index(drop=True)
    splits = {"train": train, "val": val}
    if not (args.smoke or args.tune or args.ablate):
        splits["test"] = test  # only the final run reads the test split
    cache = {}

    if args.smoke:
        runs = [("smoke", dict(DEFAULT, max_epochs=2), 0)]
    elif args.tune:
        runs = [(f"level1_mlp_tune_{name}_val", dict(DEFAULT, **change), 0) for name, change in TUNE_RUNS.items()]
    elif args.ablate:
        runs = [(f"level1_mlp_ablate_no_history_seed{seed}_val", dict(FINAL, history_features=False), seed) for seed in SEEDS]
    else:
        runs = [(f"level1_mlp_seed{seed}", FINAL, seed) for seed in SEEDS]

    for name, settings, seed in runs:
        print(f"{name}: seed {seed}, {settings}", flush=True)
        encoder, tensors = encode(settings, splits, cache)
        model, history, best_epoch, seconds = train_one(settings, encoder, tensors, seed)
        config = config_for(settings, encoder, model, seed, history, best_epoch, seconds, len(train))
        val_score = torch.sigmoid(predict_logits(model, *tensors["val"][:2])).cpu().numpy().astype(float)
        threshold = choose_threshold(val[TARGET], val_score)
        val_metrics = evaluate(val[TARGET], val_score, threshold)
        val_metrics["by_group"] = by_group(val, val_score, threshold, seen_cards)
        if args.smoke:
            print("smoke test, nothing saved:", {k: round(v, 4) for k, v in val_metrics.items() if k != "by_group"})
            continue
        if args.tune or args.ablate:
            save_results(name, val_metrics, config)
            continue
        save_results(f"{name}_val", val_metrics, config)
        test_score = torch.sigmoid(predict_logits(model, *tensors["test"][:2])).cpu().numpy().astype(float)
        test_metrics = evaluate(test[TARGET], test_score, threshold)  # the validation threshold, unchanged
        test_metrics["by_group"] = by_group(test, test_score, threshold, seen_cards)
        save_results(f"{name}_test", test_metrics, config)
        if seed == 0:
            plot_curves(history, best_epoch, ROOT / "figures" / "level1_mlp_seed0_curves.png")
