"""Read results/*.json and print the README tables. Every number in the README comes from here.

    python summarize_results.py

Seeded models show mean ± standard deviation over seeds 0, 1 and 2. The standard deviation is the
sample standard deviation (ddof=1). The per-seed values are printed too, to check by hand.
"""
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = (0, 1, 2)
METRICS = [("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"),
           ("precision_at_threshold", "Precision at the threshold"), ("recall_at_threshold", "Recall at the threshold")]
# (level, model, file prefix, has seeds). Rows whose files do not exist yet are skipped.
MODELS = [
    ("0", "Logistic regression", "level0_logreg", False),
    ("1", "Embedding MLP + history features", "level1_mlp", True),
    ("Reference", "LightGBM on the Level 1 features (not a level)", "reference_lgbm", False),
    ("2", "TabPFN, not fine-tuned", "level2_tabpfn_base", True),
    ("2", "TabPFN, fine-tuned", "level2_tabpfn_ft", True),
]


def load(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def runs(prefix, seeded, split):
    """The saved metrics of every run of a model on one split, or None if any file is missing."""
    names = [f"{prefix}_seed{s}_{split}" for s in SEEDS] if seeded else [f"{prefix}_{split}"]
    records = [load(n) for n in names]
    return None if any(r is None for r in records) else [r["metrics"] for r in records]


def cell(values):
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}"


def files(prefix, seeded):
    return f"`{prefix}_seed{{0,1,2}}_*.json`" if seeded else f"`{prefix}_*.json`"


print("## Results table (PR-AUC; seeded rows: mean ± sample sd over seeds 0, 1, 2)\n")
print("| Level | Model | Validation | Test | Results files |")
print("|---|---|---:|---:|---|")
for level, model, prefix, seeded in MODELS:
    val, test = runs(prefix, seeded, "val"), runs(prefix, seeded, "test")
    if val and test:
        print(f"| {level} | {model} | {cell([m['pr_auc'] for m in val])} | "
              f"{cell([m['pr_auc'] for m in test])} | {files(prefix, seeded)} |")

print("\n## All metrics\n")
print("| Level | Model | Split | " + " | ".join(label for _, label in METRICS) + " |")
print("|---|---|---|" + "---:|" * len(METRICS))
for level, model, prefix, seeded in MODELS:
    for split, split_name in (("val", "Validation"), ("test", "Test")):
        metrics = runs(prefix, seeded, split)
        if metrics:
            print(f"| {level} | {model} | {split_name} | "
                  + " | ".join(cell([m[k] for m in metrics]) for k, _ in METRICS) + " |")

print("\n## Per seed, to check by hand (PR-AUC)\n")
for level, model, prefix, seeded in MODELS:
    if seeded:
        for split in ("val", "test"):
            metrics = runs(prefix, seeded, split)
            if metrics:
                print(f"{prefix} {split}: " + ", ".join(f"seed {s} {m['pr_auc']:.4f}" for s, m in zip(SEEDS, metrics)))

tune = sorted(RESULTS.glob("level1_mlp_tune_*_val.json"))
if tune:
    print("\n## Level 1 tuning on validation (seed 0, one setting changed at a time from `default`)\n")
    print("| Run | Changed | Validation PR-AUC | Best epoch | Epochs run | Seconds | Parameters |")
    print("|---|---|---:|---:|---:|---:|---:|")
    default = load("level1_mlp_tune_default_val")["config"] if load("level1_mlp_tune_default_val") else {}
    for path in tune:
        record = json.loads(path.read_text())
        name = path.stem.removeprefix("level1_mlp_tune_").removesuffix("_val")
        config = record["config"]
        changed = ", ".join(f"{k} = {config[k]}" for k in ("lr", "hidden", "dropout", "pos_weight", "history_features",
                                                            "high_cardinality") if config.get(k) != default.get(k))
        print(f"| {name} | {changed or '-'} | {record['metrics']['pr_auc']:.3f} | {config['best_epoch']} | "
              f"{config['epochs_run']} | {config['train_seconds']:.0f} | {config['parameters']:,} |")

with_history = runs("level1_mlp", True, "val")
without = [load(f"level1_mlp_ablate_no_history_seed{s}_val") for s in SEEDS]
if with_history and all(without):
    print("\n## History features on validation (final setting, seeds 0, 1, 2)\n")
    print("| | Validation PR-AUC | Results files |")
    print("|---|---:|---|")
    print(f"| With history features | {cell([m['pr_auc'] for m in with_history])} | `level1_mlp_seed{{0,1,2}}_val.json` |")
    print(f"| Without history features | {cell([r['metrics']['pr_auc'] for r in without])} | "
          f"`level1_mlp_ablate_no_history_seed{{0,1,2}}_val.json` |")

# Past the average: Level 0 (refit in level0_diagnosis.json) next to the seeded models (mean ± sd over seeds), by group.
# The Level 2 columns appear once its final files exist.
diagnosis = load("level0_diagnosis")
by_group_models = [("Level 1", "level1_mlp"), ("Level 2 not fine-tuned", "level2_tabpfn_base"),
                   ("Level 2 fine-tuned", "level2_tabpfn_ft")]
by_group_models = [(label, {split: runs(prefix, True, split) for split in ("val", "test")})
                   for label, prefix in by_group_models]
by_group_models = [(label, r) for label, r in by_group_models if r["val"] and r["test"]]
if diagnosis and by_group_models:
    print("\n## PR-AUC by group (Level 0 from `level0_diagnosis.json`, the others mean ± sd over seeds 0, 1, 2)\n")
    print("Compare each PR-AUC with the group's fraud rate, its random-guessing value.\n")
    print("| Group | Value | Split | Rows | Fraud rate | Level 0 PR-AUC | "
          + " | ".join(f"{label} PR-AUC" for label, _ in by_group_models) + " |")
    print("|---|---|---|---:|---:|---:|" + "---:|" * len(by_group_models))
    for group in ("week", "card_seen_in_train", "has_identity", "product"):
        for split, split_name in (("val", "Validation"), ("test", "Test")):
            level0 = diagnosis["metrics"][split]["by_group"][group]
            for value, m0 in level0.items():
                cells = []
                for _, results in by_group_models:
                    per_seed = [m["by_group"][group].get(value) for m in results[split]]
                    cells.append(cell([m["pr_auc"] for m in per_seed]) if all(per_seed) else "-")
                print(f"| {group} | {value} | {split_name} | {m0['rows']:,} | {m0['fraud_rate']:.3f} | "
                      f"{m0['pr_auc']:.3f} | " + " | ".join(cells) + " |")

# Level 2: the choices on validation, and which fine-tuning epoch each final run kept (0 = pretrained weights)
level2_tune = sorted(RESULTS.glob("level2_tabpfn_tune_*_val.json"))
if level2_tune:
    print("\n## Level 2 tuning on the full validation set (seed 0)\n")
    print("| Run | Rows | Fraud share in the rows | Learning rate | Validation PR-AUC | Kept epoch | Seconds |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for path in level2_tune:
        record = json.loads(path.read_text())
        config = record["config"]
        print(f"| {path.stem.removeprefix('level2_tabpfn_tune_').removesuffix('_val')} | {config['row_rule']} | "
              f"{config['sample_fraud_rate']:.3f} | {config.get('learning_rate', '-')} | "
              f"{record['metrics']['pr_auc']:.3f} | {config.get('kept_epoch', '-')} | {config['total_seconds']:.0f} |")
finetuned = [load(f"level2_tabpfn_ft_seed{s}_val") for s in SEEDS]
if all(finetuned):
    print("\nLevel 2 fine-tuned, kept epoch per seed (0 = the pretrained weights were kept): "
          + ", ".join(f"seed {s} epoch {r['config']['kept_epoch']}" for s, r in zip(SEEDS, finetuned)))
    # Validation PR-AUC after each fine-tuning epoch (epoch 0 = the pretrained weights, before any update)
    print("\n## Level 2 fine-tuning, validation PR-AUC per epoch (0 = before fine-tuning)\n")
    epochs = max(len(r["config"]["epoch_log"]) for r in finetuned)
    print("| Seed | " + " | ".join(str(e) for e in range(epochs)) + " |")
    print("|---|" + "---:|" * epochs)
    for s, r in zip(SEEDS, finetuned):
        log = {e["epoch"]: e["val_pr_auc"] for e in r["config"]["epoch_log"]}
        print(f"| {s} | " + " | ".join(f"{log[e]:.3f}" if e in log else "-" for e in range(epochs)) + " |")

# Level 2 run times: one final run = fit, then scoring the full validation and test sets
final_runs = [(kind, s, load(f"level2_tabpfn_{kind}_seed{s}_val")) for kind in ("base", "ft") for s in SEEDS]
if all(r for _, _, r in final_runs):
    print("\n## Level 2 final runs: time per run\n")
    print("| Model | Seed | Device | Fit seconds | Total seconds |")
    print("|---|---:|---|---:|---:|")
    for kind, s, r in final_runs:
        c = r["config"]
        print(f"| {c['model']} | {s} | {c['device']} | {c['fit_seconds']:.0f} | {c['total_seconds']:.0f} |")
