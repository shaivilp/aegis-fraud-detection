# Aegis: Detecting Transaction Fraud Forward in Time

**Author:** Shaivil Patel · CSCI 490-B9 Deep Learning, NIU, Fall 2026

**AI tool use:** I used Claude Code (model Claude Opus 5.5). It wrote and ran `fraud.py`, `data_check.py`, `level0_logreg.py` and `download_data.py`, adapted `AGENTS.md`, and drafted the factual parts of this README from my approved topic and the files in `results/`. It laid out options for the Level 1 and Level 2 models and the Level 3 question, and I chose among them. It also found the public work listed in section 4, drafted that comparison from the projects' public descriptions, and proposed the forecasts in section 4. No code from competition participants or other public projects was used. The observation under "What I noticed" is my own, and Claude Code cleaned up its wording.

*Progress report.* Claude Code wrote and ran:
- `features.py`: the card key, the history features and the encoder
- `test_history_features.py`
- `level0_diagnosis.py`, which my professor's feedback asked for
- `level1_mlp.py`
- `reference_lgbm.py`
- `summarize_results.py`

It also wrote `level2_tabpfn.py` and its Colab cells, and tested them on small samples on my laptop. I run Level 2 on Colab's GPU. It also added `evaluate_groups` to `fraud.py` and moved the Level 0 pipeline into a function, without changing its results. It proposed the Level 1 design and tuning plan; I approved it and chose the second history entity (the card with the email domain). Claude Code drafted the factual parts of section 7: what was built, the tables, and the figures, all from `results/`. It did not search the web or read any Kaggle page or competition code.

## 1. Task

The input is one online transaction: its amount, product code, card and address fields, email domains, device and identity information when available, and Vesta's anonymized engineered features. The output is the probability that the transaction is fraud (`isFraud = 1`).

One real example from the training split, showing a few of its fields:

> **Input:** `day` = 115.9, `TransactionAmt` = 171.00, `ProductCD` = W, `card4` = visa, `card6` = credit, `P_emaildomain` = missing, `R_emaildomain` = missing, `DeviceType` = missing, `has identity data` = no, `missing` = 53%
>
> **Label:** 1 (fraud)

## 2. Motivation

A payment company or an online merchant could use this model to decide which transactions to block or send for review. It is hard because fraud is rare, only 3.52% of training transactions, so a model can look accurate while catching almost none of it. Many values are missing: 45.12% of the feature values in the training split are empty, and only 26.59% of training transactions have identity data. Several important fields are categories with thousands of possible values, and the useful signals are interactions between fields. The model must also work on transactions later than any it was trained on, while behavior changes over time.

## 3. Data

**Source.** [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) on Kaggle, with data from Vesta. I use only the two labeled files, `train_transaction.csv` joined with `train_identity.csv` on `TransactionID`, because the labels of Kaggle's test files are private.

**Size.** 590,540 transactions and 431 feature columns after the join.

**License.** The data is covered by the [Kaggle competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules). I do not commit or redistribute it: `ieee_data/` and CSV files are in `.gitignore`, and `download_data.py` fetches the files with the Kaggle API. `samples.md` holds only the six example rows the course requires, with a few columns.

**Labels.** According to the [organizers' data description](https://www.kaggle.com/c/ieee-fraud-detection/discussion/101203), a transaction is labeled fraud when a chargeback is reported on the card, and later transactions linked to it by account, email or billing address are labeled fraud too.

**Split.** I sort by `TransactionDT` and use the first 70% of rows for training, the next 15% for validation and the last 15% for test. The cuts are made at timestamps, so transactions with the same timestamp stay together. A deployed model predicts future fraud from past fraud, so training must come before validation and validation before test. The split is implemented once, in `fraud.load_splits()`.

Output of `data_check.py` (saved in `results/data_check.json`):

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Not fraud (0) | 398,840 | 85,539 | 85,498 |
| Fraud (1) | 14,538 | 3,042 | 3,083 |
| **Total** | **413,378** | **88,581** | **88,581** |
| Fraud rate | 3.52% | 3.43% | 3.48% |
| Days covered | 1.0 to 120.8 | 120.8 to 152.2 | 152.2 to 183.0 |
| Rows with identity data | 26.59% | 17.67% | 21.07% |

The data has no card id, so a card can appear in more than one split. That matches deployment, where returning customers are normal. Using the six card columns as an approximate card key, 98.66% of validation rows and 98.05% of test rows have a key already seen in training. My Level 3 question measures what this overlap is worth.

Three examples of each class are in [samples.md](samples.md).

**What I noticed.** All three fraud samples have higher transaction amounts than all three non-fraud samples. All three fraud samples used credit cards, while one of the three non-fraud samples used a debit card.

**From the data check.** In the full training split, `data_check.py` reports a median amount of 75.00 for fraud and 68.95 for not fraud.

## 4. Method

**Level 0 result** (from `results/level0_logreg_val.json` and `results/level0_logreg_test.json`). The model is logistic regression with class weighting. Its 382 numeric columns are median-imputed and standardized, and its 33 categorical columns with at most 64 values are one-hot encoded, all fitted on the training split. The 16 categorical columns with more values are left out at this level. The settings are fixed, not tuned.

| Model | Split | PR-AUC | ROC-AUC | Precision at the threshold | Recall at the threshold | PR-AUC of random guessing |
|---|---|---:|---:|---:|---:|---:|
| Level 0: logistic regression | Validation | 0.410 | 0.848 | 0.500 | 0.363 | 0.034 |
| Level 0: logistic regression | Test | 0.187 | 0.832 | 0.296 | 0.367 | 0.035 |

The threshold is the one that reaches precision 0.50 on validation, and it is reused unchanged on test.

**Plan for the next levels.** The numbers below are my forecasts, not results.

| Level | Model | Expected PR-AUC on validation |
|---|---|---:|
| 1 | PyTorch MLP with learned embeddings for categorical columns, plus my own history features | 0.50 |
| 2 | TabPFN, a pretrained tabular Transformer, fine-tuned on a subsample of rows and a reduced feature set | 0.42 |
| Reference | LightGBM on the same features as Level 1, as a strong tabular comparison (not a level) | 0.55 |
| 3 | The question below | – |

*Level 1 features.* For each transaction, the history features describe what happened earlier on the same approximate card, and on the same card used with the same purchaser email domain (the data has the domain, such as gmail.com, not the address): how many earlier transactions there were, how long ago the last one was, and how this amount compares with the earlier amounts. They are computed in time order from earlier transactions only and never use labels, so the same code could run when a transaction arrives.

*Level 2.* Following my professor's suggestion, I replaced DistilBERT on serialized text with a Transformer built for tables. I will compare [TabPFN](https://github.com/PriorLabs/TabPFN) before and after fine-tuning, so the effect of fine-tuning can be seen on its own. Each run must stay under the 30-minute limit on a Colab T4.

**Level 3 question:** How much of the advantage of a random split comes from seeing the same cards in training and evaluation, and how much comes from ignoring change over time? I will train the same model on three splits: a random split, a random split that keeps each approximate card on one side, and the time split. Comparing PR-AUC across them separates the two effects: random vs card-disjoint measures repeat cards, and card-disjoint vs time measures change over time. I will also compare the time-split score on cards seen and not seen in training.

### Closest public solutions, and how this project differs

IEEE-CIS has many public solutions. I list the closest ones I know of from their public descriptions. I did not use their code, features, settings or scores.

| Public work | What it describes | How this project differs |
|---|---|---|
| 1st place team, FraudSquad ([write-up](https://www.kaggle.com/competitions/ieee-fraud-detection/writeups/fraudsquad-1st-place-solution-part-2), [client-ID explanation](https://www.kaggle.com/c/ieee-fraud-detection/discussion/111453), [NVIDIA summary](https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution)) | Client IDs built from card, address and time fields, per-client aggregate features, and a blend of gradient-boosted tree models, aimed at Kaggle's hidden test set | I evaluate on a held-out future part of the labeled file, my history features use only earlier transactions, and my main models are a neural network and a pretrained Transformer |
| [ConlerSimmons/DSC_599_Semester_Project](https://github.com/ConlerSimmons/DSC_599_Semester_Project) | TabTransformer compared with a graph network on a 70/15/15 time split, with PR-AUC | Similar split and metric. I use an embedding MLP with past-only features, and a pretrained Transformer that is fine-tuned rather than trained from scratch |
| [MuathLoss/FT-Tabular-with-GraphSage-R-GCN-HAN-GAT-](https://github.com/MuathLoss/FT-Tabular-with-GraphSage-R-GCN-HAN-GAT-) | FT-Transformer combined with graph neural networks | I use no graph model, and my Transformer starts from pretrained weights |
| [aakashshahani/fraudguard](https://github.com/aakashshahani/fraudguard) | A leakage-focused pipeline with a chronological 70/15/15 split and PR-AUC | Similar evaluation design. My contribution is in the neural models and the Level 3 experiment |
| [lflsphere/ieee-fraud-detection](https://github.com/lflsphere/ieee-fraud-detection) | Chronological model comparison that measures how much a random split inflates PR-AUC and reports repeat-fraud entities | This is the closest work to my Level 3 question. I add a card-disjoint split to separate repeat cards from change over time |
| [knsiuss/ieee-fraud-detection](https://github.com/knsiuss/ieee-fraud-detection) | Compares random and time-ordered evaluation | Same starting point for Level 3. I break the gap into two parts and report PR-AUC as the primary metric |

## 5. Evaluation

**Metric.** Fraud is a rare positive class, so the primary metric is **PR-AUC**, which measures how well fraud is ranked at the top and whose random-guessing value equals the fraud rate. I also report **ROC-AUC**, and **precision and recall at the threshold** that reaches precision 0.50 on validation, which describes a review queue where at least half of the flagged transactions are fraud on validation. Accuracy does not fit: a model that never flags fraud would be right on every "Not fraud" row in the table above.

**Splits.** All choices (features, models, hyperparameters, epochs and the threshold) are made on validation. Each final model is evaluated once on test.

**Success.** Level 1 succeeds if its mean validation PR-AUC over seeds 0, 1 and 2 beats Level 0 by more than the standard deviation across those seeds. Level 2 succeeds if fine-tuning improves TabPFN's validation PR-AUC by more than that spread. A negative result still counts if the comparison is fair and I can explain it.

## 6. Plan

| Week | What I will do |
|---|---|
| 11/17 | Data check, Level 0 and this proposal |
| 11/18 – 11/22 | Build the past-only history features. Train the Level 1 MLP and choose its settings on validation. Train the LightGBM reference |
| 11/23 – 11/26 | Run Level 1 with three seeds, evaluate on test once, make the loss figure, and submit the progress report by the latest date, 11/26 |
| 11/27 – 11/30 | Run TabPFN before and after fine-tuning within the 30-minute limit, choose settings on validation, and evaluate on test once |
| 12/1 – 12/3 | Present Levels 0 to 2 in class |
| After 12/3 | Run the three-split Level 3 experiment and write the final report |

**Level 3 question:** how much of a random split's advantage comes from repeat cards, and how much from ignoring change over time? The evidence is PR-AUC from the same model on the random, card-disjoint and time splits, plus the time-split score on seen and unseen cards.

## 7. Progress report (Level 1)

All numbers in this section are printed by `python summarize_results.py` from the files in `results/`. Seeded rows show the mean ± the sample standard deviation over seeds 0, 1 and 2.

### Level 0 diagnosis, asked for in the proposal feedback

`level0_diagnosis.py` refits Level 0 with the same settings. Before any breakdown, it checks that the refit reproduces the saved scores: validation PR-AUC 0.4098 against the saved 0.4100, and test 0.1875 against 0.1868 (`results/level0_diagnosis.json`). lbfgs stops within a tolerance, so the weights differ slightly on my laptop. The weekly and by-group numbers are in the table under (b), in the Level 0 column.

![Level 0 PR-AUC, precision and recall by week](figures/level0_weekly.png)

It's both. Through validation, PR-AUC falls every week, from 0.562 to 0.297, while the fraud rate stays about the same, which looks like drift. Test doesn't keep falling smoothly, though. It drops to 0.121 in week 24 and recovers to 0.361 and 0.399 in weeks 25 and 26. In week 24 the model flags 1,578 rows against roughly 500 in other weeks, and legitimate transactions above the threshold rise from 1.3% on validation to 3.15% on test. So precision falls while recall holds. The model isn't missing more fraud; it's flagging more legitimate transactions. The drop is concentrated in rows with identity data (0.643 to 0.252) and in cards seen in training (0.406 to 0.185). Unseen cards barely change, so this isn't a new-customer problem. I haven't found which features shift in week 24.

### (a) What I built

**Input.** One transaction, encoded with statistics from the training split only:
- **Numeric columns:** 382 numeric columns plus my 6 history features. Each value is transformed with sign(x)·log(1 + |x|), filled with the training median when missing, standardized, and clipped to ±5.
- **Missing indicators:** 328 of them, one per numeric column that has missing values in training.
- **Categorical columns:** all 49, each with its own learned embedding of 2 to 16 numbers per value. Values seen fewer than 20 times in training share one "rare or unseen" row, and a missing value has its own row.

**Network.** The 716 numeric inputs and the 359 embedding numbers are concatenated and pass through two hidden layers (512 and 256 units, ReLU, dropout 0.2) to one output, the log-odds of fraud. The model has 741,904 parameters.

**Training.**
- Binary cross-entropy, AdamW (learning rate 0.001, weight decay 1e-5), batches of 1,024.
- At most 30 epochs, keeping the epoch with the best validation PR-AUC (stopping after 4 epochs without improvement). The kept epochs were 9, 11 and 11 for seeds 0, 1 and 2.
- Each run trained in 56 to 65 seconds on my laptop's CPU (Apple M4).

**History features.** For the card key, and for the card key with the purchaser email domain, each transaction gets three features:
- the number of earlier transactions
- the days since the last one
- the log amount minus the mean log amount of the earlier ones

Only transactions with an earlier timestamp count, and labels are never read. `test_history_features.py` checks this:
- shuffling or removing every later transaction changes no feature of an earlier one
- shuffling the labels changes nothing

**Settings tried on validation.** Seed 0, one setting changed at a time from the first row:

| Run | Changed | Validation PR-AUC | Kept epoch | Seconds | Parameters |
|---|---|---:|---:|---:|---:|
| default | – | 0.544 | 8 | 39 | 367,888 |
| lr_3e-4 | learning rate 0.0003 | 0.535 | 8 | 38 | 367,888 |
| lr_3e-3 | learning rate 0.003 | 0.542 | 6 | 31 | 367,888 |
| hidden_128 | hidden width 128 | 0.537 | 8 | 31 | 205,456 |
| **hidden_512** | **hidden width 512** | **0.548** | 9 | 56 | 741,904 |
| dropout_0 | dropout 0 | 0.545 | 6 | 28 | 367,888 |
| dropout_0.4 | dropout 0.4 | 0.537 | 7 | 36 | 367,888 |
| pos_weight_5 | fraud weighted 5× in the loss | 0.539 | 8 | 37 | 367,888 |
| no_history | without the 6 history features | 0.545 | 7 | 33 | 365,328 |
| no_high_cardinality | without the 16 categorical columns with more than 64 values | 0.505 | 10 | 36 | 252,435 |

Files: `results/level1_mlp_tune_<run>_val.json`. The best run, hidden width 512, is the final setting. All other settings stay at the first row.

### (b) How it compares

| Level | Model | Split | PR-AUC | ROC-AUC | Precision at the threshold | Recall at the threshold |
|---|---|---|---:|---:|---:|---:|
| 0 | Logistic regression | Validation | 0.410 | 0.848 | 0.500 | 0.363 |
| 0 | Logistic regression | Test | 0.187 | 0.832 | 0.296 | 0.367 |
| 1 | Embedding MLP + history features | Validation | 0.542 ± 0.006 | 0.886 ± 0.002 | 0.500 ± 0.000 | 0.553 ± 0.012 |
| 1 | Embedding MLP + history features | Test | 0.458 ± 0.017 | 0.864 ± 0.008 | 0.414 ± 0.010 | 0.507 ± 0.025 |
| Reference | LightGBM on the Level 1 features (not a level) | Validation | 0.622 | 0.926 | 0.500 | 0.612 |
| Reference | LightGBM on the Level 1 features (not a level) | Test | 0.523 | 0.891 | 0.435 | 0.551 |

The reference uses LightGBM's default settings with learning rate 0.05; the number of trees, 497, was chosen by early stopping on validation (`results/reference_lgbm_val.json`, `results/reference_lgbm_test.json`). With these settings LightGBM uses no random sampling, so it is one run. My proposal forecast 0.55 for it on validation (a forecast, not a result).

My proposal forecast a Level 1 validation PR-AUC of 0.50 (a forecast, not a result).

**PR-AUC by group.** Compare each PR-AUC with the group's fraud rate, which is its random-guessing value. The Level 0 numbers come from the refit in `results/level0_diagnosis.json`. The Level 1 numbers come from `by_group` in `results/level1_mlp_seed{0,1,2}_*.json`, and every model uses the threshold chosen on validation.

| Group | Value | Split | Rows | Fraud rate | Level 0 PR-AUC | Level 1 PR-AUC |
|---|---|---|---:|---:|---:|---:|
| week | 17 | Validation | 17,747 | 0.034 | 0.562 | 0.699 ± 0.019 |
| week | 18 | Validation | 19,622 | 0.035 | 0.428 | 0.575 ± 0.006 |
| week | 19 | Validation | 18,630 | 0.035 | 0.377 | 0.503 ± 0.034 |
| week | 20 | Validation | 18,460 | 0.036 | 0.347 | 0.453 ± 0.014 |
| week | 21 | Validation | 14,122 | 0.030 | 0.297 | 0.453 ± 0.024 |
| week | 21 | Test | 6,256 | 0.034 | 0.483 | 0.584 ± 0.018 |
| week | 22 | Test | 20,740 | 0.028 | 0.294 | 0.412 ± 0.030 |
| week | 23 | Test | 20,944 | 0.033 | 0.222 | 0.420 ± 0.017 |
| week | 24 | Test | 20,206 | 0.037 | 0.121 | 0.464 ± 0.004 |
| week | 25 | Test | 17,681 | 0.042 | 0.361 | 0.496 ± 0.017 |
| week | 26 | Test | 2,754 | 0.043 | 0.399 | 0.507 ± 0.049 |
| card seen in training | no | Validation | 1,185 | 0.075 | 0.545 | 0.615 ± 0.056 |
| card seen in training | yes | Validation | 87,396 | 0.034 | 0.406 | 0.540 ± 0.005 |
| card seen in training | no | Test | 1,723 | 0.044 | 0.492 | 0.632 ± 0.060 |
| card seen in training | yes | Test | 86,858 | 0.035 | 0.185 | 0.454 ± 0.016 |
| has identity data | no | Validation | 72,927 | 0.021 | 0.132 | 0.303 ± 0.008 |
| has identity data | yes | Validation | 15,654 | 0.097 | 0.643 | 0.754 ± 0.016 |
| has identity data | no | Test | 69,913 | 0.019 | 0.073 | 0.186 ± 0.018 |
| has identity data | yes | Test | 18,668 | 0.094 | 0.252 | 0.659 ± 0.011 |
| product | C | Validation | 9,125 | 0.126 | 0.697 | 0.767 ± 0.012 |
| product | H | Validation | 2,350 | 0.060 | 0.566 | 0.659 ± 0.047 |
| product | R | Validation | 3,365 | 0.048 | 0.556 | 0.811 ± 0.016 |
| product | S | Validation | 1,450 | 0.074 | 0.172 | 0.604 ± 0.065 |
| product | W | Validation | 72,291 | 0.021 | 0.127 | 0.298 ± 0.010 |
| product | C | Test | 9,388 | 0.135 | 0.613 | 0.659 ± 0.015 |
| product | H | Test | 2,562 | 0.064 | 0.334 | 0.462 ± 0.013 |
| product | R | Test | 4,190 | 0.051 | 0.562 | 0.804 ± 0.023 |
| product | S | Test | 2,973 | 0.048 | 0.052 | 0.565 ± 0.013 |
| product | W | Test | 69,468 | 0.019 | 0.069 | 0.178 ± 0.018 |

![Level 1 loss and validation PR-AUC per epoch, seed 0](figures/level1_mlp_seed0_curves.png)

The figure shows seed 0 (`results/level1_mlp_seed0_val.json`, `config.epoch_log`). The dashed line marks the kept epoch.

Level 1 beats Level 0 by about 0.13 on validation (0.542 against 0.410), more than twenty times the seed spread, and it beats my 0.50 forecast. On test the gap is bigger, 0.458 against 0.187: Level 0 lost more than half of its validation score, and Level 1 lost about 15%. Level 1 is better in every group, and it has no week 24 crash (0.464). The weak spot is rows without identity data, about 80% of test, at 0.186. Validation weeks still decline, from 0.699 to 0.453, but test weeks level off at about the same values, so part of the gap is just that validation's first week is easy. In the figure, validation loss is lowest around epoch 5, but PR-AUC keeps improving until epoch 9. The model becomes overconfident before its ranking stops improving, so its probabilities aren't calibrated even though its PR-AUC is best at epoch 9.

### (c) What works, what does not

| Final setting, validation only | Validation PR-AUC | Results files |
|---|---:|---|
| With the history features (Level 1) | 0.542 ± 0.006 | `level1_mlp_seed{0,1,2}_val.json` |
| Without the history features | 0.553 ± 0.007 | `level1_mlp_ablate_no_history_seed{0,1,2}_val.json` |

This ablation ran after the final setting was fixed and tested, so it changes nothing in Level 1. Test was not run without the history features.

Training on the laptop's GPU (Apple MPS) did not reproduce: two runs with the same seed and settings ended with different validation PR-AUC, because MPS has no deterministic version of the embedding gradient. I discarded those runs, and all Level 1 runs in `results/` use the CPU, where a rerun reproduces the files exactly.

What clearly helped was the embeddings for the 16 high-cardinality columns: removing them dropped PR-AUC from 0.544 to 0.505. Every other setting landed within about 0.01 of the default. Width 512 won by 0.004, which is less than the seed spread (0.006), so it's really a tie that doubled the parameters. The history features didn't help: without them, validation was 0.553 against 0.542 with them. My guess is that Vesta's C and D columns already cover counts and time gaps. I kept the features because the setting was fixed and tested before the ablation. MPS training gave different results with the same seed because of a nondeterministic embedding gradient, so I moved to the CPU, where reruns reproduce exactly and take about a minute.

### (d) What I will change

Level 2 stays TabPFN before and after fine-tuning. The reduced feature set will keep the high-cardinality columns and drop the history features, and the row subsample will come from the most recent training weeks. I'll report Level 2 by week and by identity data, since an average hid Level 0's week 24 problem. Level 3 keeps the same question and uses the Level 1 MLP with three seeds per split. Unseen cards are only about 2% of rows and have a different fraud rate, so I'll report each PR-AUC next to its fraud rate and seed spread. I'll also break the time split down by week, because the drop grows and then levels off.

The Level 3 question stays the same: how much of a random split's advantage comes from repeat cards, and how much from ignoring change over time. I'll run it with the Level 1 MLP, which takes about a minute per run on CPU, so three seeds per split are affordable. Level 1 taught me two things about measuring it:**

* Unseen cards are only about 2% of rows on the time split and have a different fraud rate. I'll report each PR-AUC next to its group's fraud rate and with the spread over seeds, instead of comparing raw numbers.
* The drop over time isn't a single number. It grows over the first few weeks and then levels off, so I'll also break the time-split score down by week.


## Results

| Level | Model | Validation PR-AUC | Test PR-AUC | Results files |
|---|---|---:|---:|---|
| 0 | Logistic regression | 0.410 | 0.187 | `results/level0_logreg_val.json`, `results/level0_logreg_test.json` |
| 1 | Embedding MLP + history features | 0.542 ± 0.006 | 0.458 ± 0.017 | `results/level1_mlp_seed{0,1,2}_val.json`, `results/level1_mlp_seed{0,1,2}_test.json` |
| Reference | LightGBM on the Level 1 features (not a level) | 0.622 | 0.523 | `results/reference_lgbm_val.json`, `results/reference_lgbm_test.json` |

Seeded rows show the mean ± the sample standard deviation over seeds 0, 1 and 2.

## How to run

Use 64-bit Python 3.11. The results here used numpy 1.26.4, pandas 2.1.4 and scikit-learn 1.6.1, and torch 2.15.0 for Level 1. Each results file records the versions and the device it ran on.

```
pip install -r requirements.txt
python download_data.py            # needs a Kaggle API token and accepted competition rules
python data_check.py               # prints the table above, writes samples.md and results/data_check.json
python level0_logreg.py            # writes the two Level 0 results files
python level0_diagnosis.py         # Level 0 by week, card seen or not, identity, product; figures/level0_weekly.png
python test_history_features.py    # checks that history features use only earlier transactions, never labels
python level1_mlp.py --tune        # Level 1 choices on validation (seed 0)
python level1_mlp.py               # Level 1 final setting, seeds 0, 1, 2: validation and test
python level1_mlp.py --ablate      # the final setting without history features, validation only
python reference_lgbm.py           # the LightGBM reference: validation and test
python summarize_results.py        # prints the tables in this README from results/
```

Level 1 trains on the CPU when no CUDA GPU is present, because Apple's MPS GPU gives slightly different results on every run with the same seed. On the CPU, a rerun reproduces the results files exactly.

Level 2 needs a CUDA GPU: TabPFN refuses the CPU for more than 1,000 training rows. I run it on a free Colab T4 with the Level 2 cells of `run_on_colab.ipynb`, in this order:

```
python level2_tabpfn.py --smoke       # code check on tiny samples, saves nothing
python level2_tabpfn.py --time        # times scoring and one fine-tuning epoch, estimates a full run
python level2_tabpfn.py --tune-base   # seed 0, full validation: natural fraud share or 10% fraud in the rows
python level2_tabpfn.py --tune-ft     # seed 0, full validation: the fine-tuning learning rate
python level2_tabpfn.py --seed 0      # final, before and after fine-tuning: validation and test (then 1, 2)
```

TabPFN uses the open v2 weights, which are downloaded from Hugging Face on the first run.

`mustcite.py` and `data/` come from the course template and are left unchanged. This project uses only `save_results` from `mustcite.py`.

## Data source

IEEE-CIS Fraud Detection, Kaggle competition data provided by Vesta: https://www.kaggle.com/competitions/ieee-fraud-detection
