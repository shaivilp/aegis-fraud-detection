"""Features shared by Levels 1-3: the approximate card key, past-only history features, and the
encoder that turns a split into model inputs.

Rules (AGENTS.md):
- History features use only transactions strictly earlier than the current one, and never labels.
- The encoder learns its medians, means, scales and vocabularies on the training split only.
"""
import numpy as np
import pandas as pd

from fraud import CATEGORICAL, ID, NOT_FEATURES, TARGET, TIME, evaluate_groups

SECONDS_PER_DAY = 86400
DAYS_PER_WEEK = 7
CARD_COLUMNS = [f"card{i}" for i in range(1, 7)]

# The two entities whose history is described: the same approximate card, and the same card
# used with the same purchaser email provider (the data has the email domain, not the address).
ENTITIES = {"card": [], "card_email": ["P_emaildomain"]}
HISTORY_COLUMNS = [f"{entity}_{name}" for entity in ENTITIES
                   for name in ("n_prev", "days_since_prev", "amt_vs_prev")]


def card_key(df):
    """All six card columns joined into one string: an approximate id for a card."""
    key = df[CARD_COLUMNS[0]].astype(object).fillna("na").astype(str)
    for column in CARD_COLUMNS[1:]:
        key = key + "|" + df[column].astype(object).fillna("na").astype(str)
    return key


def week(df):
    """Week number counted from Kaggle's reference point: floor(TransactionDT / 7 days)."""
    return (df[TIME] // (DAYS_PER_WEEK * SECONDS_PER_DAY)).to_numpy()


def by_group(df, score, threshold, seen_cards):
    """Metrics past the average, the same for every level: by week, by card key seen or not seen in
    training (seen_cards = set(card_key(train))), by whether identity data exists, and by product."""
    y = df[TARGET].to_numpy()
    return {
        "week": evaluate_groups(y, score, threshold, week(df)),
        "card_seen_in_train": evaluate_groups(y, score, threshold, card_key(df).isin(seen_cards).to_numpy()),
        "has_identity": evaluate_groups(y, score, threshold, df["has_identity"].to_numpy()),
        "product": evaluate_groups(y, score, threshold, df["ProductCD"].astype(str).to_numpy()),
    }


def history_features(df):
    """Six history features for every row of df, using only rows with an earlier TransactionDT.

    Rows with the same timestamp do not see each other. Labels are not read. The result has the
    same index as df, so it does not matter in which order the rows of df come.
    """
    original_index = df.index
    # Work in one fixed order (time, then id), so floating-point sums never depend on the input order
    df = df.sort_values([TIME, ID])
    out = pd.DataFrame(index=df.index)
    log_amount = np.log(df["TransactionAmt"].astype(np.float64))
    card = card_key(df)
    for entity, extra_columns in ENTITIES.items():
        key = card
        for column in extra_columns:
            key = key + "|" + df[column].astype(object).fillna("na").astype(str)

        # One row per (entity, timestamp): how many transactions, and the sum of their log amounts.
        # Summing within a timestamp first is what keeps same-time rows out of each other's past.
        at_time = (pd.DataFrame({"key": key.to_numpy(), "time": df[TIME].to_numpy(),
                                 "log_amount": log_amount.to_numpy()})
                   .groupby(["key", "time"], sort=True)["log_amount"].agg(["size", "sum"])
                   .reset_index())
        by_key = at_time.groupby("key", sort=False)
        # Totals over all strictly earlier timestamps of the same entity
        n_before = by_key["size"].cumsum() - at_time["size"]
        sum_before = by_key["sum"].cumsum() - at_time["sum"]
        previous_time = by_key["time"].shift(1)  # the last earlier timestamp, NaN if none

        at_time[f"{entity}_n_prev"] = np.log1p(n_before)
        at_time[f"{entity}_days_since_prev"] = np.log1p((at_time["time"] - previous_time) / SECONDS_PER_DAY)
        at_time["mean_before"] = sum_before / n_before.where(n_before > 0)  # NaN with no history

        rows = pd.DataFrame({"key": key.to_numpy(), "time": df[TIME].to_numpy()}, index=df.index)
        rows = rows.merge(at_time, on=["key", "time"], how="left").set_axis(df.index)
        out[f"{entity}_n_prev"] = rows[f"{entity}_n_prev"].astype(np.float32)
        out[f"{entity}_days_since_prev"] = rows[f"{entity}_days_since_prev"].astype(np.float32)
        out[f"{entity}_amt_vs_prev"] = (log_amount - rows["mean_before"]).astype(np.float32)
    return out.loc[original_index, HISTORY_COLUMNS]


def add_history_features(train, val, test):
    """Return copies of the three splits with the history columns added.

    The splits are joined in time order, so a validation row's history includes earlier training
    and validation rows, as it would when a deployed model scores a new transaction. Nothing is
    fitted here and no label is read, so this does not learn from validation or test.
    """
    parts = [train, val, test]
    joined = pd.concat([df[[ID, TIME, "TransactionAmt", "P_emaildomain"] + CARD_COLUMNS] for df in parts],
                       ignore_index=True)
    history = history_features(joined)
    result, start = [], 0
    for df in parts:
        part = history.iloc[start:start + len(df)].reset_index(drop=True)
        result.append(pd.concat([df.reset_index(drop=True), part], axis=1))
        start += len(df)
    return tuple(result)


class TabularEncoder:
    """Turns a DataFrame into (numeric matrix, categorical index matrix) for the neural network.

    Fitted on the training split only:
    - numeric columns: x -> sign(x) * log(1 + |x|), which tames very large values; then the training
      median fills missing values, the training mean and standard deviation standardize, and the
      result is clipped to [-5, 5]. A 0/1 indicator per column says whether the value was missing.
    - categorical columns: each value seen at least min_count times in training gets its own index.
      Index 0 is "rare or unseen in training", index 1 is "missing".
    """

    def __init__(self, min_count=20, drop_categorical=()):
        self.min_count = min_count
        self.drop_categorical = set(drop_categorical)

    def fit(self, train, extra_numeric=()):
        self.categorical = [c for c in train.columns if c in CATEGORICAL and c not in self.drop_categorical]
        self.numeric = [c for c in train.columns
                        if c not in NOT_FEATURES and c not in CATEGORICAL and c not in HISTORY_COLUMNS]
        self.numeric += list(extra_numeric)
        x = self._signed_log(train[self.numeric])
        self.median = x.median()
        filled = x.fillna(self.median)
        self.mean = filled.mean()
        self.std = filled.std().replace(0, 1)  # a constant column stays 0 after scaling
        # Indicators only for columns that have missing values in the training split
        self.indicator_columns = [c for c in self.numeric if train[c].isna().any()]
        self.vocabulary = {}
        for c in self.categorical:
            # value_counts on the training split: pandas' category list also holds values that only
            # occur in validation or test, and those must not get an index
            counts = train[c].value_counts()
            kept = counts[counts >= self.min_count].index
            self.vocabulary[c] = {value: i + 2 for i, value in enumerate(kept)}
        return self

    @staticmethod
    def _signed_log(x):
        return np.sign(x) * np.log1p(np.abs(x))

    def cardinalities(self):
        """Number of embedding rows per categorical column: the kept values, plus rare and missing."""
        return [len(self.vocabulary[c]) + 2 for c in self.categorical]

    def transform(self, df):
        x = (self._signed_log(df[self.numeric]).fillna(self.median) - self.mean) / self.std
        x = x.clip(-5, 5).to_numpy(np.float32)
        missing = df[self.indicator_columns].isna().to_numpy(np.float32)
        codes = np.empty((len(df), len(self.categorical)), dtype=np.int64)
        for j, c in enumerate(self.categorical):
            mapped = df[c].astype(object).map(self.vocabulary[c])  # unseen values become NaN here
            mapped = mapped.fillna(0)  # rare or unseen
            mapped[df[c].isna().to_numpy()] = 1  # missing
            codes[:, j] = mapped.to_numpy(np.int64)
        return np.hstack([x, missing]), codes
