"""Tests for the history features: each row may use only strictly earlier transactions, never labels.

    python test_history_features.py

(a) a small hand-made table with known answers, including two transactions at the same time
(b) on the real data: shuffle everything about the rows after a cutoff time (each input column
    permuted among those rows, and the row order shuffled); no feature of an earlier row may change
(c) on the real data: drop the rows after the cutoff; no feature of an earlier row may change
(d) shuffling the labels changes no feature
(e) add_history_features splits the result back onto the right rows of train, val and test
"""
import numpy as np
import pandas as pd

from features import CARD_COLUMNS, HISTORY_COLUMNS, add_history_features, history_features
from fraud import ID, TARGET, TIME, load_data, load_splits, split_times

DAY = 86400
INPUTS = [TIME, "TransactionAmt", "P_emaildomain"] + CARD_COLUMNS


def same(a, b):
    """Bit-identical, with NaN equal to NaN."""
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_toy_table():
    rows = pd.DataFrame({
        ID: [1, 2, 3, 4, 5],
        TIME: [0, DAY, DAY, 3 * DAY, 3 * DAY],  # rows 2 and 3 happen at the same time
        "TransactionAmt": [10.0, 20.0, 40.0, 80.0, 5.0],
        "card1": ["A", "A", "A", "A", "B"],
        "P_emaildomain": ["x.com", "x.com", "y.com", "x.com", "x.com"],
    })
    for column in CARD_COLUMNS[1:]:
        rows[column] = np.nan
    got = history_features(rows)
    nan, log = np.nan, np.log
    expected = {
        # card A: rows 2 and 3 only see row 1; row 4 sees rows 1-3 (geometric mean amount 20)
        "card_n_prev": np.log1p([0, 1, 1, 3, 0]),
        "card_days_since_prev": [nan, np.log1p(1), np.log1p(1), np.log1p(2), nan],
        "card_amt_vs_prev": [nan, log(2), log(4), log(80 / 20), nan],
        # card A with x.com is rows 1, 2, 4; card A with y.com is row 3 alone
        "card_email_n_prev": np.log1p([0, 1, 0, 2, 0]),
        "card_email_days_since_prev": [nan, np.log1p(1), nan, np.log1p(2), nan],
        "card_email_amt_vs_prev": [nan, log(2), nan, log(80) - (log(10) + log(20)) / 2, nan],
    }
    for column, values in expected.items():
        np.testing.assert_allclose(got[column].to_numpy(), np.asarray(values, dtype=np.float32),
                                   rtol=1e-6, equal_nan=True, err_msg=column)
    print("(a) toy table: ok")


def test_future_rows_do_not_matter(data, full):
    rng = np.random.default_rng(0)
    val_start, test_start = split_times(data[TIME].to_numpy())
    cutoffs = [val_start, test_start] + list(rng.choice(data[TIME].to_numpy(), 2, replace=False))
    for cutoff in cutoffs:
        past = data.index[data[TIME] < cutoff]
        future = data.index[data[TIME] >= cutoff]

        # (b) scramble the future: every input column permuted on its own among the future rows,
        # then the order of all rows shuffled. Future times stay >= cutoff, so they stay in the future.
        scrambled = data.copy()
        for column in INPUTS:
            scrambled.loc[future, column] = scrambled.loc[future, column].to_numpy()[rng.permutation(len(future))]
        scrambled = scrambled.sample(frac=1, random_state=int(cutoff) % 2**31)
        same(history_features(scrambled).loc[past], full.loc[past])

        # (c) remove the future entirely
        same(history_features(data.loc[past]), full.loc[past])
        print(f"(b)+(c) cutoff at day {cutoff / DAY:.1f}: {len(past):,} earlier rows unchanged "
              f"after scrambling and after dropping {len(future):,} later rows")


def test_labels_are_not_used(data, full):
    shuffled = data.copy()
    shuffled[TARGET] = np.random.default_rng(1).permutation(shuffled[TARGET].to_numpy())
    same(history_features(shuffled), full)
    print("(d) shuffled labels: ok")


def test_split_alignment(full):
    train, val, test = add_history_features(*load_splits())
    joined = pd.concat([train, val, test], ignore_index=True)[HISTORY_COLUMNS]
    same(joined, full.reset_index(drop=True))
    print("(e) add_history_features keeps every row aligned: ok")


if __name__ == "__main__":
    test_toy_table()
    data = load_data()[[ID, TARGET] + INPUTS]  # time-ordered, the same rows as the three splits
    assert (data["TransactionAmt"] > 0).all(), "amounts must be positive to take their log"
    full = history_features(data)
    test_future_rows_do_not_matter(data, full)
    test_labels_are_not_used(data, full)
    test_split_alignment(full)
    print("all history feature tests passed")
