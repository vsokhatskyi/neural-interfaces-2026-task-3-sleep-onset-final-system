"""Frozen cross-validation that mimics the sealed seen/unseen evaluation.

Fold k (K = 5):
* unseen test = every recording of the subjects in subject-fold k;
* seen test   = one held-out recording for half of the multi-recording
                subjects outside fold k (their other recordings stay in train);
* train       = everything else.

Score per fold = (mean W-bMAE over seen recs + mean over unseen recs) / 2, the
sealed formula. The assignment is deterministic (seed 2026) and must not
change during the competition: every experiment reports on the same folds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

K = 5
SEED = 2026


def make_folds(recs: pd.DataFrame, k: int = K, seed: int = SEED) -> pd.DataFrame:
    """Return recs with one column per fold: 'train' | 'seen' | 'unseen'."""
    rng = np.random.default_rng(seed)
    subjects = recs.groupby("subject_id").size()
    # Balance folds by number of recordings: greedy assignment, largest first.
    order = subjects.sample(frac=1.0, random_state=seed).sort_values(ascending=False, kind="stable")
    load = np.zeros(k)
    subj_fold = {}
    for s, n in order.items():
        f = int(np.argmin(load))
        subj_fold[s] = f
        load[f] += n
    out = recs.copy()
    out["subj_fold"] = out.subject_id.map(subj_fold)
    multi = subjects[subjects >= 2].index.to_numpy()
    for f in range(k):
        col = np.where(out.subj_fold == f, "unseen", "train").astype(object)
        cand = [s for s in multi if subj_fold[s] != f]
        chosen = rng.choice(cand, size=len(cand) // 2, replace=False)
        for s in chosen:
            idx = out.index[out.subject_id == s].to_numpy()
            col[out.index.get_indexer([rng.choice(idx)])[0]] = "seen"
        out[f"fold{f}"] = col
    return out


def public_split(recs: pd.DataFrame) -> pd.Series:
    """Organisers' warm-up split: 'test' (40 recs, all subjects seen) vs 'train'."""
    return recs["split"]
