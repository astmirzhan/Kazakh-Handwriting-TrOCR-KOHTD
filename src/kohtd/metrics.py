"""CER, WER and word accuracy, with document-level bootstrap confidence intervals."""

from __future__ import annotations

import string
import unicodedata

import numpy as np
import pandas as pd

from .data import normalize_label


def edit_distance(a, b) -> int:
    """Levenshtein distance between two sequences (strings or lists of words)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def _is_punctuation(ch: str) -> bool:
    return ch in string.punctuation or unicodedata.category(ch).startswith("P")


# The three evaluation settings reported in the paper.
TRANSFORMS = {
    "": lambda s: s,                                                     # case and punctuation counted
    "lower_": str.lower,                                                 # case-insensitive
    "lower_nopunct_": lambda s: "".join(c for c in s.lower() if not _is_punctuation(c)).strip(),
}


def add_error_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-image edit counts for each evaluation setting.

    `df` needs the columns `label` and `pred`. Both are Unicode-normalized first.
    """
    out = df.copy()
    out["pred"] = out["pred"].fillna("").map(normalize_label)
    for prefix, transform in TRANSFORMS.items():
        labels = out["label"].map(transform)
        preds = out["pred"].map(transform)
        out[f"{prefix}char_err"] = [edit_distance(p, t) for p, t in zip(preds, labels)]
        out[f"{prefix}char_n"] = labels.str.len()
        out[f"{prefix}word_err"] = [edit_distance(p.split(), t.split()) for p, t in zip(preds, labels)]
        out[f"{prefix}word_n"] = labels.str.split().str.len()
        out[f"{prefix}exact"] = (preds == labels).astype(int)
    return out


def summarize(df: pd.DataFrame, prefix: str = "") -> dict[str, float]:
    """CER, WER and word accuracy in percent, pooled over all images in `df`."""
    return {
        f"{prefix}cer": 100 * df[f"{prefix}char_err"].sum() / max(df[f"{prefix}char_n"].sum(), 1),
        f"{prefix}wer": 100 * df[f"{prefix}word_err"].sum() / max(df[f"{prefix}word_n"].sum(), 1),
        f"{prefix}word_acc": 100 * df[f"{prefix}exact"].mean(),
    }


def summarize_all(df: pd.DataFrame) -> dict[str, float]:
    result = {}
    for prefix in TRANSFORMS:
        result.update(summarize(df, prefix))
    return {k: round(v, 3) for k, v in result.items()}


def doc_bootstrap_ci(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict[str, list[float]]:
    """95% CIs for CER and WER in every evaluation setting, resampling test documents with replacement."""
    rng = np.random.default_rng(seed)
    docs = df["doc_id"].unique()
    idx = rng.integers(0, len(docs), size=(n_boot, len(docs)))
    result = {}
    for prefix in TRANSFORMS:
        columns = [f"{prefix}char_err", f"{prefix}char_n", f"{prefix}word_err", f"{prefix}word_n"]
        per_doc = df.groupby("doc_id")[columns].sum().reindex(docs).to_numpy(dtype=float)
        sums = per_doc[idx].sum(axis=1)
        result[f"{prefix}cer_ci95"] = np.percentile(100 * sums[:, 0] / sums[:, 1], [2.5, 97.5]).round(2).tolist()
        result[f"{prefix}wer_ci95"] = np.percentile(100 * sums[:, 2] / sums[:, 3], [2.5, 97.5]).round(2).tolist()
    return result


def paired_doc_bootstrap(errors_x: pd.DataFrame, errors_y: pd.DataFrame, n_boot: int = 2000,
                         seed: int = 0) -> dict[str, float | list[float]]:
    """CER(x) - CER(y) in points, with a 95% CI from resampling shared test documents.

    Each input is indexed by doc_id with the columns `char_err` and `char_n`.
    """
    docs = errors_x.index.intersection(errors_y.index)
    x = errors_x.loc[docs, ["char_err", "char_n"]].to_numpy(dtype=float)
    y = errors_y.loc[docs, ["char_err", "char_n"]].to_numpy(dtype=float)
    diff_point = 100 * (x[:, 0].sum() / x[:, 1].sum() - y[:, 0].sum() / y[:, 1].sum())
    idx = np.random.default_rng(seed).integers(0, len(docs), size=(n_boot, len(docs)))
    diffs = 100 * (x[idx, 0].sum(1) / x[idx, 1].sum(1) - y[idx, 0].sum(1) / y[idx, 1].sum(1))
    return {"cer_diff": round(float(diff_point), 3),
            "cer_diff_ci95": np.percentile(diffs, [2.5, 97.5]).round(3).tolist(),
            "share_of_resamples_x_better": round(float((diffs < 0).mean()), 3)}
