"""Letter-level error analysis, seen/unseen comparison and summaries across seeds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data import is_cyrillic
from .metrics import _is_punctuation, paired_doc_bootstrap, summarize

# The nine letters of the Kazakh alphabet that do not exist in Russian (lowercase).
KAZAKH_SPECIFIC = set("әғқңөұүһі")


def is_letter(ch: str) -> bool:
    return ch.isalpha() and is_cyrillic(ch)


# --------------------------------------------------------------------------------------
# Alignment
# --------------------------------------------------------------------------------------

def align(reference: str, hypothesis: str) -> tuple[list[str], list[str]]:
    """Minimum-edit-distance alignment.

    Returns one operation per reference character ("M" match, "S" substitution, "D" deletion)
    and the list of hypothesis characters that were inserted.
    """
    ops, _, inserted = align_with_chars(reference, hypothesis)
    return ops, inserted


def align_with_chars(reference: str, hypothesis: str) -> tuple[list[str], list[str], list[str]]:
    """Like `align`, and also the hypothesis character aligned to each reference character
    ("" for a deletion)."""
    n, m = len(reference), len(hypothesis)
    dist = np.zeros((n + 1, m + 1), dtype=np.int32)
    dist[:, 0] = np.arange(n + 1)
    dist[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = reference[i - 1] != hypothesis[j - 1]
            dist[i, j] = min(dist[i - 1, j - 1] + cost, dist[i - 1, j] + 1, dist[i, j - 1] + 1)

    ops, aligned, inserted = [""] * n, [""] * n, []
    i, j = n, m
    while i > 0 or j > 0:
        # Prefer the diagonal (match/substitution), then deletion, then insertion.
        if i > 0 and j > 0 and dist[i, j] == dist[i - 1, j - 1] + (reference[i - 1] != hypothesis[j - 1]):
            ops[i - 1] = "M" if reference[i - 1] == hypothesis[j - 1] else "S"
            aligned[i - 1] = hypothesis[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and dist[i, j] == dist[i - 1, j] + 1:
            ops[i - 1] = "D"
            i -= 1
        else:
            inserted.append(hypothesis[j - 1])
            j -= 1
    return ops, aligned, inserted[::-1]


# --------------------------------------------------------------------------------------
# Letter occurrences
# --------------------------------------------------------------------------------------

def letter_occurrences(pred_df: pd.DataFrame, train_labels: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """One row per Cyrillic letter in the (lowercased) test labels, and insertion counts per letter.

    Columns: doc_id, letter, op, error (substituted or deleted), kazakh, log_train_freq,
    rel_position (0 = first character, 1 = last), label_letters, seen.
    """
    train_freq = pd.Series(list("".join(train_labels).lower())).value_counts()
    rows, insertions = [], []
    for label, pred, doc_id, seen in zip(pred_df["label"], pred_df["pred"].fillna(""), pred_df["doc_id"],
                                         pred_df["seen_in_train"]):
        reference, hypothesis = label.lower(), pred.lower()
        ops, inserted = align(reference, hypothesis)
        insertions += [ch for ch in inserted if is_letter(ch)]
        n_letters = sum(map(is_letter, reference))
        for i, (ch, op) in enumerate(zip(reference, ops)):
            if not is_letter(ch):
                continue
            rows.append({
                "doc_id": doc_id, "letter": ch, "op": op, "error": int(op in "SD"),
                "kazakh": int(ch in KAZAKH_SPECIFIC),
                # +1 keeps letters that never occur in the training labels finite.
                "log_train_freq": float(np.log(train_freq.get(ch, 0) + 1)),
                "rel_position": i / max(len(reference) - 1, 1),
                "label_letters": n_letters, "seen": int(seen),
            })
    return pd.DataFrame(rows), pd.Series(insertions, dtype=str).value_counts()


def per_letter_table(occ: pd.DataFrame, insertions: pd.Series) -> pd.DataFrame:
    table = occ.groupby("letter").agg(
        n=("error", "size"), substitutions=("op", lambda s: int((s == "S").sum())),
        deletions=("op", lambda s: int((s == "D").sum())), kazakh=("kazakh", "first"),
    )
    table["insertions"] = insertions.reindex(table.index).fillna(0).astype(int)
    table["error_rate"] = 100 * (table["substitutions"] + table["deletions"]) / table["n"]
    table["error_rate_with_ins"] = 100 * (table["substitutions"] + table["deletions"] + table["insertions"]) / table["n"]
    return table.sort_values("n", ascending=False).round(3)


def group_averages(occ: pd.DataFrame, min_count: int, n_boot: int, seed: int = 0) -> dict:
    """Micro- and macro-average error rates of Kazakh-specific vs shared letters, with bootstrap CIs.

    Only letters with at least `min_count` test occurrences enter the averages.
    """
    counts = occ["letter"].value_counts()
    letters = sorted(counts[counts >= min_count].index)
    kept = occ[occ["letter"].isin(letters)]
    docs = sorted(kept["doc_id"].unique())

    # Document x letter matrices of occurrences and errors.
    n_mat = kept.pivot_table(index="doc_id", columns="letter", values="error", aggfunc="size", fill_value=0)
    e_mat = kept.pivot_table(index="doc_id", columns="letter", values="error", aggfunc="sum", fill_value=0)
    n_mat, e_mat = n_mat.reindex(index=docs, columns=letters, fill_value=0), e_mat.reindex(index=docs, columns=letters, fill_value=0)
    is_kazakh = np.array([letter in KAZAKH_SPECIFIC for letter in letters])

    def stats(n: np.ndarray, e: np.ndarray) -> dict:
        out = {}
        for name, mask in (("kazakh", is_kazakh), ("shared", ~is_kazakh)):
            n_g, e_g = n[..., mask], e[..., mask]
            out[f"{name}_micro"] = 100 * e_g.sum(-1) / n_g.sum(-1)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"{name}_macro"] = 100 * np.nanmean(e_g / n_g, axis=-1)
        return out

    n_arr, e_arr = n_mat.to_numpy(), e_mat.to_numpy()
    point = stats(n_arr.sum(0), e_arr.sum(0))
    idx = np.random.default_rng(seed).integers(0, len(docs), size=(n_boot, len(docs)))
    boot = stats(n_arr[idx].sum(1), e_arr[idx].sum(1))

    result = {
        "min_count": min_count,
        "letters_total": int(occ["letter"].nunique()),
        "letter_occurrences_total": int(len(occ)),
        "letters_kept": {"kazakh": int(is_kazakh.sum()), "shared": int((~is_kazakh).sum())},
        "letter_occurrences_kept": int(len(kept)),
        "letters_excluded": {letter: int(c) for letter, c in counts[counts < min_count].items()},
        "letter_occurrences_excluded": int(counts[counts < min_count].sum()),
    }
    for key, value in point.items():
        result[key] = round(float(value), 3)
        result[f"{key}_ci95"] = np.nanpercentile(boot[key], [2.5, 97.5]).round(3).tolist()
    return result


def icc_anova(df: pd.DataFrame, outcome: str, cluster: str) -> dict:
    """Intraclass correlation of a 0/1 outcome within clusters (one-way ANOVA estimator) and the
    design effect 1 + (mean cluster size - 1) * ICC (reviewer E, Section 6.5)."""
    y = df[outcome].astype(float)
    groups = df.groupby(cluster)[outcome]
    sizes, means = groups.size().to_numpy(dtype=float), groups.mean().to_numpy(dtype=float)
    k, n = len(sizes), float(sizes.sum())
    if k < 2 or n <= k:
        return {"documents": int(k), "icc": None, "design_effect": None}
    ms_between = float((sizes * (means - y.mean()) ** 2).sum() / (k - 1))
    ms_within = float(((y - df[cluster].map(groups.mean())) ** 2).sum() / (n - k))
    m0 = (n - (sizes ** 2).sum() / n) / (k - 1)
    denominator = ms_between + (m0 - 1) * ms_within
    icc = (ms_between - ms_within) / denominator if denominator > 0 else 0.0
    return {"documents": int(k), "mean_cluster_size": round(n / k, 2), "icc": round(icc, 4),
            "design_effect": round(1 + (n / k - 1) * icc, 3)}


def clustered_logit(df: pd.DataFrame, outcome: str, predictors: list[str], cluster: str) -> pd.DataFrame:
    """Logistic regression with document-clustered standard errors; returns odds ratios.

    Predictors without variation (for example "seen" when every test label occurs in training)
    cannot be estimated; they are left out and listed in `table.attrs["dropped"]`.
    `se_ratio` is the clustered standard error divided by the ordinary one: how much the
    clustering widens each interval.
    """
    usable = [p for p in predictors if df[p].nunique() > 1]
    X = sm.add_constant(df[usable].astype(float), has_constant="add")
    groups = pd.factorize(df[cluster])[0]
    model = sm.GLM(df[outcome].astype(float), X, family=sm.families.Binomial())
    fit = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
    naive = model.fit()
    ci = fit.conf_int()
    table = pd.DataFrame({
        "odds_ratio": np.exp(fit.params), "ci_low": np.exp(ci[0]), "ci_high": np.exp(ci[1]), "p": fit.pvalues,
        "se_ratio": fit.bse / naive.bse,
    }).drop(index="const")
    table.attrs["n"] = int(fit.nobs)
    table.attrs["documents"] = int(df[cluster].nunique())
    table.attrs["dropped"] = [p for p in predictors if p not in usable]
    return table.round(4)


# --------------------------------------------------------------------------------------
# Seen vs unseen labels
# --------------------------------------------------------------------------------------

LENGTH_BINS = [0, 3, 6, 9, 10_000]
LENGTH_NAMES = ["1-3", "4-6", "7-9", "10+"]


def seen_unseen_by_length(pred_df: pd.DataFrame) -> pd.DataFrame:
    df = pred_df.copy()
    df["length_group"] = pd.cut(df["label"].str.len(), LENGTH_BINS, labels=LENGTH_NAMES)
    rows = []
    for (group, seen), part in df.groupby(["length_group", "seen_in_train"], observed=True):
        rows.append({"length_group": group, "seen": bool(seen), "images": len(part), "cer": summarize(part)["cer"]})
    return pd.DataFrame(rows).round(3)


def _has_punctuation(label: str) -> bool:
    return any(map(_is_punctuation, label))


def matched_seen_unseen(pred_df: pd.DataFrame, n_boot: int, max_length: int = 15, seed: int = 0) -> dict:
    """Seen vs unseen CER after matching on label length and punctuation (reviewer E, minor 5).

    Labels are put in cells by length (lengths above `max_length` share one cell) and by whether
    they contain punctuation. Only cells with both seen and unseen labels are kept. The seen CER of
    each cell is then weighted by the unseen labels' characters in that cell, so both numbers
    describe the same mix of lengths and punctuation. The CI resamples test documents.
    """
    df = pd.DataFrame({
        "doc_id": pred_df["doc_id"],
        "cell": pred_df["label"].str.len().clip(upper=max_length).astype(str) + "|"
                + pred_df["label"].map(_has_punctuation).astype(int).astype(str),
        "seen": pred_df["seen_in_train"].astype(bool),
        "err": pred_df["char_err"].astype(float), "n": pred_df["char_n"].astype(float),
    })
    both = df.groupby("cell")["seen"].nunique()
    df = df[df["cell"].isin(both[both == 2].index)]
    if df.empty:
        return {"matched_cells": 0}

    docs, cells = sorted(df["doc_id"].unique()), sorted(df["cell"].unique())
    # docs x (cells * 4): errors and characters of unseen and seen labels per cell.
    table = df.pivot_table(index="doc_id", columns=["seen", "cell"], values=["err", "n"], aggfunc="sum",
                           fill_value=0)
    def block(value: str, seen: bool) -> np.ndarray:
        return table[value][seen].reindex(index=docs, columns=cells, fill_value=0).to_numpy()
    blocks = np.concatenate([block("err", False), block("n", False), block("err", True), block("n", True)], axis=1)

    def estimate(totals: np.ndarray) -> tuple[float, float]:
        err_u, n_u, err_s, n_s = np.split(totals, 4, axis=-1)
        keep = (n_u > 0) & (n_s > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            unseen = 100 * np.where(keep, err_u, 0).sum(-1) / np.where(keep, n_u, 0).sum(-1)
            weights = np.where(keep, n_u, 0) / np.where(keep, n_u, 0).sum(-1, keepdims=True)
            seen = 100 * np.nansum(weights * np.where(keep, err_s / n_s, 0), axis=-1)
        return unseen, seen

    unseen, seen = estimate(blocks.sum(0))
    counts = np.zeros((n_boot, len(docs)))
    for row, idx in enumerate(np.random.default_rng(seed).integers(0, len(docs), size=(n_boot, len(docs)))):
        counts[row] = np.bincount(idx, minlength=len(docs))
    boot_unseen, boot_seen = estimate(counts @ blocks)
    return {
        "matched_cells": len(cells),
        "matched_images_seen": int(df["seen"].sum()), "matched_images_unseen": int((~df["seen"]).sum()),
        "cer_unseen_matched": round(float(unseen), 3), "cer_seen_matched": round(float(seen), 3),
        "difference": round(float(unseen - seen), 3),
        "difference_ci95": np.nanpercentile(boot_unseen - boot_seen, [2.5, 97.5]).round(3).tolist(),
    }


def punctuation_breakdown(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Errors per punctuation mark (reviewer E, minor 4).

    Per mark: occurrences in the test labels, substitutions, deletions, insertions of the mark in
    predictions, the most frequent substitute, the number of labels containing the mark, their word
    accuracy, and how many of the wrong ones are wrong only in punctuation.
    """
    def strip(text: str) -> str:
        return "".join(ch for ch in text if not _is_punctuation(ch))

    stats: dict[str, dict] = {}
    def entry(mark: str) -> dict:
        return stats.setdefault(mark, {"occurrences": 0, "substitutions": 0, "deletions": 0, "insertions": 0,
                                       "substitutes": {}, "labels": 0, "labels_correct": 0,
                                       "labels_wrong_only_in_punctuation": 0})

    for label, pred in zip(pred_df["label"], pred_df["pred"].fillna("")):
        ops, aligned, inserted = align_with_chars(label, pred)
        for ch, op, hyp in zip(label, ops, aligned):
            if _is_punctuation(ch):
                e = entry(ch)
                e["occurrences"] += 1
                if op == "S":
                    e["substitutions"] += 1
                    e["substitutes"][hyp] = e["substitutes"].get(hyp, 0) + 1
                elif op == "D":
                    e["deletions"] += 1
        for ch in inserted:
            if _is_punctuation(ch):
                entry(ch)["insertions"] += 1
        correct, only_punct = label == pred, label != pred and strip(label) == strip(pred)
        for mark in set(filter(_is_punctuation, label)):
            e = entry(mark)
            e["labels"] += 1
            e["labels_correct"] += int(correct)
            e["labels_wrong_only_in_punctuation"] += int(only_punct)

    rows = []
    for mark, e in stats.items():
        substitutes = sorted(e.pop("substitutes").items(), key=lambda kv: -kv[1])
        rows.append({
            "mark": mark, **e,
            "error_rate": round(100 * (e["substitutions"] + e["deletions"]) / e["occurrences"], 2)
            if e["occurrences"] else None,
            "label_word_acc": round(100 * e["labels_correct"] / e["labels"], 2) if e["labels"] else None,
            "most_common_substitute": f"{substitutes[0][0]!r} ({substitutes[0][1]})" if substitutes else "",
        })
    columns = ["mark", "occurrences", "substitutions", "deletions", "insertions", "error_rate",
               "most_common_substitute", "labels", "labels_correct", "label_word_acc",
               "labels_wrong_only_in_punctuation"]
    return pd.DataFrame(rows, columns=columns).sort_values("occurrences", ascending=False, ignore_index=True)


def added_token_coverage(train_labels: list[str], test_labels: list[str], rare_below: int = 5) -> tuple[pd.DataFrame, dict]:
    """The non-ASCII characters added as tokens in variants B and C, and how often each occurs in
    the training and test labels (reviewer E, Section 4.2).

    Uses the same rule as `trocr.build_model`: every character above U+007F in the training labels.
    """
    train_counts = pd.Series(list("".join(train_labels))).value_counts()
    test_counts = pd.Series(list("".join(test_labels))).value_counts()
    added = sorted(ch for ch in train_counts.index if ord(ch) > 127)
    table = pd.DataFrame({
        "char": added,
        "codepoint": [f"U+{ord(ch):04X}" for ch in added],
        "train_count": [int(train_counts[ch]) for ch in added],
        "test_count": [int(test_counts.get(ch, 0)) for ch in added],
    }).sort_values("train_count", ignore_index=True)
    test_only = sorted(ch for ch in test_counts.index if ord(ch) > 127 and ch not in train_counts.index)
    summary = {
        "tokens_added": len(added),
        "added_tokens_in_test": int((table["test_count"] > 0).sum()),
        "added_tokens_not_in_test": int((table["test_count"] == 0).sum()),
        "test_occurrences_of_added_tokens": int(table["test_count"].sum()),
        f"added_tokens_with_fewer_than_{rare_below}_train_occurrences": table.loc[
            table["train_count"] < rare_below, "char"].tolist(),
        "non_ascii_chars_in_test_but_not_train": test_only,
    }
    return table, summary


def word_regression(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Exact word recognition vs. seen label, label length and punctuation (Sections 6.2, 6.6)."""
    df = pd.DataFrame({
        "doc_id": pred_df["doc_id"],
        "misrecognized": 1 - pred_df["exact"].astype(int),
        "seen": pred_df["seen_in_train"].astype(int),
        "label_length": pred_df["label"].str.len(),
        "has_punctuation": pred_df["label"].map(_has_punctuation).astype(int),
    })
    return clustered_logit(df, "misrecognized", ["seen", "label_length", "has_punctuation"], "doc_id")


# --------------------------------------------------------------------------------------
# One run and all runs
# --------------------------------------------------------------------------------------

def analyze_run(run_dir: Path, train_labels: list[str], min_count: int, n_boot: int) -> dict:
    """Write the letter-level and seen/unseen analysis of one run to run_dir/analysis/."""
    pred_df = pd.read_csv(run_dir / "test_predictions.csv", dtype={"label": str, "pred": str, "doc_id": str},
                          keep_default_na=False)
    pred_df["seen_in_train"] = pred_df["seen_in_train"].astype(str) == "True"
    out = run_dir / "analysis"
    out.mkdir(exist_ok=True)

    occ, insertions = letter_occurrences(pred_df, train_labels)
    per_letter_table(occ, insertions).to_csv(out / "per_letter.csv")
    groups = group_averages(occ, min_count, n_boot)
    letter_reg = clustered_logit(occ, "error", ["kazakh", "log_train_freq", "rel_position", "label_letters", "seen"],
                                 "doc_id")
    letter_reg.to_csv(out / "letter_regression.csv")
    seen_unseen_by_length(pred_df).to_csv(out / "seen_unseen_by_length.csv", index=False)
    word_reg = word_regression(pred_df)
    word_reg.to_csv(out / "word_regression.csv")
    punctuation_breakdown(pred_df).to_csv(out / "punctuation.csv", index=False)

    def odds_ratio(table: pd.DataFrame, name: str) -> list[float] | None:
        return table.loc[name, ["odds_ratio", "ci_low", "ci_high"]].tolist() if name in table.index else None

    summary = {**groups,
               "letter_regression_n": letter_reg.attrs["n"],
               "letter_regression_documents": letter_reg.attrs["documents"],
               "letter_regression_dropped": letter_reg.attrs["dropped"],
               "letter_error_clustering": icc_anova(occ, "error", "doc_id"),
               "kazakh_odds_ratio": odds_ratio(letter_reg, "kazakh"),
               "word_regression_documents": word_reg.attrs["documents"],
               "punctuation_odds_ratio": odds_ratio(word_reg, "has_punctuation"),
               "seen_odds_ratio": odds_ratio(word_reg, "seen"),
               "seen_unseen_matched": matched_seen_unseen(pred_df, n_boot)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def results_table(runs_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All runs, and mean ± std per model over seeds."""
    runs = pd.DataFrame([json.loads(p.read_text()) for p in sorted(runs_dir.glob("*/metrics.json"))])
    if {"train_minutes", "epochs_run"} <= set(runs.columns):
        runs["minutes_per_epoch"] = (runs["train_minutes"] / runs["epochs_run"]).round(2)
    columns = [c for c in ["cer", "wer", "word_acc", "lower_cer", "lower_wer", "lower_nopunct_cer",
                           "lower_nopunct_wer", "cer_seen", "cer_unseen", "best_epoch", "epochs_run",
                           "minutes_per_epoch", "train_minutes", "parameters_m"]
               if c in runs.columns]
    if "gpu" in runs.columns and runs["gpu"].nunique() > 1:
        # Time is not comparable across GPU types; it is reported per GPU in timing_by_gpu.csv.
        columns = [c for c in columns if c not in ("minutes_per_epoch", "train_minutes")]
    summary = runs.groupby("model")[columns].agg(["mean", "std"]).round(2)
    summary[("seeds", "n")] = runs.groupby("model").size()
    return runs, summary


def hardware_check(runs: pd.DataFrame) -> dict:
    """GPU, precision and split of every run (reviewer E, minor 1).

    Runs may come from two GPU types (for example Kaggle T4 and RunPod A6000). Accuracy is then still
    comparable if every run used the same precision and the same split, and if the three tokenizer
    variants of each seed ran on the same GPU, so that A, B and C are compared on one machine.
    Training time is compared only within one GPU type (see timing_by_gpu).
    """
    def distinct(column: str) -> list:
        return sorted(runs[column].dropna().astype(str).unique()) if column in runs.columns else []

    gpus = distinct("gpu")
    trocr_runs = runs[runs["model"].str.startswith("trocr")] if "model" in runs.columns else runs.iloc[:0]
    seeds_split_over_gpus = sorted(
        int(seed) for seed, group in trocr_runs.groupby("seed") if group["gpu"].nunique() > 1
    ) if "gpu" in trocr_runs.columns else []
    runs_per_gpu = {
        gpu: sorted(f"{model}/seed{seed}" for model, seed in zip(group["model"], group["seed"]))
        for gpu, group in runs.groupby("gpu")
    } if "gpu" in runs.columns else {}
    return {
        "gpu_types": gpus,
        "same_gpu_for_all_runs": len(gpus) == 1,
        "runs_per_gpu": runs_per_gpu,
        "precisions": distinct("precision"),
        "same_precision_for_all_trocr_runs": len(distinct("precision")) <= 1,
        "split_fingerprints": distinct("split_fingerprint"),
        "same_split_for_all_runs": len(distinct("split_fingerprint")) <= 1,
        "trocr_seeds_with_variants_on_different_gpus": seeds_split_over_gpus,
        "gpu_hours_total": round(float(runs.get("train_minutes", pd.Series(dtype=float)).sum()) / 60, 2),
    }


def timing_by_gpu(runs: pd.DataFrame) -> pd.DataFrame:
    """Training time per model, separately for each GPU type: minutes per epoch are only
    comparable between runs on the same GPU."""
    columns = [c for c in ["minutes_per_epoch", "train_minutes", "eval_minutes", "epochs_run"] if c in runs.columns]
    if "gpu" not in runs.columns or not columns:
        return pd.DataFrame()
    table = runs.groupby(["gpu", "model"])[columns].agg(["mean", "std"]).round(2)
    table[("runs", "n")] = runs.groupby(["gpu", "model"]).size()
    return table


def pooled_doc_errors(runs_dir: Path, model: str) -> pd.DataFrame:
    """Character and word errors and lengths per test document, summed over all seeds of a model."""
    frames = []
    for metrics_file in sorted(runs_dir.glob("*/metrics.json")):
        if json.loads(metrics_file.read_text())["model"] == model:
            frames.append(pd.read_csv(metrics_file.parent / "test_predictions.csv", dtype={"doc_id": str}))
    return pd.concat(frames).groupby("doc_id")[["char_err", "char_n", "word_err", "word_n"]].sum()


def aggregate_ci(runs_dir: Path, n_boot: int, seed: int = 0) -> dict:
    """CER and WER of each model pooled over its seeds, with a document-level bootstrap 95% CI
    (reviewer E, minor 3)."""
    models = sorted({json.loads(p.read_text())["model"] for p in runs_dir.glob("*/metrics.json")})
    result = {}
    for model in models:
        per_doc = pooled_doc_errors(runs_dir, model).to_numpy(dtype=float)
        idx = np.random.default_rng(seed).integers(0, len(per_doc), size=(n_boot, len(per_doc)))
        sums = per_doc[idx].sum(axis=1)
        total = per_doc.sum(axis=0)
        result[model] = {
            "documents": len(per_doc),
            "cer": round(100 * total[0] / total[1], 3),
            "cer_ci95": np.percentile(100 * sums[:, 0] / sums[:, 1], [2.5, 97.5]).round(3).tolist(),
            "wer": round(100 * total[2] / total[3], 3),
            "wer_ci95": np.percentile(100 * sums[:, 2] / sums[:, 3], [2.5, 97.5]).round(3).tolist(),
        }
    return result


def compare_models(runs_dir: Path, reference: str, n_boot: int) -> dict:
    """Paired document-level bootstrap of every model against `reference`."""
    models = sorted({json.loads(p.read_text())["model"] for p in runs_dir.glob("*/metrics.json")})
    if reference not in models:
        return {}
    ref = pooled_doc_errors(runs_dir, reference)
    return {f"{m} minus {reference}": paired_doc_bootstrap(pooled_doc_errors(runs_dir, m), ref, n_boot)
            for m in models if m != reference}
