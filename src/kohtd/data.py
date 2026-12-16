"""Loading KOHTD, document ids, label normalization and the writer-independent split."""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

import pandas as pd

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SPLIT_NAMES = ("train", "val", "test")

# --------------------------------------------------------------------------------------
# Label normalization
# --------------------------------------------------------------------------------------

# Some KOHTD labels write Kazakh letters with look-alike Latin characters.
LATIN_TO_CYRILLIC = {
    "ə": "ә",  # Latin ə -> Cyrillic ә
    "Ə": "Ә",  # Latin Ə -> Cyrillic Ә
    "i": "і",       # Latin i -> Cyrillic і
    "I": "І",       # Latin I -> Cyrillic І
}


def is_cyrillic(ch: str) -> bool:
    return "CYRILLIC" in unicodedata.name(ch, "")


def normalize_label(text: str) -> str:
    """Map Latin ə/Ə/i/I to Cyrillic, only inside words that contain Cyrillic letters.

    Words without Cyrillic (for example "IT" or "Web") are left unchanged.
    """
    parts = re.split(r"(\s+)", text)
    return "".join(
        "".join(LATIN_TO_CYRILLIC.get(ch, ch) for ch in part) if any(map(is_cyrillic, part)) else part
        for part in parts
    )


# --------------------------------------------------------------------------------------
# Document (writer) ids
# --------------------------------------------------------------------------------------

def extract_doc_id(image_path: str, paper_pattern: str, scan_suffix_pattern: str,
                   scan_group_pattern: str | None = None) -> str:
    """Return the id of the examination paper (= writer) that an image was cropped from.

    The patterns come from the config file (`data.paper_id_pattern`, `data.scan_suffix_pattern`,
    `data.scan_group_pattern`). If the file name matches `paper_pattern`, its first group is the
    paper id. Otherwise the image belongs to a scan, whose id is the file name without the
    word-number suffix. If `scan_group_pattern` is set, it is also removed from the scan id, so that
    several scanned pages of one work (for example "... (17)" and "... (18)") share one id.
    Grouping more coarsely than necessary is safe: it can only keep more images together.
    """
    stem = Path(image_path).stem
    match = re.match(paper_pattern, stem)
    if match:
        return f"paper:{int(match.group(1))}"
    scan_id = re.sub(scan_suffix_pattern, "", stem)
    if scan_group_pattern:
        scan_id = re.sub(scan_group_pattern, "", scan_id)
    return f"scan:{scan_id}"


# --------------------------------------------------------------------------------------
# Loading image paths and labels
# --------------------------------------------------------------------------------------

def load_records(data_cfg: dict) -> pd.DataFrame:
    """Return a DataFrame with columns `path` (absolute) and `label` (as provided).

    Three layouts are supported, tried in this order:
      1. `data.manifest`: a CSV (or TSV) file with a path column and a label column.
      2. JSON annotations with a "description" field, matched to images by file stem
         (the img/ + ann/ layout of the HKR dataset).
      3. A `<name>.txt` file next to every image, holding its label.
    """
    data_dir = Path(data_cfg["data_dir"])
    manifest = data_cfg.get("manifest")
    if manifest:
        sep = "\t" if Path(manifest).suffix.lower() in {".tsv", ".txt"} else ","
        df = pd.read_csv(manifest, sep=sep, dtype=str, keep_default_na=False)
        df = df.rename(columns={data_cfg["path_column"]: "path", data_cfg["label_column"]: "label"})
        df["path"] = [p if Path(p).is_absolute() else str(data_dir / p) for p in df["path"]]
        return df[["path", "label"]]

    images = {p.stem: p for p in data_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS}
    rows = []
    json_files = list(data_dir.rglob("*.json"))
    if json_files:
        for ann in json_files:
            record = json.loads(ann.read_text(encoding="utf-8"))
            stem = Path(str(record.get("name", ann.stem))).stem
            if stem in images and "description" in record:
                rows.append((str(images[stem]), record["description"]))
    else:
        for image in images.values():
            label_file = image.with_suffix(".txt")
            if label_file.exists():
                rows.append((str(image), label_file.read_text(encoding="utf-8").strip()))

    if not rows:
        raise RuntimeError(f"No labelled images found under {data_dir}. Set data.manifest in the config.")
    return pd.DataFrame(rows, columns=["path", "label"]).sort_values("path", ignore_index=True)


def add_doc_ids(df: pd.DataFrame, data_cfg: dict) -> pd.DataFrame:
    df = df.copy()
    df["doc_id"] = [
        extract_doc_id(p, data_cfg["paper_id_pattern"], data_cfg["scan_suffix_pattern"],
                       data_cfg.get("scan_group_pattern"))
        for p in df["path"]
    ]
    return df


# --------------------------------------------------------------------------------------
# Writer-independent split
# --------------------------------------------------------------------------------------

def build_split(df: pd.DataFrame, split_cfg: dict) -> dict[str, pd.DataFrame]:
    """Split whole documents into train/val/test; no document appears in two subsets.

    1. Shuffle the documents with a fixed seed.
    2. If `subset_size` is set, keep whole documents until that many images are reached.
    3. Shuffle again and fill test, then validation, up to their share of images; the rest is train.
    """
    rng = random.Random(split_cfg["seed"])
    docs = {doc_id: group for doc_id, group in df.groupby("doc_id", sort=True)}
    doc_ids = sorted(docs)
    rng.shuffle(doc_ids)

    if split_cfg.get("subset_size"):
        kept, n_images = [], 0
        for doc_id in doc_ids:
            if n_images >= split_cfg["subset_size"]:
                break
            kept.append(doc_id)
            n_images += len(docs[doc_id])
        doc_ids = kept
        rng.shuffle(doc_ids)

    total = sum(len(docs[d]) for d in doc_ids)
    targets = {"test": split_cfg["test_frac"] * total, "val": split_cfg["val_frac"] * total}
    filled = {"test": 0, "val": 0}
    assigned: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    for doc_id in doc_ids:
        size = len(docs[doc_id])
        for name in ("test", "val"):
            # Accept the document if at least half of it fits under the target.
            if filled[name] + size / 2 <= targets[name]:
                assigned[name].append(doc_id)
                filled[name] += size
                break
        else:
            assigned["train"].append(doc_id)

    check_no_leakage(assigned)
    return {name: pd.concat([docs[d] for d in ids], ignore_index=True) for name, ids in assigned.items()}


def check_no_leakage(assigned: dict[str, list[str]]) -> None:
    sets = {name: set(ids) for name, ids in assigned.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sets[a] & sets[b]
        if overlap:
            raise AssertionError(f"{len(overlap)} documents are in both {a} and {b}")


KAZAKH_SPECIFIC_LETTERS = set("әғқңөұүһі")


def corpus_profile(df: pd.DataFrame) -> dict:
    """A few numbers that show whether a subset looks like the full dataset (reviewer C, comment 2)."""
    text = "".join(df["label"]).lower()
    letters = [ch for ch in text if ch.isalpha() and is_cyrillic(ch)]
    kazakh = sum(ch in KAZAKH_SPECIFIC_LETTERS for ch in letters)
    return {
        "images": len(df),
        "documents": int(df["doc_id"].nunique()),
        "mean_label_chars": round(float(df["label"].str.len().mean()), 2),
        "kazakh_specific_letter_share_pct": round(100 * kazakh / max(len(letters), 1), 2),
        "labels_with_punctuation_pct": round(
            100 * df["label"].map(lambda s: any(unicodedata.category(c).startswith("P") for c in s)).mean(), 2),
    }


def split_stats(splits: dict[str, pd.DataFrame]) -> dict:
    train_labels = set(splits["train"]["label"])
    stats = {}
    for name, part in splits.items():
        stats[name] = {
            "images": len(part),
            "documents": int(part["doc_id"].nunique()),
            "numeric_paper_ids": int(part.drop_duplicates("doc_id")["doc_id"].str.startswith("paper:").sum()),
            "labels_changed_by_normalization": int((part["label"] != part["label_raw"]).sum()),
        }
        if name != "train":
            stats[name]["labels_seen_in_train_pct"] = round(100 * part["label"].isin(train_labels).mean(), 2)
    return stats


def write_split(splits: dict[str, pd.DataFrame], run_dir: Path, public_dir: Path, data_dir: Path,
                full_df: pd.DataFrame | None = None) -> dict:
    """Save the split.

    - `run_dir/split/{train,val,test}.csv`: path, label, label_raw, doc_id (used for training).
    - `public_dir/{train,val,test}.txt`: relative image path and document id, no labels.
      These lists can be published with the code, because they contain no dataset content.
    """
    (run_dir / "split").mkdir(parents=True, exist_ok=True)
    public_dir.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part[["path", "label", "label_raw", "doc_id"]].to_csv(run_dir / "split" / f"{name}.csv", index=False)
        relative = [_relative(p, data_dir) for p in part["path"]]
        pd.DataFrame({"path": relative, "doc_id": part["doc_id"]}).to_csv(
            public_dir / f"{name}.txt", sep="\t", index=False
        )
    stats = {"fingerprint": split_fingerprint(splits), **split_stats(splits)}
    if full_df is not None:
        # The subset (all three splits together) compared with every labelled image.
        stats["subset_vs_full"] = {
            "subset": corpus_profile(pd.concat(splits.values(), ignore_index=True)),
            "full_dataset": corpus_profile(full_df),
        }
    for folder in (run_dir / "split", public_dir):
        (folder / "split_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def load_split(run_dir: Path, data_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Read the split. If the images are not at the saved paths (a split made on another machine,
    for example Kaggle and RunPod), each image is looked up by file name under `data_dir`."""
    folder = run_dir / "split"
    if not (folder / "train.csv").exists():
        raise FileNotFoundError(f"No split in {folder}. Run scripts/make_split.py first.")
    splits = {
        name: pd.read_csv(folder / f"{name}.csv", dtype=str, keep_default_na=False) for name in SPLIT_NAMES
    }
    if data_dir is not None and not all(Path(p).exists() for p in splits["train"]["path"].head(20)):
        images = {p.name: str(p) for p in Path(data_dir).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS}
        for name, part in splits.items():
            names = part["path"].map(lambda p: Path(p).name)
            missing = int((~names.isin(images)).sum())
            if missing:
                raise FileNotFoundError(f"{missing} images of the {name} split are not under {data_dir}")
            part["path"] = names.map(images)
    return splits


def split_fingerprint(splits: dict[str, pd.DataFrame]) -> str:
    """A short hash of which image (by file name) is in which subset. Two machines that built or
    loaded the same split print the same fingerprint, whatever folder the data is in."""
    lines = sorted(f"{name}\t{Path(p).name}" for name, part in splits.items() for p in part["path"])
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:12]


def _relative(path: str, root: Path) -> str:
    try:
        return str(Path(path).relative_to(root))
    except ValueError:
        return Path(path).name
