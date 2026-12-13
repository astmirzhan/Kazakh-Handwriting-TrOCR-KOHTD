"""Print sample file names, labels and document ids, to check the config before splitting.

    python scripts/inspect_data.py --config configs/default.yaml
"""

import argparse

from kohtd.data import add_doc_ids, load_records, normalize_label
from kohtd.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--n", type=int, default=10, help="number of sample images to print")
    args = parser.parse_args()
    config = load_config(args.config)

    df = add_doc_ids(load_records(config["data"]), config["data"])
    per_doc = df.groupby("doc_id").size()
    changed = df[df["label"] != df["label"].map(normalize_label)]

    print(f"{len(df):,} labelled images in {df['doc_id'].nunique():,} documents")
    print(f"documents with a numeric paper id: {df.drop_duplicates('doc_id')['doc_id'].str.startswith('paper:').sum():,}")
    print(f"images per document: median {per_doc.median():.0f}, min {per_doc.min()}, max {per_doc.max()}")
    print(f"labels changed by Unicode normalization: {len(changed):,}\n")
    print("Sample images (check that doc_id is the examination paper):")
    print(df.sample(min(args.n, len(df)), random_state=0).to_string(index=False))
    print("\nLargest documents (a very large one usually means the id rule merges papers):")
    print(per_doc.sort_values(ascending=False).head(5).to_string())

    # Scan images: without grouping there is one id per scanned page. If one exam has several pages,
    # its writer gets several ids and could land in both train and test. data.scan_group_pattern
    # merges such pages (by default it removes a trailing " (N)").
    scans = per_doc[per_doc.index.str.startswith("scan:")]
    print(f"\nScan documents: {len(scans):,} ids, {int(scans.sum()):,} images")
    if len(scans):
        ungrouped = add_doc_ids(df[["path", "label"]], {**config["data"], "scan_group_pattern": None})
        pages = ungrouped[ungrouped["doc_id"].str.startswith("scan:")].groupby("doc_id").size()
        print(f"scan_group_pattern = {config['data'].get('scan_group_pattern')!r}: "
              f"{len(pages):,} page ids grouped into {len(scans):,} ids")
        print("First 30 page ids in name order (check whether neighbours are pages of one work):")
        print(pages.sort_index().head(30).to_string())
        print("\nLargest grouped scan ids (images):")
        print(scans.sort_values(ascending=False).head(10).to_string())


if __name__ == "__main__":
    main()
