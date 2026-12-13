# Split file lists

`scripts/make_split.py` writes the writer-independent split used in the paper here:

- `train.txt`, `val.txt`, `test.txt`: one image per line, tab-separated: the image path relative
  to the KOHTD folder and the document (examination paper) id.
- `split_stats.json`: number of images and documents per subset, labels changed by Unicode
  normalization, and the share of validation and test labels that also occur in training.

These lists contain no images and no labels, so they can be published with the code. Anyone with
access to KOHTD can rebuild exactly the same split from them.
