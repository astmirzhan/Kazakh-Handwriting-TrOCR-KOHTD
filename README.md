# TrOCR for Kazakh handwriting on KOHTD

Code for the paper *Adapting TrOCR to Kazakh Handwriting: Error Patterns and Generalization on KOHTD*
(Mirzhan Myssyrgaliyev, Abylaikhan Muratbaiuly).

It fine-tunes `microsoft/trocr-base-handwritten` on the Kazakh Offline Handwritten Text Dataset (KOHTD)
with three tokenizer variants, trains a CRNN baseline on the same data, and runs the letter-level error
analysis reported in the paper.

| Variant | Tokenizer |
|---|---|
| A | original byte-level BPE tokenizer |
| B | every non-ASCII character of the training labels added as one token, random initialization |
| C | same added tokens, each initialized as the mean of the embeddings of its former byte pieces |

## What the experiments do

- **Writer-independent split.** Images are grouped by examination paper (one paper = one writer), and
  no paper appears in more than one of train, validation and test.
- **Unicode normalization** of training and test labels: Latin `ə Ə i I` inside Cyrillic words are mapped
  to Cyrillic `ә Ә і І`.
- **Early stopping.** TrOCR trains for up to 15 epochs and keeps the checkpoint with the lowest greedy
  validation CER; training stops after 2 epochs without improvement.
- **Three seeds** per configuration, results as mean ± standard deviation.
- **Beam width** chosen on the validation set (1, 2, 4 or 8), then used on the test set.
- **CRNN baseline** (CNN + BiLSTM + CTC) trained from scratch on the same split with the same seeds.
- **Evaluation:** CER, WER and word accuracy with case and punctuation counted, case-insensitive, and
  case-insensitive without punctuation; 95% confidence intervals from a document-level bootstrap;
  paired bootstrap between models; seen vs unseen test labels.
- **Letter-level analysis:** substitutions, deletions and insertions per letter, Kazakh-specific vs
  shared letters (micro and macro averages), the letters left out of the averages and their
  occurrences, and a logistic regression with document-clustered standard errors, the number of
  documents, the intraclass correlation and the design effect.
- **Further analyses:** errors per punctuation mark; seen vs unseen CER matched on label length and
  punctuation; how many of the characters added as tokens occur in the test set; CER and WER pooled
  over seeds with bootstrap CIs; parameter counts, time per epoch and total GPU hours.

## Data

KOHTD is not included in this repository. It is distributed by its authors on request; see
<https://github.com/abdoelsayed2016/KOHTD> for access and for the dataset citation.

The split used in the paper is published in [`splits/`](splits/) as lists of image paths and document
ids, without images or labels, so it can be rebuilt by anyone with access to KOHTD.

The loader accepts any of these layouts (set the folder in `configs/default.yaml`):

1. a CSV or TSV manifest with an image path column and a label column (`data.manifest`);
2. JSON annotation files with the text in a `"description"` field, matched to images by file name;
3. a `<name>.txt` file with the label next to each image.

## Setup

Python 3.10 or newer and a CUDA GPU. On a RunPod PyTorch pod (or any machine with PyTorch installed):

```bash
git clone <this repository> kohtd-trocr
cd kohtd-trocr
bash scripts/setup_runpod.sh        # pip install -e .
```

Put KOHTD under `/workspace/KOHTD` (a RunPod network volume keeps it between pods), or change
`data.data_dir` in `configs/default.yaml`.

## Running

1. **Check the data and the document ids.** The writer id is read from the file name with the
   patterns `data.paper_id_pattern` and `data.scan_suffix_pattern`. Make sure the printed `doc_id`
   matches the examination paper of each image before going on.

   ```bash
   python scripts/inspect_data.py
   ```

   Scan images (names like `word_croped_Скан_20200929_5 (17)_20_3.jpg`) get one id per scanned
   work: `data.scan_group_pattern` removes the page number in brackets, so that several pages of one
   exam stay together. Check the printed page ids and the largest groups.

2. **Build the split** (once; every run reuses it):

   ```bash
   python scripts/make_split.py
   ```

3. **One TrOCR run first**, to check the epoch budget. If the best epoch in
   `<output_dir>/runs/trocr_C_seed42/history.csv` is close to `max_epochs`, raise `max_epochs`.

   ```bash
   python scripts/train_trocr.py --variants C --seeds 42
   ```

4. **Everything else.** Finished runs are skipped, so the command can be restarted after an interruption.
   On RunPod, run it in the background so it survives a closed browser tab:

   ```bash
   nohup bash scripts/run_all.sh > run_all.log 2>&1 &
   tail -f run_all.log
   ```

   Or step by step: `scripts/train_trocr.py`, `scripts/train_crnn.py`, `scripts/analyze.py`.

Run all experiments on the same GPU type, so that differences between seeds and models are not mixed
with hardware effects and training times are comparable. `run_all.sh` prints the GPU, every run saves
it in `metrics.json`, and `analyze.py` warns if the runs used different GPU types. Use
`precision: fp16` on T4 or V100 GPUs and `bf16` on A100, H100, L40S or RTX 4090.

Quick checks without a GPU: `python -m pytest tests`.

## Outputs

Everything is written to `output_dir` (default `/workspace/kohtd_runs`):

| Path | Content |
|---|---|
| `split/` | train/val/test CSVs with labels, and split statistics (including the subset compared with the full dataset) |
| `runs/<model>_seed<seed>/history.csv` | loss and validation CER per epoch |
| `runs/<model>_seed<seed>/test_predictions.csv` | prediction and edit counts for every test image |
| `runs/<model>_seed<seed>/metrics.json` | test metrics, bootstrap CIs, best epoch, beam width, parameters, training time, GPU |
| `runs/<model>_seed<seed>/analysis/` | per-letter table, group averages, regressions, ICC, punctuation breakdown, seen/unseen by length and matched |
| `results/results_mean_std.csv` | mean and standard deviation over seeds per model |
| `results/aggregate_ci.json` | CER and WER per model pooled over seeds, with document-level bootstrap CIs |
| `results/model_comparison.json` | paired document-level bootstrap of each model against TrOCR variant C |
| `results/added_tokens.csv` | characters added as tokens in variants B and C, with train and test counts |
| `results/hardware.json` | GPU types used and total GPU hours |
| `results/letter_analysis.csv` | Kazakh-specific vs shared letters for every run |

Model checkpoints (`best/`, `best.pt`) are large and are not meant to be committed.

## Repository layout

```
configs/default.yaml   all settings: paths, split, seeds, training, analysis
src/kohtd/             data and split, TrOCR, CRNN, metrics, letter-level analysis
scripts/               command-line entry points and RunPod helpers
splits/                published split file lists
tests/                 checks that run without a GPU
```

## Citation

If you use this code, please cite the paper (reference to be added on publication) and the KOHTD
dataset (see its repository).

## License

The code is released under the MIT License (see `LICENSE`). The license covers the code only; KOHTD
is subject to the terms of its authors.
