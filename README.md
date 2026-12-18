# Adapting TrOCR to Kazakh Handwriting: Error Patterns and Generalization on KOHTD

Mirzhan Myssyrgaliyev, Abylaikhan Muratbaiuly

<p>
  <img src="https://img.shields.io/badge/Python-PyTorch_·_Transformers-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python, PyTorch, Transformers" />
  <img src="https://img.shields.io/badge/Model-TrOCR_base_+_CRNN_baseline-6E40C9?style=for-the-badge" alt="TrOCR base and CRNN baseline" />
  <img src="https://img.shields.io/badge/Dataset-KOHTD-2B7BD6?style=for-the-badge" alt="Dataset: KOHTD" />
  <img src="https://img.shields.io/badge/Seeds-3-2B7BD6?style=for-the-badge" alt="3 seeds" />
  <img src="https://img.shields.io/badge/Status-under_review_at_ELCVIA-E8662F?style=for-the-badge" alt="Under review at ELCVIA" />
</p>

Code for the paper. It fine-tunes `microsoft/trocr-base-handwritten` on the Kazakh Offline Handwritten
Text Dataset (KOHTD) with three tokenizer variants, trains a CRNN baseline on the same data, and runs the
letter-level error analysis reported in the paper.

**Research question.** How well does TrOCR, pre-trained mainly on Latin-script data, adapt to Kazakh
handwriting on KOHTD under a writer-independent split, and which letters cause recognition errors? As a
side question, we test whether adding the Kazakh Cyrillic characters of the training labels to the
byte-level tokenizer helps.

**Setup in one paragraph.** Images are split writer-independently (one examination paper = one writer,
no paper in more than one of train, validation and test). `microsoft/trocr-base-handwritten` is
fine-tuned with three tokenizer variants (A, B, C below), and a CRNN baseline (CNN + BiLSTM + CTC) is
trained from scratch on the same split. Every configuration runs with three seeds (42, 43, 44), and the
beam width is chosen on the validation set before decoding the test set.

| Variant | Tokenizer |
|---|---|
| A | original byte-level BPE tokenizer |
| B | every non-ASCII character of the training labels added as one token, random initialization |
| C | same added tokens, each initialized as the mean of the embeddings of its former byte pieces |

## Key results

Writer-independent test set (3,003 images, 206 documents), mean ± standard deviation over 3 seeds
(42, 43, 44), beam width chosen on the validation set:

| Model | Test CER (%) | Test WER (%) |
|---|---|---|
| TrOCR A (original tokenizer) | 7.12 ± 0.08 | 30.12 ± 0.33 |
| TrOCR B (added tokens, random init) | 7.05 ± 0.09 | 30.19 ± 0.25 |
| TrOCR C (added tokens, mean init) | 7.04 ± 0.16 | 29.96 ± 0.13 |
| CRNN baseline | 8.90 ± 0.08 | 38.11 ± 0.57 |

- **CRNN behind TrOCR.** The CRNN is 1.86 CER points behind TrOCR C (95% paired bootstrap CI
  [1.49, 2.25]).
- **Tokenizer variants do not differ.** The differences between A, B and C are within noise.
- **Added tokens make decoding shorter, not more accurate**: 8.26 -> 6.53 tokens per label, evaluation
  time 11.7 -> 9.2 min.
- **Cost.** TrOCR has about 334M parameters, the CRNN 7.73M; training of all runs took 16.4 GPU-hours on
  one NVIDIA A40 (17.9 including evaluation).

**Paper status:** the revised version was submitted to ELCVIA (Electronic Letters on Computer Vision and
Image Analysis) in December 2026 and is under review. A citation will be added after publication.

## What the experiments do

- **Writer-independent split.** Images are grouped by examination paper (one paper = one writer), and
  no paper appears in more than one of train, validation and test.
- **Unicode normalization** of training and test labels: Latin `ə Ə i I` inside Cyrillic words are mapped
  to Cyrillic `ә Ә і І`.
- **Early stopping.** TrOCR trains for up to 15 epochs and keeps the checkpoint with the lowest greedy
  validation CER; training stops after 4 epochs without improvement.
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

## Experiment outputs

The outputs of the runs reported in the paper are in [`results/`](results/):

| Path | Content |
|---|---|
| `results/summary/` | mean and standard deviation over seeds, pooled bootstrap CIs, paired model comparison, per-run table, hardware and GPU hours, timing, added tokens, Kazakh-specific vs shared letters |
| `results/runs/<model>_seed<seed>/metrics.json` | test metrics with CIs, best epoch, beam width, validation CER per beam, time, GPU, split fingerprint |
| `results/runs/<model>_seed<seed>/history.csv` | training loss, validation loss and validation CER per epoch |
| `results/runs/<model>_seed<seed>/analysis/` | per-letter errors, letter and word regressions, punctuation errors, seen vs unseen CER by label length |

Test predictions are not included, because they contain KOHTD transcriptions, and KOHTD labels are
distributed by the dataset authors on request.

## Model weights

The checkpoint of variant B, seed 43 will be released upon publication.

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
git clone https://github.com/astmirzhan/Kazakh-Handwriting-TrOCR-KOHTD.git
cd Kazakh-Handwriting-TrOCR-KOHTD
bash scripts/setup_runpod.sh        # pip install -e .
```

Put KOHTD under `/workspace/KOHTD` (a RunPod network volume keeps it between pods), or change
`data.data_dir` in `configs/runpod.yaml`.

## Running

1. **Check the data and the document ids.** The writer id is read from the file name with the
   patterns `data.paper_id_pattern` and `data.scan_suffix_pattern`. Make sure the printed `doc_id`
   matches the examination paper of each image before going on.

   ```bash
   python scripts/inspect_data.py --config configs/runpod.yaml
   ```

   Scan images (names like `word_croped_Скан_20200929_5 (17)_20_3.jpg`) get one id per scanned
   work: `data.scan_group_pattern` removes the page number in brackets, so that several pages of one
   exam stay together. Check the printed page ids and the largest groups.

2. **Build the split** (once; every run reuses it):

   ```bash
   python scripts/make_split.py --config configs/runpod.yaml
   ```

3. **A pilot run** to time one epoch on your GPU (one variant, one seed, one epoch; written to
   `<output_dir>/pilot/`, not used in the paper):

   ```bash
   python scripts/train_trocr.py --config configs/runpod.yaml --pilot
   ```

4. **Everything else.** Finished runs are skipped and an interrupted run continues from its last epoch
   (`<run>/resume.pt`), so a command can simply be started again. On RunPod, run it in the background
   so it survives a closed browser tab:

   ```bash
   nohup bash scripts/run_all.sh configs/runpod.yaml > run_all.log 2>&1 &
   tail -f run_all.log
   ```

   Or step by step: `scripts/train_trocr.py`, `scripts/train_crnn.py`, `scripts/analyze.py`.

All runs in the paper were done on one NVIDIA A40; TrOCR runs use `precision: fp16`. The Kaggle notebook
described below can run the same experiments on 2x T4. Every run saves its GPU, precision and split fingerprint in `metrics.json`; `analyze.py` reports the GPU
of each run, compares training time only within one GPU type, and warns if precision or split differ.

### Splitting the runs between Kaggle and RunPod

The paper's TrOCR runs can be shared between a free Kaggle notebook (2x T4) and a RunPod pod:

| Where | Runs | Command |
|---|---|---|
| Kaggle, `kaggle/kohtd_kaggle.ipynb` | TrOCR A, B, C for seeds 42 and 43, one seed per GPU | the notebook |
| RunPod, `configs/runpod.yaml` | TrOCR A, B, C for seed 44, and the CRNN for all seeds | `bash scripts/run_runpod.sh 44` |

All three variants of a seed run on the same GPU, so that A, B and C are compared on one machine. Both
machines must use the same split: `make_split.py` prints a split fingerprint, and the Kaggle notebook
prints the fingerprint it uses; the two must match. A split folder copied from the other machine also
works, because images are looked up by file name. Afterwards copy Kaggle's finished runs next to the
RunPod ones and analyze everything together:

```bash
python scripts/merge_runs.py /workspace/kaggle_output/kohtd_runs --config configs/runpod.yaml
python scripts/analyze.py --config configs/runpod.yaml
```

`merge_runs.py` copies only finished runs, without model weights, and refuses runs made on another split.
See [`kaggle/README.md`](kaggle/README.md) for the Kaggle steps.

Quick checks without a GPU: `python -m pytest tests`.

## Outputs

Everything is written to `output_dir` (default `/workspace/kohtd_runs`):

| Path | Content |
|---|---|
| `split/` | train/val/test CSVs with labels, and split statistics (including the subset compared with the full dataset) |
| `runs/<model>_seed<seed>/history.csv` | loss and validation CER per epoch |
| `runs/<model>_seed<seed>/test_predictions.csv` | prediction and edit counts for every test image |
| `runs/<model>_seed<seed>/metrics.json` | test metrics, bootstrap CIs, best epoch, beam width, parameters, training and evaluation time, GPU, precision, split fingerprint |
| `runs/<model>_seed<seed>/analysis/` | per-letter table, group averages, regressions, ICC, punctuation breakdown, seen/unseen by length and matched |
| `results/results_mean_std.csv` | mean and standard deviation over seeds per model |
| `results/aggregate_ci.json` | CER and WER per model pooled over seeds, with document-level bootstrap CIs |
| `results/model_comparison.json` | paired document-level bootstrap of each model against TrOCR variant C |
| `results/added_tokens.csv` | characters added as tokens in variants B and C, with train and test counts |
| `results/hardware.json` | GPU, precision and split fingerprint of the runs, total GPU hours |
| `results/timing_by_gpu.csv` | minutes per epoch and per run for each model, per GPU type |
| `results/letter_analysis.csv` | Kazakh-specific vs shared letters for every run |

Model checkpoints (`best/`, `best.pt`) and resume checkpoints (`resume.pt`) are large and are not meant to be
committed. With `trocr.keep_best_checkpoint: false` (the Kaggle config) `best/` is deleted once the test set is decoded.

## Repository layout

```
configs/default.yaml   all settings: paths, split, seeds, training, analysis
configs/runpod.yaml    RunPod paths (inherits default.yaml)
configs/kaggle.yaml    Kaggle paths, fewer data loader workers, no kept weights (inherits default.yaml)
kaggle/                Kaggle notebook for two runs in parallel on 2x T4
src/kohtd/             data and split, TrOCR, CRNN, metrics, letter-level analysis
scripts/               command-line entry points, RunPod helpers, merging runs from two machines
splits/                published split file lists
tests/                 checks that run without a GPU
```

## Citation

If you use this code, please cite the paper (reference to be added on publication) and the KOHTD
dataset (see its repository).

## License

The code is released under the MIT License (see `LICENSE`). The license covers the code only; KOHTD
is subject to the terms of its authors.
