# Running the TrOCR runs on Kaggle

`kohtd_kaggle.ipynb` trains TrOCR variants A, B and C for seeds 42 and 43 on a Kaggle notebook with
two T4 GPUs: one process per GPU, one seed per process, all three variants of a seed on the same GPU.

1. **Data.** Create a private Kaggle dataset from `kohtd_subset.zip` (Kaggle unpacks it; the notebook
   finds the folder that holds `ann/`).
2. **Code.** Create a second private dataset from the repository zip (`pyproject.toml` at its top level).
   Upload a new version of it whenever the code changes.
3. **Notebook.** Import `kohtd_kaggle.ipynb`, add both datasets as inputs, and in Settings choose
   Accelerator **GPU T4 x2** and turn **Internet on** (the checkpoint comes from Hugging Face).
4. **Run** with *Save Version → Save & Run All (Commit)*. The notebook keeps running with the browser
   closed. Every run stops cleanly before the 12-hour session limit (`STOP_AFTER_HOURS`), saving
   its state after each epoch.
5. **Continue** if runs are left: add the notebook's latest version as an input (Add Input → Your Work)
   and commit again. Finished runs are skipped; interrupted ones continue from their last epoch.
6. **Download** `kohtd_kaggle_results.zip` from the Output tab, unpack it on RunPod and merge:

   ```bash
   unzip kohtd_kaggle_results.zip -d /workspace/kaggle_output
   python scripts/merge_runs.py /workspace/kaggle_output/kohtd_runs --config configs/runpod.yaml
   python scripts/analyze.py --config configs/runpod.yaml
   ```

The split fingerprint printed by the notebook must equal the one `make_split.py` printed on RunPod.
