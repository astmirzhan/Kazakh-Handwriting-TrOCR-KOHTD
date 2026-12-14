"""Fine-tuning TrOCR with three tokenizer variants, early stopping on validation CER."""

from __future__ import annotations

import inspect
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, get_linear_schedule_with_warmup

from .evaluate import save_test_results
from .metrics import add_error_counts, summarize
from .utils import autocast, get_device, gpu_name, set_seed

VARIANTS = {
    "A": "original tokenizer",
    "B": "non-ASCII characters added as tokens, random initialization",
    "C": "non-ASCII characters added as tokens, mean-of-byte-pieces initialization",
}


# --------------------------------------------------------------------------------------
# Model and tokenizer
# --------------------------------------------------------------------------------------

def build_model(variant: str, checkpoint: str, train_labels: list[str]):
    """Load TrOCR and adapt its tokenizer for the given variant (A, B or C).

    Returns the processor, the model and a dict of tokenizer statistics for the paper.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; use one of {sorted(VARIANTS)}")
    processor = TrOCRProcessor.from_pretrained(checkpoint)
    model = VisionEncoderDecoderModel.from_pretrained(checkpoint)
    tokenizer = processor.tokenizer
    original_vocab = len(tokenizer)

    if variant in ("B", "C"):
        new_chars = sorted({ch for label in train_labels for ch in label if ord(ch) > 127})
        # How each character was encoded before it got its own token (needed for variant C).
        byte_pieces = {ch: tokenizer(ch, add_special_tokens=False).input_ids for ch in new_chars}
        tokenizer.add_tokens(new_chars)
        # VisionEncoderDecoderModel does not implement resizing, so resize the decoder directly.
        # transformers >= 4.46 fills new rows near the mean of old embeddings by default
        # (mean_resizing=True). Turn that off so variant B really is random initialization
        # and stays different from variant C, which sets its own mean of byte pieces below.
        resize_kwargs = {}
        if "mean_resizing" in inspect.signature(model.decoder.resize_token_embeddings).parameters:
            resize_kwargs["mean_resizing"] = False
        model.decoder.resize_token_embeddings(len(tokenizer), **resize_kwargs)
        if variant == "C":
            _mean_init(model, tokenizer, byte_pieces)
        model.config.decoder.vocab_size = len(tokenizer)

    _set_special_tokens(model, tokenizer)

    # Maximum label length: 99.9th percentile of tokenized training labels + 2 special tokens.
    lengths = [len(tokenizer(label, add_special_tokens=False).input_ids) for label in train_labels]
    max_len = int(math.ceil(np.percentile(lengths, 99.9))) + 2
    model.generation_config.max_length = max_len

    stats = {
        "variant": variant,
        "tokens_added": len(tokenizer) - original_vocab,
        "tokens_per_label_mean": round(float(np.mean(lengths)), 2),
        "max_label_len": max_len,
        "train_labels_truncated": int(sum(n + 2 > max_len for n in lengths)),
        "parameters_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
    }
    return processor, model, stats


def _mean_init(model, tokenizer, byte_pieces: dict[str, list[int]]) -> None:
    """Initialize each new token as the mean of the embeddings of its former byte pieces."""
    decoder = model.decoder
    matrices = [decoder.get_input_embeddings().weight]
    output = decoder.get_output_embeddings()
    if output is not None and output.weight.data_ptr() != matrices[0].data_ptr():
        matrices.append(output.weight)  # untied output projection: initialize it the same way
    with torch.no_grad():
        for ch, pieces in byte_pieces.items():
            new_id = tokenizer.convert_tokens_to_ids(ch)
            for weight in matrices:
                weight[new_id] = weight[pieces].mean(dim=0)


def _set_special_tokens(model, tokenizer) -> None:
    """Keep the checkpoint's decoder start token; take pad and end tokens from the tokenizer."""
    start_id = model.config.decoder_start_token_id
    if start_id is None:
        start_id = model.generation_config.decoder_start_token_id
    if start_id is None:
        start_id = tokenizer.cls_token_id
    for cfg in (model.config, model.generation_config):
        cfg.decoder_start_token_id = start_id
        cfg.pad_token_id = tokenizer.pad_token_id
        cfg.eos_token_id = tokenizer.sep_token_id


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

class WordImageDataset(Dataset):
    """Word images as TrOCR pixel values, with tokenized labels."""

    def __init__(self, df: pd.DataFrame, processor, max_len: int):
        self.paths = df["path"].tolist()
        self.labels = df["label"].tolist()
        self.processor = processor
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        image = Image.open(self.paths[i]).convert("RGB")
        pixels = self.processor(images=image, return_tensors="pt").pixel_values[0]
        ids = self.processor.tokenizer(self.labels[i], truncation=True, max_length=self.max_len).input_ids
        return pixels, torch.tensor(ids)


def make_collate(pad_id: int):
    def collate(batch):
        pixels = torch.stack([item[0] for item in batch])
        labels = nn.utils.rnn.pad_sequence([item[1] for item in batch], batch_first=True, padding_value=pad_id)
        labels[labels == pad_id] = -100  # padding is ignored by the loss
        return pixels, labels
    return collate


def make_loader(df, processor, max_len, batch_size, num_workers, shuffle=False, seed=0):
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        WordImageDataset(df, processor, max_len), batch_size=batch_size, shuffle=shuffle,
        generator=generator, num_workers=num_workers, collate_fn=make_collate(processor.tokenizer.pad_token_id),
        pin_memory=torch.cuda.is_available(),
    )


# --------------------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------------------

@torch.no_grad()
def predict(model, processor, df: pd.DataFrame, cfg: dict, num_beams: int, max_len: int) -> list[str]:
    device = next(model.parameters()).device
    model.eval()
    loader = make_loader(df, processor, max_len, cfg["batch_size"] * 2, cfg["num_workers"])
    predictions = []
    for pixels, _ in loader:
        with autocast(cfg["precision"], device):
            output = model.generate(pixels.to(device), num_beams=num_beams, max_length=max_len)
        predictions += processor.batch_decode(output, skip_special_tokens=True)
    return predictions


def cer(df: pd.DataFrame, predictions: list[str]) -> float:
    return summarize(add_error_counts(df.assign(pred=predictions)))["cer"]


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

def train(config: dict, splits: dict[str, pd.DataFrame], variant: str, seed: int, run_dir: Path) -> dict | None:
    """Train one TrOCR model, pick the beam width on validation and evaluate on test.

    The checkpoint with the lowest greedy validation CER is kept. Training stops early after
    `patience` epochs without improvement. A run whose metrics.json exists is skipped.
    """
    cfg = config["trocr"]
    if (run_dir / "metrics.json").exists():
        print(f"Skipping {run_dir.name}: already finished")
        return None
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    device = get_device()

    processor, model, tok_stats = build_model(variant, cfg["checkpoint"], splits["train"]["label"].tolist())
    model.to(device)
    max_len = tok_stats["max_label_len"]
    train_loader = make_loader(splits["train"], processor, max_len, cfg["batch_size"], cfg["num_workers"],
                               shuffle=True, seed=seed)
    val_loader = make_loader(splits["val"], processor, max_len, cfg["batch_size"] * 2, cfg["num_workers"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    total_steps = cfg["max_epochs"] * len(train_loader)  # the schedule spans the full epoch budget
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg["warmup_frac"] * total_steps), total_steps)
    scaler = torch.amp.GradScaler(enabled=cfg["precision"] == "fp16" and device.type == "cuda")

    history, best_cer, epochs_without_gain = [], math.inf, 0
    start = time.time()
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        train_loss = 0.0
        for pixels, labels in train_loader:
            with autocast(cfg["precision"], device):
                loss = model(pixel_values=pixels.to(device), labels=labels.to(device)).loss
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for pixels, labels in val_loader:
                with autocast(cfg["precision"], device):
                    val_loss += model(pixel_values=pixels.to(device), labels=labels.to(device)).loss.item()
        val_cer = cer(splits["val"], predict(model, processor, splits["val"], cfg, 1, max_len))

        history.append({"epoch": epoch, "train_loss": train_loss / len(train_loader),
                        "val_loss": val_loss / len(val_loader), "val_cer_greedy": val_cer,
                        "minutes": round((time.time() - start) / 60, 2)})
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"[TrOCR {variant} seed {seed}] epoch {epoch}: train loss {history[-1]['train_loss']:.4f}, "
              f"val loss {history[-1]['val_loss']:.4f}, val CER {val_cer:.2f}%", flush=True)

        if val_cer < best_cer:
            best_cer, epochs_without_gain = val_cer, 0
            model.save_pretrained(run_dir / "best")
            processor.save_pretrained(run_dir / "best")
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= cfg["patience"]:
                print(f"Early stopping after epoch {epoch}")
                break
    train_minutes = round((time.time() - start) / 60, 1)

    # Reload the best checkpoint, choose the beam width on validation, then decode the test set.
    model = VisionEncoderDecoderModel.from_pretrained(run_dir / "best").to(device)
    processor = TrOCRProcessor.from_pretrained(run_dir / "best")
    val_cer_by_beam = {beam: round(cer(splits["val"], predict(model, processor, splits["val"], cfg, beam, max_len)), 3)
                       for beam in cfg["beam_widths"]}
    beam = min(val_cer_by_beam, key=val_cer_by_beam.get)
    test_preds = predict(model, processor, splits["test"], cfg, beam, max_len)

    best_epoch = min(history, key=lambda h: h["val_cer_greedy"])["epoch"]
    extra = {**tok_stats, "best_epoch": best_epoch, "epochs_run": len(history), "beam": beam,
             "val_cer_by_beam": val_cer_by_beam, "train_minutes": train_minutes, "gpu": gpu_name(),
             "precision": cfg["precision"]}
    metrics = save_test_results(run_dir, f"trocr_{variant}", seed, splits, test_preds, extra,
                                n_boot=config["analysis"]["bootstrap"])
    print(f"[TrOCR {variant} seed {seed}] test CER {metrics['cer']:.2f}%, WER {metrics['wer']:.2f}%")
    return metrics
