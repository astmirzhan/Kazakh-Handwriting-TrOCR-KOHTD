"""Fine-tuning TrOCR with three tokenizer variants, early stopping on validation CER."""

from __future__ import annotations

import inspect
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, get_linear_schedule_with_warmup

from .data import split_fingerprint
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


def decoder_loss(model, pixels: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean token cross-entropy of the decoder: the logits at position t are scored against labels[t].

    The decoder input is the labels shifted right by the model (decoder start token first), so
    position t has seen labels[:t]. The loss is computed here and not taken from `model(...).loss`:
    since transformers 4.46 VisionEncoderDecoderModel scores its logits with ForCausalLMLoss, which
    shifts the labels a second time, so the model would learn to predict the token after the next.
    """
    decoder_input_ids = model.prepare_decoder_input_ids_from_labels(labels)
    logits = model(pixel_values=pixels, decoder_input_ids=decoder_input_ids).logits
    return nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
                                       ignore_index=-100)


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

def train(config: dict, splits: dict[str, pd.DataFrame], variant: str, seed: int, run_dir: Path,
          deadline: float | None = None) -> dict | None:
    """Train one TrOCR model, pick the beam width on validation and evaluate on test.

    The checkpoint with the lowest greedy validation CER is kept. Training stops early after
    `patience` epochs without improvement. A run whose metrics.json exists is skipped.

    With `trocr.resume` the training state is saved after every epoch, and a run that was cut
    off continues from its last finished epoch. `deadline` (a time.time() value) stops the run
    cleanly after the epoch during which it passes; the run then returns None and is resumed
    the next time it is started.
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

    resume_file = run_dir / "resume.pt"
    use_resume = cfg.get("resume", True)
    state = {"epoch": 0, "history": [], "best_cer": math.inf, "epochs_without_gain": 0,
             "minutes": 0.0, "training_done": False}
    if use_resume and resume_file.exists():
        state = _load_resume(resume_file, model, optimizer, scheduler, scaler, train_loader.generator, device)
        print(f"[TrOCR {variant} seed {seed}] resuming after epoch {state['epoch']} "
              f"({state['minutes']:.1f} min of training so far)", flush=True)
    history = state["history"]
    start = time.time() - 60 * state["minutes"]  # training time adds up over interrupted sessions

    while not state["training_done"]:
        epoch = state["epoch"] + 1
        model.train()
        train_loss = 0.0
        for pixels, labels in train_loader:
            with autocast(cfg["precision"], device):
                loss = decoder_loss(model, pixels.to(device), labels.to(device))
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
                    val_loss += decoder_loss(model, pixels.to(device), labels.to(device)).item()
        val_cer = cer(splits["val"], predict(model, processor, splits["val"], cfg, 1, max_len))

        history.append({"epoch": epoch, "train_loss": train_loss / len(train_loader),
                        "val_loss": val_loss / len(val_loader), "val_cer_greedy": val_cer,
                        "minutes": round((time.time() - start) / 60, 2)})
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"[TrOCR {variant} seed {seed}] epoch {epoch}: train loss {history[-1]['train_loss']:.4f}, "
              f"val loss {history[-1]['val_loss']:.4f}, val CER {val_cer:.2f}%, "
              f"{history[-1]['minutes']:.1f} min", flush=True)

        state["epoch"] = epoch
        if val_cer < state["best_cer"]:
            state["best_cer"], state["epochs_without_gain"] = val_cer, 0
            model.save_pretrained(run_dir / "best")
            processor.save_pretrained(run_dir / "best")
        else:
            state["epochs_without_gain"] += 1
            if state["epochs_without_gain"] >= cfg["patience"]:
                print(f"Early stopping after epoch {epoch}")
                state["training_done"] = True
        if epoch >= cfg["max_epochs"]:
            state["training_done"] = True
        state["minutes"] = (time.time() - start) / 60
        if use_resume:
            _save_resume(resume_file, state, model, optimizer, scheduler, scaler, train_loader.generator)
        if deadline is not None and time.time() > deadline:
            print(f"[TrOCR {variant} seed {seed}] time limit reached after epoch {epoch}; "
                  "start the run again to continue", flush=True)
            return None
    train_minutes = round(state["minutes"], 1)

    # Reload the best checkpoint, choose the beam width on validation, then decode the test set.
    eval_start = time.time()
    del model, optimizer, scheduler
    torch.cuda.empty_cache()
    model = VisionEncoderDecoderModel.from_pretrained(run_dir / "best").to(device)
    processor = TrOCRProcessor.from_pretrained(run_dir / "best")
    val_cer_by_beam = {beam: round(cer(splits["val"], predict(model, processor, splits["val"], cfg, beam, max_len)), 3)
                       for beam in cfg["beam_widths"]}
    beam = min(val_cer_by_beam, key=val_cer_by_beam.get)
    test_preds = predict(model, processor, splits["test"], cfg, beam, max_len)

    best_epoch = min(history, key=lambda h: h["val_cer_greedy"])["epoch"]
    extra = {**tok_stats, "best_epoch": best_epoch, "epochs_run": len(history), "beam": beam,
             "val_cer_by_beam": val_cer_by_beam, "train_minutes": train_minutes,
             "eval_minutes": round((time.time() - eval_start) / 60, 1), "gpu": gpu_name(),
             "precision": cfg["precision"], "split_fingerprint": split_fingerprint(splits)}
    metrics = save_test_results(run_dir, f"trocr_{variant}", seed, splits, test_preds, extra,
                                n_boot=config["analysis"]["bootstrap"])
    resume_file.unlink(missing_ok=True)
    if not cfg.get("keep_best_checkpoint", True):
        shutil.rmtree(run_dir / "best", ignore_errors=True)
    print(f"[TrOCR {variant} seed {seed}] test CER {metrics['cer']:.2f}%, WER {metrics['wer']:.2f}% "
          f"(training {train_minutes} min, evaluation {extra['eval_minutes']} min)")
    return metrics


def _save_resume(path: Path, state: dict, model, optimizer, scheduler, scaler, generator) -> None:
    """Save everything needed to continue training; written to a temporary file first, so a
    session that is killed while saving leaves the previous checkpoint intact."""
    payload = {
        "state": state,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "generator": generator.get_state() if generator is not None else None,
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _load_resume(path: Path, model, optimizer, scheduler, scaler, generator, device) -> dict:
    # map_location moves every tensor to the device, the RNG states included; those can only be
    # restored from CPU byte tensors, so they are moved back below.
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    scaler.load_state_dict(payload["scaler"])
    if generator is not None and payload["generator"] is not None:
        generator.set_state(payload["generator"].cpu())
    rng = payload["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"].cpu())
    if rng["cuda"] is not None and torch.cuda.is_available() and len(rng["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all([state.cpu() for state in rng["cuda"]])
    return payload["state"]
