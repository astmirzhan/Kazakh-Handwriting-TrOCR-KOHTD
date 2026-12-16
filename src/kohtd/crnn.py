"""CRNN baseline trained from scratch with CTC on the same split."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data import split_fingerprint
from .evaluate import save_test_results
from .metrics import add_error_counts, summarize
from .utils import get_device, gpu_name, set_seed

BLANK = 0  # CTC blank index; characters start at 1


class Charset:
    """Maps the characters of the training labels to class ids (0 is the CTC blank)."""

    def __init__(self, labels: list[str]):
        self.chars = sorted({ch for label in labels for ch in label})
        self.to_id = {ch: i + 1 for i, ch in enumerate(self.chars)}
        self.to_char = {i: ch for ch, i in self.to_id.items()}

    def __len__(self) -> int:
        return len(self.chars) + 1  # + blank

    def encode(self, text: str) -> list[int]:
        return [self.to_id[ch] for ch in text if ch in self.to_id]  # unseen characters are dropped

    def greedy_decode(self, logits: torch.Tensor) -> list[str]:
        """Best path decoding: take the argmax, merge repeats, remove blanks."""
        texts = []
        for sequence in logits.argmax(-1).cpu().numpy():
            chars, previous = [], BLANK
            for k in sequence:
                if k != previous and k != BLANK:
                    chars.append(self.to_char[int(k)])
                previous = k
            texts.append("".join(chars))
        return texts


class LineImageDataset(Dataset):
    """Grayscale image scaled to a fixed height (aspect ratio kept) and padded to a fixed width."""

    def __init__(self, df: pd.DataFrame, charset: Charset, height: int, width: int):
        self.paths = df["path"].tolist()
        self.labels = df["label"].tolist()
        self.charset, self.height, self.width = charset, height, width

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        image = Image.open(self.paths[i]).convert("L")
        new_width = min(self.width, max(1, round(image.width * self.height / max(image.height, 1))))
        image = image.resize((new_width, self.height), Image.BILINEAR)
        canvas = Image.new("L", (self.width, self.height), 255)  # white padding on the right
        canvas.paste(image, (0, 0))
        x = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).unsqueeze(0)
        return x, torch.tensor(self.charset.encode(self.labels[i]), dtype=torch.long)


def collate(batch):
    images = torch.stack([item[0] for item in batch])
    targets = [item[1] for item in batch]
    return images, torch.cat(targets), torch.tensor([len(t) for t in targets], dtype=torch.long)


class CRNN(nn.Module):
    """VGG-style CNN -> one feature vector per column -> 2-layer BiLSTM -> per-step class scores."""

    def __init__(self, n_classes: int, width: int, hidden: int = 256):
        super().__init__()

        def conv(c_in, c_out):
            return [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]

        self.cnn = nn.Sequential(
            *conv(1, 64), nn.MaxPool2d(2, 2),                       # H/2,  W/2
            *conv(64, 128), nn.MaxPool2d(2, 2),                     # H/4,  W/4
            *conv(128, 256), *conv(256, 256), nn.MaxPool2d((2, 1)),  # H/8,  W/4
            *conv(256, 512), *conv(512, 512), nn.MaxPool2d((2, 1)),  # H/16, W/4
            nn.AdaptiveAvgPool2d((1, width // 4)),                   # 1 row of W/4 time steps
        )
        self.rnn = nn.LSTM(512, hidden, num_layers=2, bidirectional=True, batch_first=True)
        self.classifier = nn.Linear(2 * hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.cnn(x).squeeze(2).permute(0, 2, 1)  # (batch, time, 512)
        return self.classifier(self.rnn(features)[0])        # (batch, time, classes)


def make_loader(df, charset, cfg, shuffle=False, seed=0, batch_size=None):
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        LineImageDataset(df, charset, cfg["height"], cfg["width"]), batch_size=batch_size or cfg["batch_size"],
        shuffle=shuffle, generator=generator, num_workers=cfg["num_workers"], collate_fn=collate,
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def predict(model: CRNN, charset: Charset, df: pd.DataFrame, cfg: dict) -> list[str]:
    device = next(model.parameters()).device
    model.eval()
    loader = make_loader(df, charset, cfg, batch_size=cfg["batch_size"] * 2)
    return [text for images, _, _ in loader for text in charset.greedy_decode(model(images.to(device)))]


def train(config: dict, splits: dict[str, pd.DataFrame], seed: int, run_dir: Path) -> dict | None:
    """Train the CRNN for a fixed number of epochs and keep the epoch with the lowest validation CER."""
    cfg = config["crnn"]
    if (run_dir / "metrics.json").exists():
        print(f"Skipping {run_dir.name}: already finished")
        return None
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    device = get_device()

    charset = Charset(splits["train"]["label"].tolist())
    model = CRNN(len(charset), cfg["width"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    loader = make_loader(splits["train"], charset, cfg, shuffle=True, seed=seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, cfg["learning_rate"],
                                                    total_steps=cfg["epochs"] * len(loader))
    ctc_loss = nn.CTCLoss(blank=BLANK, zero_infinity=True)

    history, best_cer, start = [], math.inf, time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for images, targets, target_lengths in loader:
            log_probs = model(images.to(device)).log_softmax(-1).permute(1, 0, 2)  # (time, batch, classes)
            input_lengths = torch.full((images.size(0),), log_probs.size(0), dtype=torch.long)
            loss = ctc_loss(log_probs.float(), targets, input_lengths, target_lengths)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        val_preds = predict(model, charset, splits["val"], cfg)
        val_cer = summarize(add_error_counts(splits["val"].assign(pred=val_preds)))["cer"]
        history.append({"epoch": epoch, "train_loss": total_loss / len(loader), "val_cer": val_cer,
                        "minutes": round((time.time() - start) / 60, 2)})
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"[CRNN seed {seed}] epoch {epoch}: loss {history[-1]['train_loss']:.4f}, val CER {val_cer:.2f}%",
              flush=True)
        if val_cer < best_cer:
            best_cer = val_cer
            torch.save(model.state_dict(), run_dir / "best.pt")

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    test_preds = predict(model, charset, splits["test"], cfg)
    extra = {"parameters_m": round(n_params / 1e6, 2), "charset_size": len(charset.chars),
             "best_epoch": min(history, key=lambda h: h["val_cer"])["epoch"], "epochs_run": len(history),
             "train_minutes": round((time.time() - start) / 60, 1), "gpu": gpu_name(),
             "split_fingerprint": split_fingerprint(splits)}
    metrics = save_test_results(run_dir, "crnn", seed, splits, test_preds, extra,
                                n_boot=config["analysis"]["bootstrap"])
    print(f"[CRNN seed {seed}] test CER {metrics['cer']:.2f}%, WER {metrics['wer']:.2f}%")
    return metrics
