"""Fast checks of the parts that do not need a GPU: python -m pytest tests"""

from pathlib import Path

import numpy as np
import pandas as pd

from kohtd.analysis import (added_token_coverage, align, hardware_check, icc_anova, matched_seen_unseen,
                            punctuation_breakdown)
from kohtd.data import build_split, extract_doc_id, load_split, normalize_label, split_fingerprint
from kohtd.metrics import edit_distance
from kohtd.utils import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
# Test the same patterns that the experiments use, not a copy of them.
_DATA_CFG = load_config(CONFIGS / "default.yaml")["data"]
PAPER, SCAN = _DATA_CFG["paper_id_pattern"], _DATA_CFG["scan_suffix_pattern"]
GROUP = _DATA_CFG["scan_group_pattern"]


def test_normalize_label_only_inside_cyrillic_words():
    assert normalize_label("бiлiм") == "білім"
    assert normalize_label("əдебиет") == "әдебиет"
    assert normalize_label("Əрi") == "Әрі"
    assert normalize_label("IT саласы мен Web") == "IT саласы мен Web"


def test_extract_doc_id():
    # Real KOHTD file names: paper id first, or a scan name with two number suffixes.
    assert extract_doc_id("img/1023_013_003.jpg", PAPER, SCAN) == "paper:1023"
    assert extract_doc_id("img/0042_001_007.jpg", PAPER, SCAN) == "paper:42"
    assert (extract_doc_id("img/word_croped_Скан_20200929_5 (17)_20_3.jpg", PAPER, SCAN)
            == "scan:word_croped_Скан_20200929_5 (17)")
    # Two words from the same scan page get the same id.
    assert (extract_doc_id("img/word_croped_Скан_20200929_5 (17)_1_1.jpg", PAPER, SCAN)
            == extract_doc_id("img/word_croped_Скан_20200929_5 (17)_20_3.jpg", PAPER, SCAN))


def test_scan_pages_of_one_work_are_grouped():
    page_17 = "img/word_croped_Скан_20200929_5 (17)_20_3.jpg"
    page_18 = "img/word_croped_Скан_20200929_5 (18)_2_1.jpg"
    other_batch = "img/word_croped_Скан_20200929_6 (17)_20_3.jpg"
    assert extract_doc_id(page_17, PAPER, SCAN, GROUP) == "scan:word_croped_Скан_20200929_5"
    assert extract_doc_id(page_17, PAPER, SCAN, GROUP) == extract_doc_id(page_18, PAPER, SCAN, GROUP)
    assert extract_doc_id(page_17, PAPER, SCAN, GROUP) != extract_doc_id(other_batch, PAPER, SCAN, GROUP)
    # Some crops carry a negative index ("_-1_2"); they belong to the same page and work.
    negative = "img/word_croped_Скан_20200923_14 (4)_-1_2.jpg"
    assert extract_doc_id(negative, PAPER, SCAN) == extract_doc_id(
        "img/word_croped_Скан_20200923_14 (4)_3_1.jpg", PAPER, SCAN) == "scan:word_croped_Скан_20200923_14 (4)"
    assert extract_doc_id(negative, PAPER, SCAN, GROUP) == extract_doc_id(
        "img/word_croped_Скан_20200923_14_2_1.jpg", PAPER, SCAN, GROUP) == "scan:word_croped_Скан_20200923_14"
    # Numeric paper ids are not affected by the grouping.
    assert extract_doc_id("img/1023_013_003.jpg", PAPER, SCAN, GROUP) == "paper:1023"


def test_split_keeps_documents_together():
    rows = [{"path": f"{d}_{k}.png", "label": "сөз", "label_raw": "сөз", "doc_id": f"paper:{d}"}
            for d in range(100) for k in range(1 + d % 7)]
    splits = build_split(pd.DataFrame(rows), {"seed": 42, "subset_size": None, "val_frac": 0.1, "test_frac": 0.1})
    doc_sets = [set(part["doc_id"]) for part in splits.values()]
    assert not (doc_sets[0] & doc_sets[1] or doc_sets[0] & doc_sets[2] or doc_sets[1] & doc_sets[2])
    assert sum(len(part) for part in splits.values()) == len(rows)


def test_edit_distance_and_alignment():
    assert edit_distance("қазақ", "казак") == 2
    assert edit_distance("a b c".split(), "a c".split()) == 1
    ops, inserted = align("қазақ", "казак")
    assert ops == ["S", "M", "M", "M", "S"] and not inserted
    ops, inserted = align("қала", "қалау")
    assert ops == ["M"] * 4 and inserted == ["у"]
    ops, inserted = align("білім", "блім")
    assert ops.count("D") == 1 and not inserted


def _predictions(rows):
    """rows: (doc_id, label, pred, seen)"""
    df = pd.DataFrame(rows, columns=["doc_id", "label", "pred", "seen_in_train"])
    df["char_err"] = [edit_distance(p, t) for p, t in zip(df["pred"], df["label"])]
    df["char_n"] = df["label"].str.len()
    return df


def test_punctuation_breakdown():
    df = _predictions([("d1", "сөз,", "сөз.", True), ("d1", "қала.", "қала", True), ("d2", "иә,", "иә,", False),
                       ("d2", "үй", "үй.", False)])
    table = punctuation_breakdown(df).set_index("mark")
    assert table.loc[",", "occurrences"] == 2 and table.loc[",", "substitutions"] == 1
    assert table.loc[",", "most_common_substitute"] == "'.' (1)"
    assert table.loc[".", "deletions"] == 1 and table.loc[".", "insertions"] == 1
    assert table.loc[",", "labels_wrong_only_in_punctuation"] == 1


def test_added_token_coverage():
    table, summary = added_token_coverage(["қала", "әке", "үй", "ғ"], ["қала", "өз"])
    assert summary["tokens_added"] == 9  # every distinct Cyrillic character of the training labels
    assert summary["non_ascii_chars_in_test_but_not_train"] == ["з", "ө"]
    assert set(table.loc[table["test_count"] > 0, "char"]) == {"қ", "а", "л"}


def test_icc_and_design_effect():
    clustered = pd.DataFrame({"doc": np.repeat(range(20), 10), "y": np.repeat([0, 1] * 10, 10)})
    result = icc_anova(clustered, "y", "doc")
    assert result["documents"] == 20 and result["icc"] > 0.95 and result["design_effect"] > 9
    rng = np.random.default_rng(0)
    independent = pd.DataFrame({"doc": np.repeat(range(200), 10), "y": rng.integers(0, 2, 2000)})
    assert abs(icc_anova(independent, "y", "doc")["icc"]) < 0.05


def test_matched_seen_unseen_uses_only_shared_cells():
    rows = [(f"d{i}", "абв", "абв", True) for i in range(5)] + [(f"d{i}", "абв", "абг", False) for i in range(5)]
    rows += [("d9", "абвгдеж", "", False)]  # a length with no seen label is left out
    result = matched_seen_unseen(_predictions(rows), n_boot=50)
    assert result["matched_cells"] == 1 and result["matched_images_unseen"] == 5
    assert result["cer_seen_matched"] == 0 and round(result["cer_unseen_matched"], 2) == 33.33


def test_platform_configs_share_the_experiment_settings():
    default, kaggle, runpod = (load_config(CONFIGS / f"{name}.yaml") for name in ("default", "kaggle", "runpod"))
    for config in (kaggle, runpod):
        assert config["trocr"]["precision"] == "fp16"  # the same precision on T4 and A6000
        for section in ("split", "analysis"):
            assert config[section] == default[section]
        for key in ("learning_rate", "batch_size", "max_epochs", "patience", "beam_widths", "variants"):
            assert config["trocr"][key] == default["trocr"][key]
        assert config["data"]["paper_id_pattern"] == default["data"]["paper_id_pattern"]
    assert kaggle["output_dir"].startswith("/kaggle/working")


def test_split_moves_between_machines(tmp_path):
    # The split was made on one machine; on another the same images sit in another folder.
    data = tmp_path / "elsewhere" / "nested"
    data.mkdir(parents=True)
    rows = {"train": ["1_0.png", "1_1.png"], "val": ["2_0.png"], "test": ["3_0.png"]}
    (tmp_path / "split").mkdir()
    for name, files in rows.items():
        for f in files:
            (data / f).touch()
        pd.DataFrame({"path": [f"/kaggle/input/kohtd/img/{f}" for f in files], "label": "сөз",
                      "label_raw": "сөз", "doc_id": "paper:1"}).to_csv(tmp_path / "split" / f"{name}.csv", index=False)
    original = load_split(tmp_path)
    moved = load_split(tmp_path, tmp_path / "elsewhere")
    assert moved["train"]["path"].tolist() == [str(data / "1_0.png"), str(data / "1_1.png")]
    assert split_fingerprint(moved) == split_fingerprint(original)


def test_hardware_check_with_two_gpu_types():
    runs = pd.DataFrame({
        "model": ["trocr_A", "trocr_B", "trocr_C", "trocr_A", "trocr_B", "trocr_C", "crnn"],
        "seed": [42, 42, 42, 44, 44, 44, 44],
        "gpu": ["Tesla T4"] * 3 + ["NVIDIA RTX A6000"] * 4,
        "precision": ["fp16"] * 6 + [None],
        "split_fingerprint": ["abc"] * 7,
        "train_minutes": [60.0] * 7,
    })
    check = hardware_check(runs)
    assert not check["same_gpu_for_all_runs"]
    assert check["same_precision_for_all_trocr_runs"] and check["same_split_for_all_runs"]
    assert check["trocr_seeds_with_variants_on_different_gpus"] == []
    runs.loc[2, "gpu"] = "NVIDIA RTX A6000"  # variant C of seed 42 moved to the other GPU
    assert hardware_check(runs)["trocr_seeds_with_variants_on_different_gpus"] == [42]


def test_decoder_loss_scores_each_position_against_its_own_label():
    import torch
    from transformers import TrOCRConfig, ViTConfig, VisionEncoderDecoderConfig, VisionEncoderDecoderModel

    from kohtd.trocr import decoder_loss

    torch.manual_seed(0)
    encoder = ViTConfig(image_size=32, patch_size=16, hidden_size=32, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=64)
    decoder = TrOCRConfig(vocab_size=50, d_model=32, decoder_layers=1, decoder_attention_heads=2,
                          decoder_ffn_dim=64, max_position_embeddings=32, pad_token_id=1,
                          bos_token_id=0, eos_token_id=2, decoder_start_token_id=2)
    config = VisionEncoderDecoderConfig.from_encoder_decoder_configs(encoder, decoder)
    config.decoder_start_token_id, config.pad_token_id = 2, 1
    model = VisionEncoderDecoderModel(config=config).eval()
    pixels = torch.randn(2, 3, 32, 32)
    labels = torch.tensor([[0, 7, 8, 9, 2], [0, 11, 2, -100, -100]])

    with torch.no_grad():
        ours = decoder_loss(model, pixels, labels)
        decoder_input = torch.tensor([[2, 0, 7, 8, 9], [2, 0, 11, 2, 1]])  # labels shifted right by hand
        logits = model(pixel_values=pixels, decoder_input_ids=decoder_input).logits
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        terms = [-log_probs[b, t, labels[b, t]] for b in range(2) for t in range(5) if labels[b, t] != -100]
        manual = torch.stack(terms).mean()
        builtin = model(pixel_values=pixels, labels=labels).loss

    assert torch.allclose(ours, manual, atol=1e-6)
    # transformers >= 4.46 shifts the labels a second time inside its loss (ForCausalLMLoss).
    if getattr(model.loss_function, "__name__", "") == "ForCausalLMLoss":
        assert not torch.isclose(ours, builtin, atol=1e-3)
    print(f"own loss {ours:.4f}, manual {manual:.4f}, model(...).loss {builtin:.4f}")


def test_resume_state_survives_save_and_load(tmp_path):
    """A run continued from resume.pt gets back the weights and every random state it saved,
    also when the checkpoint is loaded onto the GPU (map_location moves the RNG states there)."""
    import random

    import torch

    from kohtd.trocr import _load_resume, _save_resume

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def parts():
        model = torch.nn.Linear(4, 2).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
        scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
        return model, optimizer, scheduler, scaler

    model, optimizer, scheduler, scaler = parts()
    generator = torch.Generator().manual_seed(7)
    generator_state = generator.get_state()
    torch.manual_seed(1); random.seed(1); np.random.seed(1)
    expected = (torch.rand(3), random.random(), np.random.rand())
    torch.manual_seed(1); random.seed(1); np.random.seed(1)
    _save_resume(tmp_path / "resume.pt", {"epoch": 3}, model, optimizer, scheduler, scaler, generator)

    torch.manual_seed(99); random.seed(99); np.random.seed(99)
    new_model, optimizer, scheduler, scaler = parts()
    other = torch.Generator().manual_seed(123)
    state = _load_resume(tmp_path / "resume.pt", new_model, optimizer, scheduler, scaler, other, device)

    assert state == {"epoch": 3}
    assert torch.equal(other.get_state(), generator_state)
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), new_model.state_dict().values()))
    got = (torch.rand(3), random.random(), np.random.rand())
    assert torch.equal(got[0], expected[0]) and got[1] == expected[1] and got[2] == expected[2]
