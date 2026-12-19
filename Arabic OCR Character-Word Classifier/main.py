"""Entry point for Arabic OCR Character-Word Classifier (CSE381 Tier 3 Project #14)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from src.pipeline import decode_word_strip, train_arabic_cnn
from src.utils import ARABIC_CHARS, generate_arabic_datasets, save_animated_gif

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_DIR = ASSETS_DIR / "sample_input"


def main() -> None:
    print("[1/3] Generating 12-class isolated Arabic glyph dataset & 24 aged-paper RTL word strips...")
    x_tr, y_tr, x_te, y_te, words = generate_arabic_datasets(SAMPLE_DIR)

    print("[2/3] Training PyTorch ArabicCharCNN & evaluating character-level + RTL word-level accuracy...")
    model, char_test_acc, char_preds = train_arabic_cnn(x_tr, y_tr, x_te, y_te, epochs=16)
    torch.save(model.state_dict(), ASSETS_DIR / "arabic_char_cnn.pt")

    word_results = [decode_word_strip(model, w) for w in words]
    exact_words = sum(r.exact_word_match for r in word_results)
    word_acc = 100.0 * exact_words / len(word_results)
    word_char_ok = sum(r.char_matches for r in word_results)
    word_char_tot = sum(r.gt_len for r in word_results)
    seg_char_acc = 100.0 * word_char_ok / max(1, word_char_tot)

    print("[3/3] Exporting RTL word reader demo.gif & result_summary.png...")
    gif_frames = []
    for w, r in zip(words[:10], word_results[:10]):
        card = np.full((240, 620, 3), (24, 28, 35), dtype=np.uint8)
        raw_rs = cv2.resize(w.paper_bgr, (285, 84))
        ann_rs = cv2.resize(r.annotated_bgr, (285, 84))
        card[75:159, 16:301] = raw_rs
        card[75:159, 319:604] = ann_rs
        pred_names = "-".join(ARABIC_CHARS[i][1] for i in r.pred_indices)
        gt_names = "-".join(ARABIC_CHARS[i][1] for i in w.gt_char_indices)
        status = "EXACT WORD MATCH" if r.exact_word_match else "MISMATCH"
        scol = (75, 225, 105) if r.exact_word_match else (70, 80, 240)
        cv2.putText(card, f"Arabic RTL Word Reader: {w.roman_label}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 245, 250), 2, cv2.LINE_AA)
        cv2.putText(card, "Input Archival Scan", (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (175, 190, 205), 1, cv2.LINE_AA)
        cv2.putText(card, "RTL CC + Diacritic Merge + CNN", (319, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (115, 215, 250), 1, cv2.LINE_AA)
        cv2.putText(card, f"GT (RTL): {gt_names}", (16, 192), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 225, 230), 1, cv2.LINE_AA)
        cv2.putText(card, f"Pred    : {pred_names}  [{status}]", (16, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.47, scol, 2, cv2.LINE_AA)
        gif_frames.append(card)
    save_animated_gif(gif_frames, ASSETS_DIR / "demo.gif", duration_ms=850)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=140)
    axes[0, 0].imshow(cv2.cvtColor(word_results[5].annotated_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title(f"RTL Segmentation & Diacritic Merging ({words[5].roman_label})")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cv2.cvtColor(word_results[4].annotated_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title(f"3-Dot Diacritic Grouping on Sheen ({words[4].roman_label})")
    axes[0, 1].axis("off")

    cm = confusion_matrix(y_te, char_preds)
    axes[1, 0].imshow(cm, cmap="Greens")
    roman_lbls = [c[1] for c in ARABIC_CHARS]
    axes[1, 0].set_xticks(range(12))
    axes[1, 0].set_xticklabels(roman_lbls, rotation=40, fontsize=7.5)
    axes[1, 0].set_yticks(range(12))
    axes[1, 0].set_yticklabels(roman_lbls, fontsize=7.5)
    axes[1, 0].set_title(f"12-Class Arabic Character Confusion Matrix ({char_test_acc:.1f}%)")

    m_names = ["Isolated Char Test Acc", "Segmented Char Acc", "Full Word-Level Acc"]
    m_vals = [char_test_acc, seg_char_acc, word_acc]
    bars = axes[1, 1].bar(m_names, m_vals, color=["#2563eb", "#0891b2", "#16a34a"])
    axes[1, 1].set_ylim(0, 112)
    axes[1, 1].set_ylabel("Accuracy (%)")
    axes[1, 1].set_title("Stretch Goal: Character vs. End-to-End Word Accuracy")
    for b, v in zip(bars, m_vals):
        axes[1, 1].text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontweight="bold")

    fig.suptitle("Arabic OCR Character-Word Classifier — Classical RTL Segmentation + PyTorch CNN", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "result_summary.png")
    plt.close(fig)

    print("\n=== ARABIC OCR CHARACTER-WORD CLASSIFIER METRICS ===")
    print(f"12-Class Isolated Character Test Acc : {char_test_acc:.2f}% ({len(y_te)} test glyphs)")
    print(f"Segmented Word-Strip Character Acc   : {seg_char_acc:.2f}% ({word_char_ok}/{word_char_tot} chars)")
    print(f"End-to-End Full-Word Reader Accuracy : {word_acc:.2f}% ({exact_words}/{len(word_results)} complete Arabic words)")


if __name__ == "__main__":
    main()
