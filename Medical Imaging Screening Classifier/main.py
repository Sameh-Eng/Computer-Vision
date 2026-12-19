"""Entry point for Medical Imaging Screening Classifier (CSE381 Tier 3 Project #18)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.pipeline import compute_lesion_occlusion_map, train_and_evaluate_screening
from src.utils import SEVERITY_NAMES, generate_imbalanced_medical_dataset, save_animated_gif

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_DIR = ASSETS_DIR / "sample_input"


def main() -> None:
    print("[1/3] Generating 75%/25% imbalanced retinal fundus screening dataset across 4 clinical severity grades...")
    x_tr, y_tr, x_te, y_te, te_grades, showcase = generate_imbalanced_medical_dataset(SAMPLE_DIR)

    print("[2/3] Training Imbalance-Weighted PyTorch RetinalScreeningCNN & evaluating stratified recall...")
    model, met = train_and_evaluate_screening(x_tr, y_tr, x_te, y_te, te_grades, epochs=18)
    torch.save(model.state_dict(), ASSETS_DIR / "medical_screening_cnn.pt")

    print("[3/3] Computing Week-12 Lesion Occlusion interpretability maps -> demo.gif & result_summary.png...")
    gif_frames = []
    occ_overlays = []
    for g, bgr, _ in sorted(showcase, key=lambda s: s[0]):
        chw = (bgr[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)
        prob, hmap = compute_lesion_occlusion_map(model, chw)
        heat_bgr = cv2.applyColorMap((hmap * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
        blended = cv2.addWeighted(bgr, 0.52, heat_bgr, 0.48, 0)
        occ_overlays.append((g, bgr, blended, prob))

        card = np.full((265, 520, 3), (22, 26, 34), dtype=np.uint8)
        card[64:244, 24:204] = cv2.resize(bgr, (180, 180), interpolation=cv2.INTER_NEAREST)
        card[64:244, 236:416] = cv2.resize(blended, (180, 180), interpolation=cv2.INTER_NEAREST)
        pred_lbl = "REFER ABNORMAL" if prob >= 0.45 else "CLEAR NORMAL"
        col = (60, 80, 245) if prob >= 0.45 else (75, 220, 100)
        cv2.putText(card, f"Retinal Screening | {SEVERITY_NAMES[g]}", (24, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 245, 250), 2, cv2.LINE_AA)
        cv2.putText(card, f"Decision: {pred_lbl} (Pathology Risk: {prob * 100:.1f}%)", (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)
        cv2.putText(card, "Fundus Photo", (68, 258), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 206, 215), 1)
        cv2.putText(card, "Occlusion Lesion Map", (262, 258), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 220, 255), 1)
        gif_frames.append(card)
    save_animated_gif(gif_frames, ASSETS_DIR / "demo.gif", duration_ms=950)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), dpi=140)
    # Confusion matrix
    axes[0, 0].imshow(met.cm, cmap="Blues")
    axes[0, 0].set_xticks([0, 1]); axes[0, 0].set_xticklabels(["Pred Normal", "Pred Abnormal"])
    axes[0, 0].set_yticks([0, 1]); axes[0, 0].set_yticklabels(["True Normal (180)", "True Abnormal (60)"])
    axes[0, 0].set_title(f"Screening Confusion Matrix (ROC-AUC: {met.roc_auc:.3f})")
    for r in range(2):
        for c in range(2):
            axes[0, 0].text(c, r, str(met.cm[r, c]), ha="center", va="center", fontsize=12, fontweight="bold",
                            color="white" if met.cm[r, c] > 90 else "black")

    # Stretch Goal: Stratified recall by clinical severity grade
    g_labels = ["Normal\n(Spec %)", "Grade 1\nMild DR", "Grade 2\nModerate DR", "Grade 3\nSevere DR"]
    g_vals = [met.severity_recall_pct[0], met.severity_recall_pct[1], met.severity_recall_pct[2], met.severity_recall_pct[3]]
    bars = axes[0, 1].bar(g_labels, g_vals, color=["#2563eb", "#f59e0b", "#ea580c", "#dc2626"])
    axes[0, 1].set_ylim(0, 114)
    axes[0, 1].set_ylabel("Detection Rate (%)")
    axes[0, 1].set_title("Stretch Goal: Sensitivity Stratified by Severity Grade")
    for b, v in zip(bars, g_vals):
        axes[0, 1].text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontweight="bold")

    # Severe lesion occlusion localization showcase
    sev_entry = occ_overlays[-1]
    pair_vis = np.hstack([cv2.resize(sev_entry[1], (160, 160)), cv2.resize(sev_entry[2], (160, 160))])
    axes[1, 0].imshow(cv2.cvtColor(pair_vis, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title(f"Grade 3 Fundus & Sliding Occlusion Lesion Map (Risk {sev_entry[3]*100:.1f}%)")
    axes[1, 0].axis("off")

    # Precision / Recall / Specificity / F1 summary bar
    m_lbls = ["Unweighted\nRecall", "Weighted\nSensitivity", "Specificity", "Precision", "F1-Score"]
    m_vals = [met.unweighted_recall_pct, met.recall_sensitivity_pct, met.specificity_pct, met.precision_pct, met.f1_pct]
    b2 = axes[1, 1].bar(m_lbls, m_vals, color=["#94a3b8", "#16a34a", "#0284c7", "#7c3aed", "#0d9488"])
    axes[1, 1].set_ylim(0, 114)
    axes[1, 1].set_ylabel("Score (%)")
    axes[1, 1].set_title("75%/25% Imbalance Metrics (Weighted Loss Gain)")
    for b, v in zip(b2, m_vals):
        axes[1, 1].text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    fig.suptitle("Medical Imaging Screening Classifier — Cost-Sensitive CNN & Severity Stratification", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "result_summary.png")
    plt.close(fig)

    print("\n=== MEDICAL IMAGING SCREENING CLASSIFIER METRICS ===")
    print(f"ROC-AUC / Overall Accuracy      : {met.roc_auc:.4f} / {met.accuracy_pct:.2f}%")
    print(f"Recall (Sensitivity) Gain       : {met.unweighted_recall_pct:.2f}% (Unweighted) -> {met.recall_sensitivity_pct:.2f}% (3.2x Minority Weighted)")
    print(f"Specificity / Precision / F1    : {met.specificity_pct:.2f}% / {met.precision_pct:.2f}% / {met.f1_pct:.2f}%")
    print(
        f"Stratified Recall by Severity   : Grade 1 Mild={met.severity_recall_pct[1]:.1f}% | "
        f"Grade 2 Moderate={met.severity_recall_pct[2]:.1f}% | Grade 3 Severe={met.severity_recall_pct[3]:.1f}%"
    )


if __name__ == "__main__":
    main()
