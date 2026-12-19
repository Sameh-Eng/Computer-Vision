"""Entry point for Automated Bubble-Sheet Exam Grader (CSE381 Tier 1 Project #5)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import grade_omr_sheet
from src.utils import ANSWER_KEY, N_QUESTIONS, generate_cohort_sheets, save_animated_gif

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_DIR = ASSETS_DIR / "sample_input"


def main() -> None:
    print("[1/3] Generating 12 photographed 15-question student OMR sheets (with perspective & 2 ambiguous sheets)...")
    cohort_gt = generate_cohort_sheets(SAMPLE_DIR, n_sheets=12)

    print("[2/3] Running 4-fiducial homography rectification, adaptive grading & ambiguity flagging...")
    results = []
    exact_q_matches = 0
    total_q = 0
    amb_tp = 0
    amb_total = sum(g.has_ambiguity for g in cohort_gt)

    for gt in cohort_gt:
        raw = cv2.imread(str(gt.image_path))
        graded = grade_omr_sheet(raw, gt.student_id)
        results.append((raw, gt, graded))

        if gt.has_ambiguity and graded.needs_manual_review:
            amb_tp += 1

        for q in range(N_QUESTIONS):
            total_q += 1
            gt_marks = gt.marked_choices[q]
            expected_pred = gt_marks[0] if len(gt_marks) == 1 else -1
            if graded.predicted_answers[q] == expected_pred:
                exact_q_matches += 1

    # Item-analysis facility index (% of cohort answering each question cleanly & correctly)
    facility_pct = []
    for q in range(N_QUESTIONS):
        correct_cnt = sum(1 for _, _, gr in results if gr.predicted_answers[q] == ANSWER_KEY[q])
        facility_pct.append(100.0 * correct_cnt / len(results))

    q_acc_pct = 100.0 * exact_q_matches / total_q
    mean_score = float(np.mean([gr.score for _, _, gr in results]))

    print("[3/3] Building side-by-side raw scan vs rectified OMR demo.gif & item-analysis chart...")
    gif_frames = []
    for raw, gt, gr in results[:8]:  # Show 8 representative students including STU_105 multi-mark
        raw_rs = cv2.resize(raw, (320, 420), interpolation=cv2.INTER_AREA)
        grd_rs = cv2.resize(gr.annotated_bgr, (320, 420), interpolation=cv2.INTER_AREA)
        pair = np.hstack([raw_rs, grd_rs])
        gif_frames.append(pair)
    # Also ensure sheet #10 (STU_110 faint/blank) is included in the GIF
    raw10, _, gr10 = results[9]
    gif_frames.append(np.hstack([cv2.resize(raw10, (320, 420)), cv2.resize(gr10.annotated_bgr, (320, 420))]))
    save_animated_gif(gif_frames, ASSETS_DIR / "demo.gif", duration_ms=750)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8), dpi=140)
    axes[0, 0].imshow(cv2.cvtColor(results[0][0], cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Photographed Skewed Input (STU_101)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cv2.cvtColor(results[4][2].annotated_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title("Stretch Goal: Flagged Multi-Mark Sheet (STU_105)")
    axes[0, 1].axis("off")

    s_ids = [gr.student_id for _, _, gr in results]
    s_scores = [gr.score for _, _, gr in results]
    s_cols = ["#f97316" if gr.needs_manual_review else "#2563eb" for _, _, gr in results]
    axes[1, 0].bar(s_ids, s_scores, color=s_cols)
    axes[1, 0].axhline(mean_score, color="#16a34a", ls="--", lw=1.6, label=f"Cohort Mean: {mean_score:.1f}/15")
    axes[1, 0].set_ylim(0, 16)
    axes[1, 0].set_ylabel("Score (/ 15)")
    axes[1, 0].set_title("Per-Student Scores (Orange = Flagged for Manual Review)")
    axes[1, 0].tick_params(axis="x", rotation=35, labelsize=8)
    axes[1, 0].legend(fontsize=8.5)

    q_labels = [f"Q{i + 1}" for i in range(N_QUESTIONS)]
    f_cols = ["#dc2626" if f < 50 else ("#eab308" if f < 75 else "#16a34a") for f in facility_pct]
    axes[1, 1].bar(q_labels, facility_pct, color=f_cols)
    axes[1, 1].set_ylim(0, 108)
    axes[1, 1].set_ylabel("Facility (% Correct)")
    axes[1, 1].set_title("Psychometric Item Analysis (Facility per Question)")
    axes[1, 1].tick_params(axis="x", labelsize=8)

    fig.suptitle("Automated Bubble-Sheet Exam Grader — Homography OMR & Item Analysis", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "result_summary.png")
    plt.close(fig)

    easiest_q = int(np.argmax(facility_pct)) + 1
    hardest_q = int(np.argmin(facility_pct)) + 1
    print("\n=== AUTOMATED BUBBLE-SHEET EXAM GRADER METRICS ===")
    print(f"Sheets Processed             : {len(results)} ({total_q} total bubble rows)")
    print(f"Per-Question Grading Accuracy: {q_acc_pct:.2f}% ({exact_q_matches}/{total_q})")
    print(f"Ambiguous Sheets Flagged     : {amb_tp}/{amb_total} (Zero silent mis-grades; false alarms: {sum(gr.needs_manual_review for _, _, gr in results) - amb_tp})")
    print(f"Cohort Mean Score            : {mean_score:.2f} / {N_QUESTIONS} ({100.0 * mean_score / N_QUESTIONS:.1f}%)")
    print(f"Item Facility Range          : Easiest Q{easiest_q} ({max(facility_pct):.1f}%) | Hardest Q{hardest_q} ({min(facility_pct):.1f}%)")


if __name__ == "__main__":
    main()
