"""
Evaluate posture predictions against the MANUAL labels in outputs/ground_truth.csv.

Matching: each labelled person box is matched with the prediction box in the same
frame that overlaps it most (IoU >= 0.5). No match = "missed detection", which is
reported separately from "wrong posture".

Usage:  python evaluate.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

CLASSES = ["Standing", "Sitting", "Lying down", "Bending", "Squatting"]


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="outputs/ground_truth.csv")
    ap.add_argument("--pred", default="outputs/predictions.csv")
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    gt = pd.read_csv(args.gt)
    pred = pd.read_csv(args.pred)
    gt["true_posture"] = gt["true_posture"].fillna("").astype(str).str.strip()

    n_rows = len(gt)
    unlabelled = int((gt.true_posture == "").sum())
    skipped = int((gt.true_posture.str.upper() == "SKIP").sum())
    bad = gt[~gt.true_posture.isin(CLASSES + ["", "SKIP", "skip"])]
    if len(bad):
        raise SystemExit(f"Unknown label names found (use exactly {CLASSES}): {sorted(bad.true_posture.unique())}")
    lab = gt[gt.true_posture.isin(CLASSES)].copy()
    if lab.empty:
        raise SystemExit("No manual labels found in ground_truth.csv yet - label some people first.")

    # ---- match each labelled person to a prediction ----
    pred_labels, pred_conf, matched = [], [], []
    for _, g in lab.iterrows():
        cand = pred[pred.frame_number == g.frame_number]
        best, best_iou = None, 0.0
        for _, p in cand.iterrows():
            v = iou((g.x1, g.y1, g.x2, g.y2), (p.x1, p.y1, p.x2, p.y2))
            if v > best_iou:
                best, best_iou = p, v
        if best is not None and best_iou >= 0.5:
            pred_labels.append(best.posture); pred_conf.append(best.confidence); matched.append(True)
        else:
            pred_labels.append("MISSED"); pred_conf.append(np.nan); matched.append(False)
    lab["pred"], lab["pred_conf"], lab["matched"] = pred_labels, pred_conf, matched

    missed_boxes = int((~lab.matched).sum())
    frame_missed = gt.groupby("frame_number").undetected_people_in_frame.max().sum() \
        if "undetected_people_in_frame" in gt else 0
    m = lab[lab.matched]
    y_true, y_pred = m.true_posture.tolist(), m.pred.tolist()
    n_unknown = int((m.pred == "Unknown").sum())

    # ---- detection stage: people the detector did not box, counted by hand in check_missed.html ----
    miss_path = Path(args.gt).with_name("missed_people.csv")
    det_lines = []
    if miss_path.exists():
        mp = pd.read_csv(miss_path).dropna(subset=["missed_people"])
        checked = set(mp.frame_number)
        in_checked = gt[gt.frame_number.isin(checked)]
        n_det = int(in_checked.true_posture.isin(CLASSES).sum())      # boxes that really were people
        n_fp = int((in_checked.true_posture.str.upper() == "SKIP").sum())
        n_miss = int(mp.missed_people.sum())
        recall = n_det / (n_det + n_miss) if n_det + n_miss else float("nan")
        det_lines = [f"Detection stage (hand-checked on {len(checked)} sampled frames):",
                     f"  people detected: {n_det} | people the detector MISSED: {n_miss} | false boxes (not a person): {n_fp}",
                     f"  detection recall: {recall:.3f}"]

    # ---- metrics (Unknown counts as a wrong answer, it is never a true label) ----
    acc = accuracy_score(y_true, y_pred)
    known = m[m.pred != "Unknown"]
    acc_known = accuracy_score(known.true_posture, known.pred) if len(known) else float("nan")
    p, r, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0, average=None)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES + ["Unknown"])[:len(CLASSES)]

    L = []
    L.append("POSTURE EVALUATION (manual ground truth vs. model predictions)")
    L.append("=" * 64)
    L.append(f"Rows in ground_truth.csv: {n_rows} | not yet labelled: {unlabelled} | marked SKIP (not a person/bad box): {skipped}")
    L.append(f"Manually labelled person-instances used: {len(lab)}  (requirement: >= 200)")
    L.append(f"  of which matched to a model prediction: {len(m)}")
    L.append(f"  missed detections (no prediction box with IoU>=0.5): {missed_boxes}")
    L += det_lines if det_lines else ["Detection stage: NOT measured (no missed_people.csv)."]
    L.append("")
    L.append("Instances per class (manual labels):")
    for c in CLASSES:
        n = int((lab.true_posture == c).sum())
        L.append(f"  {c:<12} {n}" + ("   <-- class not present in the labelled set" if n == 0 else ""))
    L.append("")
    L.append(f"Unknown predictions: {n_unknown} of {len(m)} matched instances ({100 * n_unknown / max(len(m), 1):.1f}%)")
    L.append(f"Overall accuracy (Unknown counted as wrong): {acc:.3f}")
    if miss_path.exists():
        end2end = (np.array(y_true) == np.array(y_pred)).sum() / (len(y_true) + n_miss)
        L.append(f"End-to-end accuracy (people the detector missed also counted as errors): {end2end:.3f}")
    L.append(f"Accuracy on instances where a posture was output: {acc_known:.3f}")
    L.append("")
    L.append(f"{'Class':<12}{'Precision':>10}{'Recall':>9}{'F1':>8}{'Support':>9}")
    for i, c in enumerate(CLASSES):
        note = "" if support[i] else "  (no true examples - metrics are 0 by default, not meaningful)"
        L.append(f"{c:<12}{p[i]:>10.3f}{r[i]:>9.3f}{f1[i]:>8.3f}{int(support[i]):>9}{note}")
    L.append("")
    L.append("Confusion matrix (rows = true label, columns = predicted):")
    cols = CLASSES + ["Unknown"]
    L.append(" " * 12 + "".join(f"{c[:10]:>11}" for c in cols))
    for i, c in enumerate(CLASSES):
        L.append(f"{c:<12}" + "".join(f"{v:>11}" for v in cm[i]))
    L.append("")
    wrong = m[m.true_posture != m.pred].sort_values("timestamp")
    L.append(f"Wrong predictions ({len(wrong)}), by video time - useful for failure analysis:")
    for _, w in wrong.head(40).iterrows():
        L.append(f"  t={w.timestamp:6.2f}s frame {int(w.frame_number)} person {int(w.person_id)}: "
                 f"true {w.true_posture}, predicted {w.pred} (conf {w.pred_conf:.2f})")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "evaluation_results.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # ---- confusion matrix picture ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black" if cm[i, j] < cm.max() / 2 else "white")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True (manual label)")
    ax.set_title(f"Confusion matrix (n={len(m)}, accuracy={acc:.2f})")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)


if __name__ == "__main__":
    main()
