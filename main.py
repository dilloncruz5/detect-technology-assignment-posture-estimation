"""
Human posture estimation from video.

Pipeline:
  1. YOLOv8-pose (pretrained) finds every person and gives 17 body keypoints each.
  2. OUR OWN rule-based classifier turns the keypoints into one of 5 postures:
     Standing, Sitting, Lying down, Bending, Squatting  (or Unknown).
  3. We draw box + skeleton + label + confidence and save the video and a CSV.

The pretrained model only finds people and keypoints. It never outputs a posture
label - the decision is made in classify_posture() below.

Usage:
    python main.py                       # whole video -> outputs/posture_output.mp4
    python main.py --max-frames 300      # quick test on the first 300 frames
"""
import argparse
import platform
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

VIDEO_IN = Path("videos/input_video.mp4")
if not VIDEO_IN.exists():  # the repo ships only the original download
    VIDEO_IN = Path("videos/input_video_original.webm")
OUT_DIR = Path("outputs")
MODEL_NAME = "yolov8m-pose.pt"
CONF_PERSON = 0.25      # minimum person-detection confidence
MIN_PERSON_PX = 80      # people shorter than this (in pixels) may be Unknown
KP_VISIBLE = 0.35       # a keypoint below this confidence is treated as "not visible"

CLASSES = ["Standing", "Sitting", "Lying down", "Bending", "Squatting"]
COLORS = {  # BGR
    "Standing": (0, 200, 0), "Sitting": (255, 160, 0), "Lying down": (0, 0, 255),
    "Bending": (0, 200, 255), "Squatting": (200, 0, 200), "Unknown": (150, 150, 150),
}
# COCO keypoint indices
NOSE, L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 0, 5, 6, 11, 12, 13, 14, 15, 16
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def ramp(x, zero_at, one_at):
    """Smooth 0..1 score: 0 when x==zero_at, 1 when x==one_at (works in both directions)."""
    return float(np.clip((x - zero_at) / (one_at - zero_at), 0.0, 1.0))


def angle_at(a, b, c):
    """Angle in degrees at point b formed by a-b-c (180 = straight line)."""
    v1, v2 = np.array(a) - np.array(b), np.array(c) - np.array(b)
    cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cosang, -1, 1))))


def visible(kp, idx):
    return kp[idx][2] >= KP_VISIBLE


def mid(kp, i, j):
    """Midpoint of two keypoints, or the single visible one, or None."""
    pts = [kp[k][:2] for k in (i, j) if visible(kp, k)]
    return np.mean(pts, axis=0) if pts else None


# ---------------------------------------------------------------------------
# The posture classifier (our own rules)
# ---------------------------------------------------------------------------
def classify_posture(kp, box):
    """kp: (17,3) array of x, y, confidence.  box: x1, y1, x2, y2.
    Returns (label, confidence, scores_dict, features_dict)."""
    bw, bh = box[2] - box[0], box[3] - box[1]
    # The assignment allows Unknown ONLY for people shorter than ~80 px or more than half hidden.
    # "More than half hidden" is approximated as: fewer than half of the 8 key landmarks visible.
    landmarks = [L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK]
    if bh < MIN_PERSON_PX or np.mean([visible(kp, i) for i in landmarks]) < 0.5:
        return "Unknown", 0.0, {}, {}

    shoulders, hips = mid(kp, L_SH, R_SH), mid(kp, L_HIP, R_HIP)
    if shoulders is None or hips is None:
        # Torso not measurable although half the body is visible: fall back to the box shape only.
        # This is a weak guess, so the confidence is capped low.
        guess = "Lying down" if bw / (bh + 1e-9) > 1.1 else "Standing"
        return guess, 0.25, {}, {}

    torso_len = np.linalg.norm(shoulders - hips) + 1e-9
    dx, dy = shoulders[0] - hips[0], shoulders[1] - hips[1]
    # 0 deg = torso vertical, 90 deg = torso horizontal
    torso_angle = float(np.degrees(np.arctan2(abs(dx), abs(dy) + 1e-9)))
    # if the shoulders are BELOW the hips (upside down / fallen) treat as nearly horizontal-or-more
    if dy > 0.3 * torso_len:
        torso_angle = max(torso_angle, 80.0)

    aspect = bw / (bh + 1e-9)                   # >1 means wider than tall

    # ---- leg measurements, averaged over the legs we can see ----
    knee_angles, hip_drops, feet_offsets, leg_vert, shin_flat, thigh_flat = [], [], [], [], [], []
    for hip_i, knee_i, ank_i in ((L_HIP, L_KNEE, L_ANK), (R_HIP, R_KNEE, R_ANK)):
        if visible(kp, hip_i) and visible(kp, knee_i) and visible(kp, ank_i):
            h, k, a = kp[hip_i][:2], kp[knee_i][:2], kp[ank_i][:2]
            thigh, shin = np.linalg.norm(h - k), np.linalg.norm(k - a)
            if thigh < 1e-3 or shin < 1e-3:
                continue
            knee_angles.append(angle_at(h, k, a))
            hip_drops.append((k[1] - h[1]) / thigh)           # +1: knee well below hip, 0: same height
            feet_offsets.append(abs(a[0] - h[0]) / (thigh + shin))   # feet far in front/behind hip?
            leg_vert.append((a[1] - h[1]) / (thigh + shin))   # 1: legs vertical, 0: legs horizontal
            shin_flat.append(abs(a[1] - k[1]) / shin)         # 0: shin horizontal (kneeling)
            thigh_flat.append(abs(k[1] - h[1]) / thigh)       # 0: thigh horizontal
    have_legs = len(knee_angles) > 0
    f = dict(torso_angle=torso_angle, aspect=aspect, have_legs=have_legs)

    upright = ramp(torso_angle, 45, 20)        # 1 when torso is near vertical
    leaning = ramp(torso_angle, 20, 45) * ramp(torso_angle, 100, 75)   # 1 in the 45-75 deg band
    horizontal = ramp(torso_angle, 40, 70)     # 1 when torso is near horizontal

    scores = {c: 0.0 for c in CLASSES}
    if have_legs:
        knee = float(np.mean(knee_angles))
        drop = float(np.mean(hip_drops))
        feet_off = float(np.mean(feet_offsets))
        lv = float(np.mean(leg_vert))
        sflat = float(np.mean(shin_flat))
        tflat = float(np.mean(thigh_flat))
        f.update(knee=knee, hip_drop=drop, feet_off=feet_off, leg_vert=lv)

        straight = ramp(knee, 135, 160)        # 1 when knees nearly straight
        bent_deep = ramp(knee, 135, 95)        # 1 when knees deeply bent
        legs_vertical = ramp(lv, 0.55, 0.85)   # feet are well below the hips

        # STANDING: upright torso + straight legs + feet below the hips (walking/running included)
        scores["Standing"] = 0.5 * min(upright, straight, legs_vertical) + \
            0.5 * np.mean([upright, straight, legs_vertical])

        # BENDING: torso tilted forward >= ~45 deg, legs fairly straight, standing on feet
        scores["Bending"] = 0.5 * min(leaning, ramp(knee, 110, 145), legs_vertical) + \
            0.5 * np.mean([leaning, ramp(knee, 110, 145), legs_vertical])

        # SQUATTING / CROUCHING / KNEELING: knees deeply bent, hips dropped to knee height,
        # feet roughly under the body (no seat). Kneeling: shin lies flat with thigh upright.
        hips_low = ramp(drop, 0.9, 0.3)        # 1 when hip is at/below knee height
        feet_under = ramp(feet_off, 0.55, 0.25)
        squat = 0.5 * min(bent_deep, hips_low) + 0.5 * np.mean([bent_deep, hips_low, feet_under, upright])
        kneel = 0.5 * min(ramp(sflat, 0.6, 0.2), ramp(tflat, 0.5, 0.9), upright) + \
            0.5 * np.mean([ramp(sflat, 0.6, 0.2), ramp(tflat, 0.5, 0.9), upright])
        scores["Squatting"] = max(squat, 0.9 * kneel)

        # SITTING: upright-ish torso, knees bent or legs stretched out horizontally,
        # thighs roughly horizontal or feet far in front of the hips (a seat/ground holds the hips).
        thigh_horizontal = ramp(tflat, 0.6, 0.2)
        feet_forward = ramp(feet_off, 0.3, 0.6)
        chair = np.mean([ramp(torso_angle, 60, 25), ramp(knee, 165, 120), max(thigh_horizontal, feet_forward)])
        floor_long = np.mean([ramp(torso_angle, 60, 25), ramp(lv, 0.5, 0.2), ramp(aspect, 0.6, 1.1)])
        scores["Sitting"] = max(chair * (1 - 0.6 * hips_low * bent_deep * feet_under), floor_long)

        # LYING: torso near horizontal AND the whole body spread sideways (legs not vertical)
        scores["Lying down"] = 0.5 * min(horizontal, ramp(lv, 0.7, 0.35)) + \
            0.5 * np.mean([horizontal, ramp(lv, 0.7, 0.35), ramp(aspect, 0.7, 1.3)])
    else:
        # Legs not visible: only a torso-based decision is possible.
        scores["Lying down"] = 0.5 * horizontal + 0.5 * ramp(aspect, 0.9, 1.6)
        scores["Bending"] = 0.4 * leaning        # capped: legs unknown
        scores["Standing"] = 0.35 * upright      # weak evidence, cannot confirm legs
        scores["Sitting"] = 0.0

    # ---- pick the winner ----
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    (best, best_s), (_, second_s) = ranked[0], ranked[1]

    # ---- heuristic confidence (NOT a calibrated probability) ----
    used = [L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK]
    coverage = np.mean([visible(kp, i) for i in used])                       # how many landmarks seen
    vis_conf = np.mean([kp[i][2] for i in used if visible(kp, i)])           # how sure the pose model is
    margin = np.clip((best_s - second_s) / 0.4, 0, 1)                        # lead over the runner-up
    conf = 0.40 * best_s + 0.25 * margin + 0.20 * vis_conf + 0.15 * coverage
    return best, float(np.clip(conf, 0.0, 1.0)), scores, f


# ---------------------------------------------------------------------------
# Drawing + main loop
# ---------------------------------------------------------------------------
def draw_person(frame, box, kp, label, conf):
    color = COLORS[label]
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    for a, b in SKELETON:
        if visible(kp, a) and visible(kp, b):
            cv2.line(frame, tuple(kp[a][:2].astype(int)), tuple(kp[b][:2].astype(int)), (255, 255, 255), 2)
    for i in range(17):
        if visible(kp, i):
            cv2.circle(frame, tuple(kp[i][:2].astype(int)), 4, color, -1)
    text = f"{label} {conf:.2f}" if label != "Unknown" else "Unknown"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, text, (x1 + 3, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)


def hardware_description():
    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    return f"{cpu or platform.processor()} | {platform.platform()}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--video", default=str(VIDEO_IN))
    parser.add_argument("--out", default=str(OUT_DIR / "posture_output.mp4"))
    parser.add_argument("--device", default=None, help="cpu / mps (default: auto)")
    args = parser.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    import torch
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model = YOLO(MODEL_NAME)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(3)), int(cap.get(4))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # same resolution and frame rate as the input; every frame is written
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    rows, frame_no = [], 0
    t_start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames and frame_no >= args.max_frames):
            break
        result = model.predict(frame, conf=CONF_PERSON, imgsz=1280, device=device, verbose=False)[0]
        if result.boxes is not None and len(result.boxes) and result.keypoints is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            kps = result.keypoints.data.cpu().numpy()        # (n, 17, 3)
            for pid, (box, kp) in enumerate(zip(boxes, kps)):  # each person handled independently
                label, conf, _, _ = classify_posture(kp, box)
                draw_person(frame, box, kp, label, conf)
                rows.append(dict(frame_number=frame_no, timestamp=round(frame_no / fps, 3), person_id=pid,
                                 x1=round(float(box[0]), 1), y1=round(float(box[1]), 1),
                                 x2=round(float(box[2]), 1), y2=round(float(box[3]), 1),
                                 posture=label, confidence=round(conf, 3)))
        cv2.putText(frame, f"t={frame_no / fps:6.2f}s", (20, height - 20), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (255, 255, 255), 2)
        writer.write(frame)
        frame_no += 1
        if frame_no % 100 == 0:
            print(f"{frame_no}/{total} frames, {frame_no / (time.time() - t_start):.1f} FPS", flush=True)

    cap.release()
    writer.release()
    elapsed = time.time() - t_start
    pd.DataFrame(rows).to_csv(OUT_DIR / "predictions.csv", index=False)

    perf = (f"Hardware: {hardware_description()}\nDevice used for inference: {device}\nModel: {MODEL_NAME} (imgsz 1280)\n"
            f"Input: {width}x{height} @ {fps:.2f} fps, {frame_no} frames processed\n"
            f"Total time: {elapsed:.1f} s -> measured processing speed: {frame_no / elapsed:.2f} FPS "
            f"(includes video decode, drawing and encoding)\n")
    (OUT_DIR / "performance.txt").write_text(perf)
    print(perf)


if __name__ == "__main__":
    main()
