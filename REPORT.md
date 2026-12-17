# Posture Estimation - Technical Report

## 1. Overview
A pipeline that detects every person in a video, estimates body keypoints, and classifies each person into
Standing / Sitting / Lying down / Bending / Squatting-Crouching using **our own rule-based code**
(`classify_posture` in `main.py`). Output: annotated MP4 (box, skeleton, label, confidence), per-frame CSV, evaluation.

## 2. Video source and licence
U.S. Army 105th MPAD, video by Pfc. Jolene Cintron, "U.S. Soldiers participate in Physical Training Assessment during
Basic Leadership Course" (DVIDS 250328-A-FO268-6313). Source: Wikimedia Commons file page (URL in README), tagged
"Public domain" there (not independently verified further). 1920x1080, 59.94 fps, 53 s; 2-7 people per frame, people at
different distances, occlusion, cropped close-ups, overcast light.

## 3. Why this approach
YOLOv8m-pose (pretrained, Ultralytics) gives person boxes and 17 keypoints for all people in one pass, so no separate
detector or per-person cropping. It runs at about 12 FPS on a laptop GPU (MPS) and needs no paid service. It outputs no
posture labels, so the restriction is respected. MediaPipe was not needed.

## 4. Classification of the five postures
Features: torso angle from vertical, knee angle, hip height relative to the knee, feet offset from the hips, leg
verticality, box aspect ratio. Each class gets a 0-1 score from several features:
Standing (upright, straight legs, feet below hips; walking/running count) | Bending (torso 45-75 deg forward, fairly straight
legs) | Squatting (deep knee bend, hips at/below knee height, feet under body; kneeling via flat shin) | Sitting (bent knees
with flat thighs or feet far forward, or legs along the ground with upright torso) | Lying (torso near horizontal, legs
not vertical, wide box). Highest score wins; below 0.30 or missing shoulders/hips -> Unknown.

## 5. Confusing pairs
Bending vs Squatting: knee bend + hip height. Sitting vs Squatting: feet under hips and thigh direction (support is only
inferred geometrically - no seat detection). Sitting vs Lying: torso angle. Small forward lean stays Standing (Bending
starts near 45 deg). Results below show these pairs remain the main errors.

## 6. Confidence
conf = 0.40 x winning score + 0.25 x margin over runner-up + 0.20 x mean keypoint confidence + 0.15 x fraction of the 8
key landmarks visible. Heuristic, **not a calibrated probability**. Empirically (this data) predictions with conf >= 0.8
were 89.6% correct vs 59.6% below 0.8, so it does rank reliability, but it is not a probability.

## 7. Evaluation (590 manually labelled person-instances; label tool hid model output)
Labelled by the project owner with `annotate.html`; sampling: pass A every 1 s over the video, pass B offset 1 s frames in
the action section, pass C dense (0.4 s) frames where Sitting/Lying were predicted (this over-represents hard postures).
Boxes came from the detector, so detector misses are only counted if flagged (0 flagged; 0 unmatched boxes).

Overall accuracy **0.817** (Unknown counted wrong); 0.844 on the 571 predictions that were not Unknown.
Unknown used 19/590 (3.2%).

| Class | Support | Precision | Recall | F1 |
|---|---|---|---|---|
| Standing | 415 | 0.920 | 0.945 | 0.932 |
| Sitting | 52 | 0.450 | 0.519 | 0.482 |
| Lying down | 32 | 1.000 | 0.219 | 0.359 |
| Bending | 85 | 0.981 | 0.624 | 0.763 |
| Squatting | 6 | 0.125 | 0.500 | 0.200 |

Confusion matrix: `outputs/confusion_matrix.png` (numbers in `outputs/evaluation_results.txt`). Squatting has only 6
examples, so its metrics are very unreliable. The rules were set by eye on a few frames of this same video, not tuned on
the labels afterwards; there is no separate held-out video, so the numbers may still be optimistic for other footage.

## 8. Speed and hardware
12.07 FPS measured over all 3186 frames (264 s), Apple M5, inference on MPS GPU, yolov8m-pose, imgsz 1280, 1920x1080
input, including decode, drawing and encoding (`outputs/performance.txt`). This is above the optional 10 FPS bonus on
this machine only.

## 9. Failure cases (timestamps in `outputs/posture_output.mp4`)
1. **23-26 s, ground exercises:** people labelled Sitting are predicted Squatting (17 cases) or Standing; foreshortened
   thighs and knees close to the chest look like a squat to the rules.
2. **26-27 s, lying exercise:** all 23 misses of Lying down are predicted Sitting (recall 22%). Their torsos are tilted
   but not horizontal in the image, so the torso-angle rule rejects Lying.
3. **30-34 s and 50 s, bending:** 26 Bending cases predicted Standing (e.g. 29.9, 31.5, 33.0 s), where the forward lean is
   hidden by the camera angle or the keypoints are inaccurate; 13 Standing instances became Unknown at 35-37 s (a person
   at the frame edge with legs cropped).

## 10. With another week
Tune thresholds on a separate labelled set (e.g. POLAR, licence to be checked) instead of by eye; add tracking and
temporal smoothing; use hip-to-ground contact/box context for lying and sitting; per-camera-angle normalisation; label
more Squatting examples.

## 11. AI tools used
Claude (Anthropic) via Claude Code wrote the code, picked the video, and drafted this report; the project owner did the
manual labelling and is responsible for the submission. Pretrained model: YOLOv8m-pose (Ultralytics) for keypoints only.
