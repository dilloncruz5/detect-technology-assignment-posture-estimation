# Posture Estimation of a Person

Point it at a video and it finds every person, draws their skeleton, and says whether each one is **standing, sitting,
lying down, bending or squatting**, with a confidence score. Built as a take-home assignment for Detect Technologies.

![Sitting and lying exercises](docs/lying_sitting.jpg)
![Bending](docs/bending.jpg)

**Output video (the main deliverable):** see the *Releases* section of this repo, file `posture_output.mp4` (184 MB, 1080p, 59.94 fps).

## The one rule of the assignment
We aren't allowed to use a pretrained posture or action model to produce the labels. The pretrained YOLOv8-pose model
only finds people and their 17 body keypoints. The decision "which posture is this?" is **our own rule-based Python**
(`classify_posture` in `main.py`), built from torso angle, knee bend, hip height and whether the feet sit under the hips.

## Run it
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py     # -> outputs/posture_output.mp4, predictions.csv, performance.txt
python evaluate.py # -> outputs/evaluation_results.txt, confusion_matrix.png
```
The test video (`videos/input_video_original.webm`) is included; `main.py` regenerates the output video in about 5 minutes.
To redo the hand labelling: `python annotate.py`, then `cd outputs && python -m http.server 8000` and open
`annotate.html` (press 1-5 per person; it never shows the model's guesses). For the missed-person check run
`python annotate.py --missed` and open `check_missed.html`.

---

# Short report

## 1. Video and licence
"U.S. Soldiers participate in Physical Training Assessment during Basic Leadership Course", U.S. Army 105th MPAD, video by
Pfc. Jolene Cintron (DVIDS 250328-A-FO268-6313). Source:
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:U_S_Soldiers_participate_in_Physical_Training_Assessment_during_Basic_Leadership_Course_(957149).webm),
tagged "Public domain" there (US federal work; I did not verify beyond that tag). 1920x1080, 59.94 fps, 53 s, one clip.
Shows all five postures (Squatting only rarely), 2-7 people at once, people at different distances, occlusion, overcast light.

## 2. Approach and why
YOLOv8m-pose (pretrained, Ultralytics) gives a box and 17 keypoints per person in one pass, runs on a laptop GPU, needs no
paid service, and never outputs a posture label. I chose hand-written rules on keypoints over training a classifier because
the assignment defines postures by torso, knees and support, which map directly onto keypoint geometry, and because I had
no separate labelled data to train on without leaking the evaluation video.

## 3. Rules and the confusing pairs
Features: torso angle from vertical, knee angle, hip height relative to the knee, feet offset from the hips, leg verticality,
box aspect ratio. Each class gets a 0-1 score from several of them; the highest wins.
- **Standing:** upright torso, straight knees, feet below hips (walking/running count).
- **Bending:** torso leaning about 45-75 deg, legs fairly straight, feet supporting.
- **Squatting:** deep knee bend, hips at/below knee height, feet under the body (kneeling via a flat shin).
- **Sitting:** bent knees with flat thighs or feet far forward of the hips, or legs stretched along the ground with an upright torso.
- **Lying:** torso near horizontal, legs not vertical, wide box.

Confusing pairs: Bending vs Squatting uses knee bend and hip height; Sitting vs Squatting uses feet-under-hips and thigh direction
(support is only inferred from geometry, there is no seat/ground detection); Sitting vs Lying uses torso angle; a small lean stays
Standing because Bending starts near 45 deg. Camera angle is **not** corrected for, which is a main source of errors.

**Unknown** follows the assignment: only if the person is under 80 px tall or fewer than half of the 8 key landmarks (shoulders,
hips, knees, ankles) are visible (my proxy for "more than half hidden"). If the torso cannot be measured but half the body is visible,
a low-confidence guess from the box shape is returned. Unknown was used for 17 of 590 labelled instances (2.9%) and 2.1% of all detections.
This rule hurt Lying down: 5 of 32 lying people were treated as mostly hidden (keypoints are less confident when lying).

## 4. Confidence
confidence = 0.40 x winning score + 0.25 x lead over the runner-up + 0.20 x mean keypoint confidence + 0.15 x fraction of key landmarks visible.
It is a heuristic, **not a calibrated probability**. On this data, predictions with confidence >= 0.8 were 90.8% correct versus 56.5% below
0.8, so it ranks reliability, but 0.9 does not mean "90% likely".

## 5. Evaluation (590 hand-labelled person-instances, 134 frames)
I labelled every instance by eye in a tool that hid the model's output. Frames: every 1 s across the video, plus 1 s-offset frames
in the exercise section, plus dense 0.4 s frames where Sitting/Lying were predicted (this deliberately over-represents hard postures,
so overall accuracy is not a random-sample estimate). No transition windows were excluded. Labels: `outputs/ground_truth.csv`.

| Class | Count | Precision | Recall | F1 |
|---|---|---|---|---|
| Standing | 415 | 0.915 | 0.954 | 0.934 |
| Sitting | 52 | 0.450 | 0.519 | 0.482 |
| Lying down | 32 | 1.000 | 0.062 | 0.118 |
| Bending | 85 | 0.981 | 0.624 | 0.763 |
| Squatting | 6 | 0.125 | 0.500 | 0.200 |

**Overall accuracy 0.815** (Unknown counted wrong); 0.839 on instances where a posture was output. Confusion matrix:
`outputs/confusion_matrix.png`, numbers in `outputs/evaluation_results.txt`. Squatting has only 6 examples, so its numbers mean little.

**Detection stage, reported separately:** in the same 134 frames I counted by hand any visible person (over 80 px, at least half visible)
with no box. The detector found 590 people and missed 2 (both at 26.0 s): detection recall 0.997, no false boxes. Counting those
2 as errors gives an end-to-end accuracy of 0.812. This is a visual check of sampled frames, not an exhaustive one.

**Honesty notes:** the rules were set by eye on a few frames of this same video and not tuned on the labels afterwards, except that the
Unknown rule was changed to follow the assignment after a first evaluation (first version: 81.7% accuracy, Lying recall 22%, kept
in git history). There is no separate held-out video, so numbers may be optimistic for other footage.

## 6. Speed
11.05 FPS measured over all 3186 frames (288 s) on an Apple M5, inference on the Metal (MPS) GPU, yolov8m-pose at imgsz 1280,
1920x1080 input, including decode, drawing and encoding (`outputs/performance.txt`). This is a GPU number, not CPU.

## 7. Failure cases (timestamps in the output video)
1. **23-26 s:** people sitting on the ground are predicted Squatting (17 cases) or Standing. Foreshortened thighs with knees drawn up look like a squat.
2. **26-27 s:** 23 of 32 lying people are predicted Sitting, and 26.7-27.5 s some become Unknown. Torsos are tilted but not near horizontal in the image (camera angle), and keypoints are weak when lying.
3. **29.9-34.3 s and 49.5-50 s:** 26 Bending cases are predicted Standing; the forward lean is hidden by the camera angle or the keypoints are off.
4. **35-37 s:** a person at the frame edge with legs cropped is mis-handled.

## 8. What I would fix first with another week
Correct for camera angle (use limb-length ratios instead of image angles); tune and test on a separate labelled set (e.g. POLAR) instead of by eye;
add tracking and temporal smoothing; use ground/seat context to separate sitting from squatting and lying; add more Squatting examples.

## 9. AI tools used
ChatGPT (OpenAI) was used to understand and break down the assignment requirements. Claude (Anthropic) via Claude Code was used to help write the code, choose the video and draft this report; the labelling and the
final review were done by me. Pretrained model: YOLOv8m-pose (Ultralytics), used only for person boxes and keypoints.

Licence: MIT.
