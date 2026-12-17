# Posture Estimation of a Person

Point it at a video and it finds every person, draws their skeleton, and says whether each one is **standing, sitting,
lying down, bending or squatting**, with a confidence score. Built as an assignment for Detect Technologies.

![Sitting and lying exercises](docs/lying_sitting.jpg)
![Bending](docs/bending.jpg)

## The one rule of the assignment
We aren't allowed to use a pretrained posture or action model to produce the labels. So the pretrained YOLOv8-pose model
only does two jobs: find people and find their 17 body keypoints. The decision "which posture is this?" is **our own
rule-based Python** (`classify_posture` in `main.py`), built from things like torso angle, knee bend, hip height and
whether the feet sit under the hips.

## How honest are the results?
We labelled 590 people ourselves (a small browser tool, `annotate.py`, hides the model's guesses so we couldn't copy them)
and ran `evaluate.py`:

| Class | Count | Precision | Recall | F1 |
|---|---|---|---|---|
| Standing | 415 | 0.92 | 0.95 | 0.93 |
| Bending | 85 | 0.98 | 0.62 | 0.76 |
| Sitting | 52 | 0.45 | 0.52 | 0.48 |
| Lying down | 32 | 1.00 | 0.22 | 0.36 |
| Squatting | 6 | 0.13 | 0.50 | 0.20 |

**Overall accuracy 81.7%.** It runs at **12 FPS** on an Apple M5 (1080p, GPU).

It's good at standing and bending, and clearly weak on lying down (people mid sit-up read as "sitting") and on telling
sitting from squatting without a seat to look at. Squatting has only 6 examples, so ignore its numbers. The rules were
set by eye on this same video, and the labelled set deliberately over-samples hard moments, so treat 81.7% as
optimistic. The full write-up, failure timestamps and confusion matrix are in [REPORT.md](REPORT.md) and `outputs/`.

## Run it
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py     # -> outputs/posture_output.mp4, predictions.csv, performance.txt
```
The test video (`videos/input_video_original.webm`) is included. The annotated output video is 184 MB, so it isn't in the repo;
`main.py` regenerates it in about 4 minutes.

Want to label your own ground truth? `python annotate.py`, then `cd outputs && python -m http.server 8000` and open
`annotate.html` (press 1-5 per person). Save the CSV as `outputs/ground_truth.csv` and run `python evaluate.py`.

## The video
"U.S. Soldiers participate in Physical Training Assessment during Basic Leadership Course", U.S. Army 105th MPAD,
video by Pfc. Jolene Cintron (DVIDS 250328-A-FO268-6313). Tagged public domain on
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:U_S_Soldiers_participate_in_Physical_Training_Assessment_during_Basic_Leadership_Course_(957149).webm).

## Limitations
No tracking (person ids only count within a frame), no seat detection, "Unknown" when shoulders/hips aren't visible, and
confidence is a heuristic score, not a calibrated probability.

Licence: MIT. AI tool usage is disclosed in REPORT.md.
