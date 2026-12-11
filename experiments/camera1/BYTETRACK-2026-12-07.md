# Camera 1 ByteTrack headcount experiment

ByteTrack reduced count changes by 22% on a two-minute clip and increased mean absolute headcount error on its eight reviewed frames. Keep the detector as the headcount baseline. This experiment measured current occupancy. ID swaps were acceptable and were excluded from scoring.

## Clip and method

Camera 1, November 26, 2026, approximately 19:24–19:26. The clip starts at zero-based source frame 36,000 in the 19:00–19:30 recording and contains 3,000 consecutive frames at 25 fps. Stream copying preserved the 1280 × 720 video. Decoded pixels at all eight reviewed frames matched their sampling-manifest SHA-256 hashes. This window was deliberately selected for crowding, reclining people, and changing headcount. The underlying annotations were reviewed from detector suggestions.

The Colab Tesla T4 ran Ultralytics 8.4.204 with PyTorch 2.15.0+cu132. Both methods used the same FP32 predictions from `data/best.pt` (SHA-256 `72090771008762e7adbe5d2d5f1c31d5136cd76cc8384bb2baba2a8a5e436344`), person class 0, 640 × 640 square input, built-in NMS IoU 0.70 and the project's second-pass hard NMS IoU 0.25.

The detector counted boxes scoring at least 0.15. ByteTrack used 0.15 for first-stage association and new tracks, 0.05 for the lower threshold, a 30-frame lost-track buffer, match threshold 0.8 and confidence-score fusion. Its displayed count included the active tracks returned for the current frame. A lost track could regain its ID within the buffer. The counter did not include lost tracks during that gap.

## Results

| Measure | Detector | ByteTrack |
|---|---:|---:|
| Count changes across 2,999 frame transitions | 766 | 600 |
| Brief dips lasting up to 5 frames | 231 | 189 |
| Exact headcount on reviewed frames | 4/8 | 3/8 |
| Mean absolute headcount error on reviewed frames | 0.875 | 1.375 |

A brief dip is a consecutive run of equal counts lasting at most 0.20 seconds, with a higher count immediately before and after. Changes and dips measure stability. Only the eight reviewed frames provide reference counts. Of 975 frames where the methods disagreed, ByteTrack counted fewer people in 925 and more people in 50.

| Clip time (s) | Reviewed | Detector | ByteTrack |
|---:|---:|---:|---:|
| 8.32 | 3 | 3 | 3 |
| 23.32 | 5 | 2 | 2 |
| 38.32 | 2 | 1 | 0 |
| 53.32 | 5 | 3 | 2 |
| 68.32 | 6 | 6 | 4 |
| 83.36 | 5 | 5 | 4 |
| 98.36 | 4 | 4 | 4 |
| 113.36 | 4 | 5 | 4 |

## Review artifacts

### Three-minute follow-up

[Watch the three-minute side-by-side replay locally](../../runs/camera1-nov26-1924-1927-review/comparison.mp4). The left panel shows detector boxes and the right panel shows active ByteTrack tracks. This CPU replay reproduced the saved Colab T4 summary on all 12 reference frames and all four aggregate metrics for each method. The H.264 export decoded to 4,500 frames at 25 fps.

The standard Camera 1 video evaluation now runs from 19:24 to 19:27. It covers 4,500 consecutive frames and 12 reviewed timestamps. The additional minute includes zipline rides around 2:21 and 2:39. The [evaluation checklist](../../docs/checklist.md) identifies the source and exact frame range. The local source clip SHA-256 is `d990043b19b3219bcff02f0cda178d34c99414aefbfa49af91709019616dbec3`. Decoded pixels matched the original reviewed frame hashes at all 12 timestamps.

The Colab Tesla T4 replay used one continuous ByteTrack instance and the two-minute experiment settings. The detector and ByteTrack respectively produced 1,137 and 890 count changes, 355 and 287 brief dips, and 8/12 and 6/12 exact reviewed counts. Mean absolute headcount errors were 0.58 and 1.00. In the added minute, the detector matched all four reviewed counts and ByteTrack matched three. At 2:08.36 the reference was three, the detector counted three and ByteTrack counted two.

The reviewer observed players disappearing on beanbag landings, especially while lying still, short tracking gaps during jumps, and merged people in crowds. Use these as recurring review cases. The prior [frame-level replay](NOV26-FAILURE-REVIEW.md) found seven of eight missed beanbag appearances had no plausible detector box even at confidence 0.03. At 0:23.32 a high-confidence foreground detection covered parts of two people and the second suppression pass removed a better box. For jump dropouts, the constant-velocity Kalman prediction makes sudden direction or speed changes a plausible association failure. Check candidate boxes and predicted overlap across the event to establish the cause for a specific player.

During a local replay of 1:57–2:11, the count dropped at 2:08.36 while the jumper on the left still had an active track. The person missing from the count was at the rear. YOLO returned a box at confidence 0.161. Its overlap with the tracker's predicted box was 0.897 IoU. ByteTrack multiplied overlap by confidence, giving 0.144, below the first association's required similarity of 0.20. The box's confidence placed it in the first association only. The track became active again at 2:08.52. This example shows how a person can disappear from the count even when the predicted position is accurate. The local diagnostic initialized a new tracker at 1:57.

With the current thresholds, detections scoring from 0.15 to just under 0.20 enter the first association but cannot match an existing track there, even at perfect overlap. Weaker detections above 0.05 and below 0.15 enter the second association and can match an active track on overlap alone. To isolate the effect on headcount, a future replay can change only `fuse_score` to `False` and score the same 12 frames and dropout events.

### Two-frame headcount hold with fusion off

Keep zero hold as the tracking baseline. In the standard three-minute replay, retaining a missing ID for two frames reduced brief dips by 30% and introduced one extra error at the 12 reviewed timestamps.

| Measure | Detector | Fusion off, zero hold | Fusion off, two-frame hold |
|---|---:|---:|---:|
| Exact reviewed counts | 8/12 | 7/12 | 6/12 |
| Mean absolute error in people | 0.58 | 0.75 | 0.83 |
| Brief count dips (up to five frames) | 355 | 179 | 125 |
| Count changes | 1,137 | 694 | 567 |

One fresh ByteTrack instance processed all 4,500 frames using the settings above with score fusion disabled. Both counters read the same active tracks. The two-frame counter counted each distinct ID seen in the current or previous two frames exactly once. Its decision used only observations available at that frame. The zero-hold counts matched the downloaded fusion-off Colab overlay on every frame, and the detector counts matched the earlier replay on every frame.

The hold changed 721 frames, adding 796 person-frames. It fully bridged 84 one-frame and 46 two-frame gaps between observations of the same ID. These totals describe tracker behavior. Occupancy accuracy was scored at the 12 reviewed timestamps, with additional visual checks around individual losses and exits.

- At 2:08.28–2:08.40 the same rear person alternated between IDs 226 and 230. The two-frame hold counted both IDs for four frames, including the reviewed frame at 2:08.36. Then it correctly held ID 226 through the two missing frames at 2:08.44 and 2:08.48. Across this event, zero hold undercounted by one for 0.08 seconds and the hold overcounted by one for 0.16 seconds.
- At 2:38.40 both counters showed four against three reviewed people. The extra active box was ID 262 at the rear platform. The zipline rider had a separate track. When ID 262 dropped out, the hold prolonged the overcount at 2:38.56 and 2:38.60.
- At the bottom-edge exit around 0:11.52, the held player remained partly visible for both extra frames. At 0:46.36–0:46.40 the hold retained a duplicate box on the foreground player who already had an active track. At 1:00.32 the hold briefly retained a visible person reclining on the beanbags, then expired while they remained visible.

For another short-gap experiment, use the rear-person ID switch and the two-person overlap at 1:45.00 as paired checks. A rule that suppresses a held duplicate should also preserve the count when two distinct people overlap.

[Watch the comparison (green active, amber held)](../../runs/camera1-short-gap-2f/comparison.mp4) · [Frame counts and IDs](../../runs/camera1-short-gap-2f/counts.csv) · [Summary](../../runs/camera1-short-gap-2f/summary.json)

### Conditional grace experiment (removed December 8)

The current viewer counts active tracks in each frame with score fusion off and zero hold.
The experimental viewer retained missing tracks for two frames. A newly appearing ID could
replace one held ID at 0.30 IoU or higher. It paired replacements by highest overlap first
and excluded neighbors that kept their IDs.

Replaying all 4,500 saved detector outputs through a fresh tracker reproduced the active
tracks. The displayed count matched the zero-hold count at all 12 reviewed timestamps
(7 exact, mean absolute error 0.75). Brief dips fell from 179 to 115 and count changes
from 694 to 534. The count stayed at four through the crossing at 1:45.00 and at three
through both the ID switch and the dropout at 2:08.28–2:08.52. At 2:38.56–2:38.60
the grace period still extended a false rear-platform track by two frames. The overlap
threshold was chosen using this clip. Performance on another recording remains unverified.

[Watch the displayed count](../../runs/camera1-displayed-grace/preview.mp4) · [Per-frame counts](../../runs/camera1-displayed-grace/counts.csv)

### Original two-minute run

The [Colab notebook](https://colab.research.google.com/drive/1922S2VYf8p9y_7IFE6qZXL5Ykauxq8e9) runs the two-minute comparison. The input bundle and one-off scripts are stored locally under `.scratch/bytetrack-nov26-1924/`. The downloaded outputs are under `runs/camera1-bytetrack-nov26-1924-colab/`: `comparison.mp4` shows the detector on the left and ByteTrack on the right, `counts.csv` contains one row per frame, and `summary.json` records metrics and runtime versions. The exported H.264 video decoded to exactly 3,000 frames and 120 seconds.
