# Camera 1 November 26 failure review

The person detector missed eight annotated appearances of people lying on the beanbags across frames 072, 098, 099, 100, and 101. The replay recovered one of the eight at confidence 0.03 with the second suppression pass enabled. Seven had no plausible box even at 0.03 with that pass disabled. Frames 099 and 100 show the same two people. The detector also returned no plausible box for a person lying on the mat in frames 066 and 067. Prioritize new footage of people lying or reclining on the beanbags and mats, including different orientations and degrees of visibility. Keep the current thresholds for the baseline comparison.

All 20 error frames reproduced the saved baseline boxes and per-frame scores, and the four replay settings reproduced the totals in the checklist. The replay used `data/best.pt`, person class, square 640-pixel input, CPU inference, and upstream NMS IoU 0.70. Matching is greedy and one-to-one at annotation IoU 0.50. The comparison also included crowded frames 106, 109, and 114, whose 16 annotated people all matched at baseline. Those frames contain no annotated people lying on the beanbags. “No plausible box” describes the candidates returned after upstream processing at confidence 0.03. [Checklist and replay totals](../../docs/checklist.md#baseline-and-replay-results)

## Baseline misses

Each of the 26 baseline misses appears once. The ten with usable replay boxes match the same ten people under the fully relaxed setting. Three recover with just confidence lowered, three with just the second pass disabled, and four require both changes. Suppression overlap is measured between predictions and annotation overlap is measured against the reviewed box.

| Finding | People | Evidence |
| --- | ---: | --- |
| No plausible returned box | 11 | Two beanbag appearances in 098, one in 072, two in 099, one in 100, one in 101, the person lying on the mat in 066 and 067, the low figure at the rear in 051, and the partly visible person by the beanbags at bottom right in 113. |
| Poor placement even with relaxed settings | 5 | 011 right, IoU 0.450. 057 top, an oversized box reached 0.305. 098 foreground, the merged box reached 0.408 for the second person. 115 zipline, 0.497. 120 blurred foreground, 0.274. |
| Low confidence only | 3 | 072 upper left scored 0.055 at IoU 0.682. 100 upper beanbags scored 0.046 at IoU 0.785. 110 center scored 0.059 at IoU 0.785. |
| Second NMS only | 3 | 015 top, 098 far left, and 102 far right had valid boxes scoring 0.302, 0.285, and 0.254. Their annotation IoUs were 0.807, 0.921, and 0.855. The boxes that beat them had poorer placement. |
| Low confidence and second NMS | 4 | 016 bottom, 024 right, 101 standing by the beanbags, and 102 far left had valid boxes scoring 0.090, 0.083, 0.135, and 0.033. Their annotation IoUs were 0.589, 0.800, 0.862, and 0.607. When admitted at 0.03, each was suppressed by the higher-scoring partial or misaligned box. |

Frame 098 shows why a crowded image can contain several distinct problems. The high-confidence foreground box covered parts of two people. Its overlap with the better far-left box was 0.354, enough to remove the better box. The merged box itself overlapped the two annotations by only 0.359 and 0.408. Neither beanbag annotation overlapped any returned candidate at 0.03.

## Baseline false boxes

| Frames | Boxes | Finding |
| --- | ---: | --- |
| 015, 016, 024 | 3 | Partial boxes on the intended people had annotation IoUs of 0.430, 0.442, and 0.486. |
| 056 | 1 | Extra box on the legs of an already matched person. |
| 098 | 1 | Merged foreground box covered parts of two people and matched neither annotation. |
| 101 | 2 | A legs-only box on the missed standing person and an extra face-and-hair box on an already matched person. |
| 102 | 2 | The far-left and far-right boxes landed on the intended people with annotation IoUs of 0.419 and 0.406. |
| 116 | 1 | Extra partial box on the already matched person at the top. The two people at the bottom were deliberately outside the reviewed labels. |

The local gallery under `.scratch/nov26-replay/index.html` shows the annotations, four operating points, and suppression evidence for each frame. The adjacent `evidence.json` contains the coordinates, confidence scores, assignments, and NMS decisions.
