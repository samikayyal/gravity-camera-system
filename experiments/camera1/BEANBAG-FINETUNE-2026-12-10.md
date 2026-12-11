# Camera 1 beanbag fine-tune

Keep `data/best.pt` as the default. The candidate recovered two of eight known missed appearances of reclining people in the November 26 diagnostic set. It also added eight false boxes and rarely boxed either reclining person during the 15-second video example.

The Tesla T4 run completed 50 epochs in 1.012 hours. It started from the current YOLO26s detector, added the 18 human-labeled landing frames once to the previous 707 training images, and selected a checkpoint on the original 51 validation images. The result archive's manifest matched the submitted training manifest byte for byte. Both checkpoint checksums matched the training completion record. Peak validation mAP50–95 was 0.54888 at epoch 43. [Colab notebook](https://colab.research.google.com/drive/1zW3vzpV0JT1rNEjP_x_Fzu02a5O2ur0a)

Both detectors used 640-pixel square input, person class 0, confidence 0.15, built-in NMS IoU 0.70 and second-pass NMS IoU 0.25. Stills were scored with one-to-one matching at IoU 0.50. The November 26 recording was held out of training. Its labels were reviewed from model suggestions and its failures have informed multiple experiments.

| November 26, 120 reviewed stills | Current | Fine-tuned |
|---|---:|---:|
| Matched / missed people | 213 / 26 | 226 / 13 |
| False boxes | 9 | 17 |
| Recall | 89.1% | 94.6% |
| Precision | 95.9% | 93.0% |
| F1 | 92.4% | 93.8% |
| Correct headcounts | 106 | 105 |
| Known beanbag misses recovered | 0/8 | 2/8 |

The recovered appearances were person 1 in still 072 and person 5 in still 100. The fine-tuned detector matched the landing subject on 18/18 added training images, up from 9/18. [Still scores](../../runs/camera1-beanbag-725-finetune-20261210T162434Z/stills-summary.json)

The paired GPU replay used all 4,500 frames of the standard 19:24–19:27 clip at 25 fps. Both panels show detector outputs. Correct headcounts at the 12 reviewed timestamps went from 8 to 6, with mean absolute count error of 0.58 for both. At 0:38.32 neither detector boxed either reclining person. At 0:53.32 the candidate picked up one. Across those 376 frames, predicted boxes overlapped the two people's interpolated reference boxes in 4 and 1 frames respectively for the candidate, and 0 and 0 for the current model. Only the endpoints have reviewed labels, so those intermediate counts approximate visibility. [Play the comparison](../../runs/camera1-beanbag-725-finetune-20261210T162434Z/held-out-comparison.mp4) · [Video scores](../../runs/camera1-beanbag-725-finetune-20261210T162434Z/held-out-clip-summary.json)
