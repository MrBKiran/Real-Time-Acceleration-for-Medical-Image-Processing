# Local run summary

- torch 2.11.0+cu128 (CUDA build 12.8), CUDA available: True, GPU: NVIDIA GeForce RTX 5050 Laptop GPU

## Pipeline (cuda, 5 angles, 256x128)

| stage | mean ms |
|---|---|
| beamform | 11.24 |
| motion | 10.27 |
| enhance | 0.9 |
| inference | 3.25 |
| sink | 0.35 |
| end_to_end | 26.01 |

End-to-end p95 28.5 ms; pipelined throughput 71.39 fps.
Motion: 0.1494 mm/frame (true 0.15).

## BUSI training (best epoch 22/22), validation pictures

- busi_dice: 0.631
- busi_iou: 0.549
- busi_acc: 0.828
- busi_balanced_acc: 0.858
- synthetic_dice: 0.969

## Test pictures (never used in training)

```
{
 "all_dice": 0.6034650948560568,
 "all_iou": 0.5216477955698474,
 "all_acc": 0.7692307692307693,
 "all_balanced_acc": 0.7793880837359097,
 "all_confusion": [
  [
   54,
   11,
   4
  ],
  [
   7,
   20,
   3
  ],
  [
   0,
   2,
   16
  ]
 ],
 "all_images": 117,
 "with_lesion_dice": 0.5717838768040164,
 "with_lesion_iou": 0.4750900352533207,
 "with_lesion_images": 99
}
```
- eval_segmentation_model: cross-simulator Dice (enhanced) 0.971, detections/frame 3.08
- eval_busi_model: cross-simulator Dice (enhanced) 0.967, detections/frame 3.00

## CNN vs transformer

| model | params | in-dist Dice | cross-sim Dice | ms/frame |
|---|---|---|---|---|
| unet | 121,033 | 0.975 | 0.959 | 2.36 |
| transformer | 189,409 | 0.968 | 0.957 | 3.11 |

## Steps

- pipeline: OK (9.1 s)
- benchmark: OK (23.5 s)
- train_busi: OK (324.8 s)
- eval_segmentation_model: OK (8.9 s)
- eval_busi_model: OK (9.1 s)
- compare_models: OK (18.7 s)
- convert_zenodo: OK (85.3 s)
- pipeline_zenodo: OK (12.2 s)
