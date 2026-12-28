# Retained mouse pose model

The general OFT/EPM checkpoint is `MouseTrackerV1/best.pt`, trained in the October 22 cloud experiment. It has one class (`mouse`) and nine keypoints, in the application's existing anatomical order. Select it in Tracker or Batch Predict and use 1280 input. The original export location was `h200zip/finetune/weights/best.pt`.

SHA-256: `fa5843c4f91d083282b29e118fbeec92d44ee39eeebde9b9b40aa5b6af3737c6`.

The binary is kept outside ordinary Git tracking. Download `best.pt` from the [v0.4.0 release](https://github.com/MatthewA570/mouse-pose-suite/releases/tag/v0.4.0) and save it at `MouseTrackerV1/best.pt`. Verify it with `shasum -a 256 MouseTrackerV1/best.pt`.

## Selection evidence

The saved [15-video comparison](video-overall.json) covered 522,359 frames. Untracked frames fell from 1,399 to 730 (47.82%), with 701 recovered frames and 32 newly untracked frames. These are coverage measurements, not manually validated positional accuracy. The [run manifest](video-run.json) records both model hashes and settings; [per-video results](video-summary.csv) preserve the individual totals.

The later fine-tune from `h200export3` was evaluated against this model on identical images at 1280 input. [Matched metrics](matched-metrics.json) and [production results](production-summary.json) preserve the measurements:

| Measure | Retained October 22 | Later fine-tune |
| --- | ---: | ---: |
| Validation pose mAP50–95 | 92.62% | 92.06% |
| Regression pose mAP50–95 | 81.27% | 80.82% |
| Validation matches with usable centers | 88/90 | 89/90 |
| Regression matches with usable centers | 151/151 | 139/151 |
| Empty images rejected, both splits | 35/35 | 35/35 |

The later model recovers one validation match but loses twelve regression matches. Its checkpoint hash is `e284a8d813d3af6e42706c8a674faf190a15ee033497410a432f4451d09de2ca`. The [paired center errors](paired-center-errors.json), [per-image results](production-per-image.csv), and [new failures](new-failures.csv) retain the supporting detail. Original checkpoint [training arguments](training-args.yaml) and [epoch results](training-results.csv) are also preserved; training-time metrics and the expanded matched evaluation use different datasets and should not be conflated.

## Limits and previous models

Usable centers can fall back to head landmarks. The [center-support audit](center-support-summary.json) and [saved video review](video-review-summary.json) record this limitation. On RAT1EPMD84, 638 of 18,130 saved frames use head fallback; support switches can create large center jumps. These findings do not validate speed, distance, or zone occupancy. Labels include model-assisted annotations and independent expert review remains pending.

The November side-view beam-walk pilot is a separate experiment. It improves that camera setup but missed its detection target and has not established general OFT/EPM performance. It does not replace this model.

The previous bundled checkpoint has SHA-256 `932f4eba4f295c1cb349bed8c7070908feb878b18afa488b3d203a85f1eade00`. Its binary remains in the original research workspace at `runs/new_video_split_20261022/rodent_finetune_20261022/weights/improved.pt`. Those research files are not included in the clean source repository. [Preservation hashes](provenance.json) identify the retained and cloud-export checkpoints. Saved cloud and local paths inside the evidence files are historical provenance, not required installation paths.
