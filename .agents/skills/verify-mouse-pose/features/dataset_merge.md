# Dataset Merge

Combine project items into a flat dataset.

## Sub-features

Select project and output folders, then Start Merge.

## How to get to it (user POV)

Use Dataset Merge in the top bar or Send to Dataset Merge in Quality Check.

## Driving it with control.py

Preconditions: Use a disposable project and a new destination outside the source tree.

Run the tabs check and inspect dataset_merge.png for Start Merge. From MouseTrackerV1 run `python -m pytest tests/test_safe_io.py` for path protection and scaling. For a live merge, browse to both folders, start the merge and reconcile output images, annotations and split lists with the input.

## Gotchas

The tab check does not write a dataset. Check for duplicate filenames and scaled coordinates when verifying a merge.
