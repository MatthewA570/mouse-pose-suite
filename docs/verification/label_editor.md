# Label Editor

Correct pose annotations in a project.

## Sub-features

Open Project, Place Mouse Wizard, Save All, hand off to Quality Check.

## How to get to it (user POV)

Select Label Editor in the top bar.

## Driving it with control.py

Preconditions: Use a disposable copy of an annotation project for edits.

Run the tabs check and inspect label_editor.png for Open Project and Place Mouse Wizard. From MouseTrackerV1 run `python -m pytest tests/test_label_editor_wizard.py`. For persistence, edit one landmark, save, reopen and check that exact frame.

## Gotchas

Opening the tab does not test saving. Avoid saving over original annotations.
