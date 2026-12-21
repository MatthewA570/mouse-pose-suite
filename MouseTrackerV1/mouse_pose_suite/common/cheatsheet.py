GLOBAL_SHORTCUTS = [
    ("Ctrl+Tab", "Next tool"),
    ("Ctrl+Shift+Tab", "Previous tool"),
    ("F1", "Show keyboard cheat sheet"),
    ("Ctrl+L", "Open/focus Logs"),
    ("Ctrl+`", "Toggle Logs"),
    ("Ctrl+Q", "Quit"),
]
TRACKER_SHORTCUTS = {
    "Playback": [
        ("Space", "Play / Pause"),
        ("A / D", "Step ±1 frame"),
        ("Shift+A / Shift+D", "Step ±10 frames"),
        ("I / O", "Set In / Out"),
    ],
    "Preview": [("P", "Pose detail"), ("Alt + drag", "Pan when zoomed")],
    "Zones": [("Delete", "Delete selected zone"), ("Ctrl+G", "Group selection")],
}
BATCH_PREDICT_SHORTCUTS = {
    "Run": [("Ctrl+Enter", "Start predict"), ("Ctrl+.", "Stop"), ("Ctrl+L", "Open Logs")]
}
LABEL_EDITOR_SHORTCUTS = {
    "Frame navigation": [
        ("A / D", "Previous / next frame"),
        ("Shift+A / Shift+D", "±10 frames"),
        ("Q / E", "Previous / next item"),
    ],
    "Edit mode": [
        ("Tab", "VIEW ↔ EDIT"),
        ("M", "Place Mouse Wizard"),
        ("V", "Copy previous frame"),
        ("G", "Ghost previous frame"),
        ("R", "Revert frame"),
    ],
    "Save / Undo": [("Ctrl+S", "Save"), ("Ctrl+Z", "Undo"), ("Ctrl+Shift+Z", "Redo")],
}
QUALITY_CHECK_SHORTCUTS = {
    "Navigation": [("A / D, ← / →", "Previous / next image"), ("Home / End", "First / last")],
    "Review": [
        ("Space", "Toggle Reviewed"),
        ("Delete", "Delete current JSON record"),
        ("Ctrl+S", "Save JSON"),
    ],
    "View": [
        ("B", "Boxes"),
        ("S", "Skeleton"),
        ("H", "HUD"),
        ("L", "Labels"),
        ("E", "Edit mode"),
        ("G", "Go to"),
    ],
}
DATASET_MERGE_SHORTCUTS = {"Run": [("Ctrl+Enter", "Start merge")]}
