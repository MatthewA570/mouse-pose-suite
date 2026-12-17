"""Configure Ultralytics before it reads its environment at import time."""
import hashlib
import os
from pathlib import Path

os.environ["ULTRALYTICS_SAFE_LOAD"] = "1"
os.environ["YOLO_AUTOINSTALL"] = "0"

RELEASE_MODEL = Path(__file__).resolve().parents[2] / "best.pt"
RELEASE_SHA256 = "fa5843c4f91d083282b29e118fbeec92d44ee39eeebde9b9b40aa5b6af3737c6"


def load_model(path):
    path = Path(path).expanduser().absolute()
    if not path.is_file():
        raise FileNotFoundError(f"Select a local model file: {path}")
    if path == RELEASE_MODEL or (RELEASE_MODEL.exists() and path.samefile(RELEASE_MODEL)):
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != RELEASE_SHA256:
            raise ValueError("Release model checksum mismatch. Store custom models outside MouseTrackerV1/best.pt.")

    from ultralytics import YOLO
    from ultralytics.nn import tasks
    from ultralytics.utils import checks

    # Older versions silently fall back to unrestricted loading.
    loader = getattr(tasks, "_SafeLoad", None)
    if checks.AUTOINSTALL or not getattr(tasks, "SAFE_LOAD", False) or not getattr(loader, "SUPPORTED", False):
        raise RuntimeError("Install the suite requirements and restart before importing Ultralytics.")
    return YOLO(str(path))
