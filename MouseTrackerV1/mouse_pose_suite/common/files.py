from contextlib import contextmanager
import os
from pathlib import Path
import tempfile


def reject_link(path):
    if path.is_symlink() or path.resolve() != path.absolute():
        raise ValueError(f"Unexpected linked path: {path}")
    return path


@contextmanager
def atomic_text(path):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
