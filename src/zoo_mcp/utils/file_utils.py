"""Publish completed files without replacing existing files."""

import os
import sys
from pathlib import Path


def publish_exclusive(temporary: Path, destination: Path) -> None:
    """Publish a closed file staged on the destination filesystem."""
    if sys.platform == "win32":
        # Windows rename is exclusive and works on volumes without hard links.
        os.rename(temporary, destination)
    else:
        os.link(temporary, destination)
