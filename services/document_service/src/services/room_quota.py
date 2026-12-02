"""Per-room storage quotas (service layer): file count and total bytes of a room folder.

Used before every write that creates or grows a file (Markdown save, Markdown create,
PDF conversion output). Raises specific exceptions; the router maps them to HTTP codes
(409 for too many files, 413 for too many bytes), so no HTTP concerns live here.

Limits are env vars read at call time (safe int parse, invalid values fall back to the
default):
- ``MAX_FILES_PER_ROOM`` (default 500): number of ``.md`` files in a room.
- ``ROOM_STORAGE_MAX_BYTES`` (default 52428800 = 50 MiB): total bytes in the room folder,
  PDFs included.

Why a full scan: the folder is small (capped by these limits) and a scan is simpler and
safer than a counter that can drift from the disk. Cost is O(files) per write.
"""

from __future__ import annotations

import os
from pathlib import Path

from shared.logger import get_logger

logger = get_logger("document-service")

DEFAULT_MAX_FILES_PER_ROOM = 500
DEFAULT_ROOM_STORAGE_MAX_BYTES = 52_428_800


class RoomQuotaError(Exception):
    """Base class for a refused write because of a room quota."""


class RoomFileLimitError(RoomQuotaError):
    """The room already holds the maximum number of ``.md`` files (router maps to 409)."""


class RoomStorageLimitError(RoomQuotaError):
    """The write would push the room folder past its byte limit (router maps to 413)."""


def _env_int(name: str, default: int) -> int:
    """Return a positive int from the environment, or ``default`` if unset/invalid."""
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


def max_files_per_room() -> int:
    """Return the ``.md`` file cap per room (``MAX_FILES_PER_ROOM``)."""
    return _env_int("MAX_FILES_PER_ROOM", DEFAULT_MAX_FILES_PER_ROOM)


def room_storage_max_bytes() -> int:
    """Return the byte cap per room folder (``ROOM_STORAGE_MAX_BYTES``)."""
    return _env_int("ROOM_STORAGE_MAX_BYTES", DEFAULT_ROOM_STORAGE_MAX_BYTES)


def room_usage(room_root: Path) -> tuple[int, int]:
    """Return ``(total_bytes, md_file_count)`` for everything under ``room_root``.

    Symlinks are not followed, so a link cannot make the scan count files outside the room.
    """
    total_bytes = 0
    md_count = 0
    for path in room_root.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        total_bytes += path.stat().st_size
        if path.suffix.lower() == ".md":
            md_count += 1
    return total_bytes, md_count


def enforce_room_quota(
    room_root: Path,
    target: Path,
    new_bytes: int,
) -> None:
    """Raise if writing ``new_bytes`` to ``target`` would exceed a room limit.

    Overwriting an existing file replaces its old size and does not count as a new file,
    so a user can always edit a file that already exists at the limit.

    Args:
        room_root: The room's folder (the quota scope).
        target: Path being written. If it already exists as a file it is an overwrite.
        new_bytes: Size in bytes of the content that will be written.

    Raises:
        RoomFileLimitError: ``target`` is a new file and the room is at the file cap.
        RoomStorageLimitError: The room would exceed its byte cap after the write.
    """
    total_bytes, md_count = room_usage(room_root)
    exists = target.is_file()
    old_bytes = target.stat().st_size if exists else 0

    if not exists and md_count + 1 > max_files_per_room():
        logger.warning("Write refused: reason=room_file_limit chat_room=%s", room_root.name)
        raise RoomFileLimitError("This room has reached the maximum number of files.")

    projected = total_bytes - old_bytes + new_bytes
    if projected > room_storage_max_bytes():
        logger.warning("Write refused: reason=room_storage_limit chat_room=%s", room_root.name)
        raise RoomStorageLimitError("This room has reached its storage limit.")
