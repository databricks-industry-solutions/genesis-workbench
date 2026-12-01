"""Shared helper: read a text file from a UC Volume via the Files API.

The Apps sandbox blocks direct ``open('/Volumes/...')``, so reads go through the
Databricks SDK Files API — the same pattern as ``alphafold.py`` / ``teddy.py``
downloads. Reusable across tabs (antigen PDB, motif PDB, FASTA, …): see the
``POST /api/volume/read_text`` route and the ``ReadFromVolume`` React control.

Relies on the app service principal's existing UC volume-read grants (provisioned
by the core deploy) — no new permissions.
"""
from __future__ import annotations

from databricks.sdk import WorkspaceClient

# Guard rails: only UC Volume paths, and cap the size so a stray huge/binary file
# can't blow up the app container or the browser preview. 8 MB is generous for
# PDB/CIF/FASTA/VCF-header text.
MAX_BYTES = 8 * 1024 * 1024


class VolumeReadError(Exception):
    """Carries a user-safe message for a bad path / too-large / missing / binary file."""


def read_volume_text(path: str) -> tuple[str, int]:
    """Return ``(text_content, size_bytes)`` for a UTF-8 text file on a UC Volume.

    Raises :class:`VolumeReadError` (user-safe message) for a non-``/Volumes/``
    path, a missing/unreadable file, an oversized file, or non-UTF-8 content.
    """
    p = (path or "").strip()
    if not p.startswith("/Volumes/"):
        raise VolumeReadError("Path must be a UC Volume path starting with /Volumes/.")
    try:
        response = WorkspaceClient().files.download(p)
        raw = response.contents.read()
    except Exception as e:  # noqa: BLE001 — surface a clean message to the UI
        raise VolumeReadError(f"Could not read {p}: {e}") from e
    if len(raw) > MAX_BYTES:
        raise VolumeReadError(
            f"File is {len(raw) // (1024 * 1024)} MB, over the "
            f"{MAX_BYTES // (1024 * 1024)} MB limit for this reader."
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise VolumeReadError("File is not UTF-8 text (binary files are not supported).") from e
    return text, len(raw)
