"""Read a text file from a UC Volume (reusable across tabs).

Thin FastAPI layer over :mod:`app.services.volume_io`. Powers the "Read from
Volume" control — load an antigen/motif PDB, a FASTA, etc. from a ``/Volumes/``
path instead of pasting it. The app service principal's existing UC volume-read
grants apply; this adds no new permissions and nothing in any dispatch path.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.auth import CurrentUserDep
from app.services.volume_io import VolumeReadError, read_volume_text

router = APIRouter(prefix="/api/volume", tags=["volume"])


class VolumeReadRequest(BaseModel):
    path: str = Field(..., min_length=1)


class VolumeReadResponse(BaseModel):
    path: str
    filename: str
    size_bytes: int
    content: str


@router.post("/read_text", response_model=VolumeReadResponse)
def volume_read_text(payload: VolumeReadRequest, _: CurrentUserDep) -> VolumeReadResponse:
    """Return the UTF-8 text content of a UC Volume file."""
    try:
        content, size = read_volume_text(payload.path)
    except VolumeReadError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    return VolumeReadResponse(
        path=payload.path,
        filename=payload.path.rstrip("/").split("/")[-1],
        size_bytes=size,
        content=content,
    )
