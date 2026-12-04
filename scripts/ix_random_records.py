"""Read and package the independent replication without requiring unpacked caches."""

from io import BytesIO
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np


def shard(path: Path) -> Path | None:
    group = int(path.stem[1:])
    if not 148 <= group <= 371:
        return None
    first = 148 + (group - 148) // 16 * 16
    return path.parent / f"{first:03d}-{first + 15:03d}.zip"


def available(path: Path) -> bool:
    archive = shard(path)
    return path.is_file() or (archive is not None and archive.is_file())


def read_group(path: Path):
    if path.is_file():
        return np.load(path)
    archive = shard(path)
    if archive is None:
        raise FileNotFoundError(path)
    with ZipFile(archive) as zipped:
        return np.load(BytesIO(zipped.read(path.name)))


def pack(directory: Path, first: int) -> None:
    paths = [directory / f"b{group:03d}.npz" for group in range(first, first + 16)]
    archive = shard(paths[0])
    if archive is None or archive.stem != f"{first:03d}-{first + 15:03d}":
        raise ValueError("Expected a complete sixteen-group replication archive")
    if archive.exists():
        with ZipFile(archive) as zipped:
            if (
                zipped.namelist() != [p.name for p in paths]
                or zipped.testzip() is not None
            ):
                raise ValueError(f"Invalid existing archive {archive}")
            for p in paths:
                if p.exists() and zipped.read(p.name) != p.read_bytes():
                    raise ValueError(f"Existing archive disagrees with {p}")
        return
    tmp = archive.with_suffix(".part.zip")
    with ZipFile(tmp, "w", compression=ZIP_STORED) as zipped:
        for p in paths:
            zipped.write(p, arcname=p.name)
    with ZipFile(tmp) as zipped:
        for p in paths:
            if zipped.read(p.name) != p.read_bytes():
                raise ValueError(f"Archived records differ for {p}")
    tmp.replace(archive)


if __name__ == "__main__":
    from ix_random_control import OUT, GAMES

    for game in GAMES:
        for first in range(148, 372, 16):
            pack(OUT / "records" / game, first)
