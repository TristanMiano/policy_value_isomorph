"""Group the scientific records into lossless, independently downloadable archives."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from ix_extension_data import GAMES, OUT


def shard(game: str, group: int) -> Path:
    first = 1 if group < 100 else 100 + 16 * ((group - 100) // 16)
    last = 5 if first == 1 else first + 15
    return OUT / "records" / game / f"{first:03d}-{last:03d}.zip"


def read_record(path: Path):
    """Use the local experiment cache if present, otherwise read the released archive."""
    if path.exists():
        return np.load(path)
    game, group, *suffix = path.relative_to(OUT).parts
    with ZipFile(shard(game, int(group[1:]))) as archive:
        payload = archive.read("/".join([group, *suffix]))
    return np.load(BytesIO(payload))


def pack(game: str, groups: list[int]) -> None:
    """Store exact NPZ bytes. Their inner members are already compressed."""
    dest = shard(game, groups[0])
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".part.zip")
    arms = ["sampled", "exact"] if game == "tictactoe" else ["sampled"]
    records = ["checks.npz", "collection.npz"]
    for arm in arms:
        records.extend(f"{arm}/{name}.npz" for name in ["group", "source_diagnostics"])
        if game == "tictactoe":
            records.append(f"{arm}/enumerated.npz")
    with ZipFile(tmp, "w", compression=ZIP_STORED) as output:
        for b in groups:
            # Both example groups are distributed as ordinary directories.
            if b in (1, 100):
                continue
            for name in records:
                member = f"b{b:03d}/{name}"
                output.write(OUT / game / member, arcname=member)
    with ZipFile(tmp) as check:
        if check.testzip() is not None:
            raise ValueError(f"Damaged archive: {tmp}")
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("first", type=int)
    p.add_argument("last", type=int)
    a = p.parse_args()
    for game in GAMES:
        buckets = {}
        for group in range(a.first, a.last + 1):
            buckets.setdefault(shard(game, group), []).append(group)
        for path, ids in buckets.items():
            first, last = (int(n) for n in path.stem.split("-"))
            if ids != list(range(first, last + 1)):
                raise ValueError(
                    "Provide complete 16-group archives or the whole five-group pilot"
                )
            pack(game, ids)
