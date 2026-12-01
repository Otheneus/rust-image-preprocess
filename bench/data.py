"""Load benchmark images: real JPEGs from the Face-Age-10K parquet, or a folder."""

import os
from pathlib import Path

DEFAULT_PARQUET = os.path.expanduser("~/data/faceage/0000.parquet")


def load_images(n: int, source: str = DEFAULT_PARQUET) -> list[bytes]:
    p = Path(source)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
        out = [f.read_bytes() for f in files[:n]]
    else:
        import pyarrow.parquet as pq

        col = pq.read_table(p, columns=["image"]).column("image").slice(0, n)
        out = [row["bytes"] for row in col.to_pylist()]
    if not out:
        raise SystemExit(f"no images found in {source}")
    return out
