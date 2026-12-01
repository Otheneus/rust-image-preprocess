import io
import json
import time
from pathlib import Path

from PIL import Image

RESULTS = Path(__file__).resolve().parent.parent / "results"


def upscale_set(images: list[bytes], side: int = 1024, quality: int = 90) -> list[bytes]:
    """Re-encode images at side x side, to stand in for phone-camera uploads."""
    out = []
    for b in images:
        buf = io.BytesIO()
        Image.open(io.BytesIO(b)).convert("RGB").resize((side, side), Image.BICUBIC).save(
            buf, "JPEG", quality=quality
        )
        out.append(buf.getvalue())
    return out


def timeit(fn, repeat: int = 5) -> float:
    """Best wall time of `repeat` runs, seconds."""
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def save(name: str, data: dict, text: str) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=2))
    (RESULTS / f"{name}.txt").write_text(text)
    print(text)
