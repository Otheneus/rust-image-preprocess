"""Where does the time go? Per-stage breakdown of the Python stage and the Rust one.

    python bench/profile_python.py [--n 500] [--source PATH]
"""

import argparse
import io
import time

import numpy as np
from PIL import Image

import fastprep
from common import save, upscale_set
from data import DEFAULT_PARQUET, load_images
from reference import MEAN, SIZE, STD


def python_stages(images):
    names = ["decode", "convert RGB", "resize", "to float /255", "normalize", "HWC->CHW copy"]
    t = dict.fromkeys(names, 0.0)
    for b in images:
        t0 = time.perf_counter()
        img = Image.open(io.BytesIO(b)); img.load()
        t1 = time.perf_counter()
        img = img.convert("RGB")
        t2 = time.perf_counter()
        img = img.resize((SIZE, SIZE), Image.BILINEAR)
        t3 = time.perf_counter()
        x = np.asarray(img, dtype=np.float32) / 255.0
        t4 = time.perf_counter()
        x = (x - MEAN) / STD
        t5 = time.perf_counter()
        np.ascontiguousarray(x.transpose(2, 0, 1))
        t6 = time.perf_counter()
        for k, a, z in zip(names, (t0, t1, t2, t3, t4, t5), (t1, t2, t3, t4, t5, t6)):
            t[k] += z - a
    return {k: v / len(images) * 1e6 for k, v in t.items()}


def rust_stages(images):
    decoded = [np.asarray(Image.open(io.BytesIO(b)).convert("RGB")) for b in images]

    def per_image(fn, items):
        t0 = time.perf_counter()
        for it in items:
            fn(it)
        return (time.perf_counter() - t0) / len(items) * 1e6

    full = min(per_image(fastprep.from_bytes, images) for _ in range(3))
    dec_res = min(per_image(fastprep.decode_resize_u8, images) for _ in range(3))
    res = min(per_image(fastprep.resize_u8, decoded) for _ in range(3))
    return {
        "decode": dec_res - res,
        "resize": res,
        "normalize + CHW (fused)": full - dec_res,
    }


def table(title, stages):
    total = sum(stages.values())
    lines = [title, f"  {'stage':<26}{'us/img':>10}{'share':>8}"]
    for k, v in stages.items():
        lines.append(f"  {k:<26}{v:>10.1f}{v / total:>8.0%}")
    lines.append(f"  {'total':<26}{total:>10.1f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--source", default=DEFAULT_PARQUET)
    a = ap.parse_args()
    small = load_images(a.n, a.source)
    large = upscale_set(small[:100])
    sets = {"200x200 (Face-Age-10K)": small, "1024x1024 (re-encoded, q90)": large}

    data, out = {}, []
    for label, imgs in sets.items():
        python_stages(imgs[:20])  # warm-up
        py = min((python_stages(imgs) for _ in range(3)), key=lambda d: sum(d.values()))
        rs = rust_stages(imgs)
        data[label] = {"python": py, "rust": rs}
        out += [f"== {label}, {len(imgs)} images, single thread ==",
                table("Python (Pillow + NumPy)", py), table("Rust", rs), ""]
    save("profile", data, "\n".join(out))


if __name__ == "__main__":
    main()
