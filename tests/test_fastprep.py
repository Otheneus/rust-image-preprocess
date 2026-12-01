import io

import numpy as np
import pytest
from PIL import Image

import fastprep
import reference

# One u8 step after normalisation is 1/255/std ~= 0.0175.
# 4:4:4 JPEG: IDCT rounding (zune-jpeg vs libjpeg-turbo) differs by <= 3 steps
# on ~1% of values, resize rounding by <= 2 steps on ~4%.
TOL = 0.06
# 4:2:0 JPEG: chroma upsampling differs between zune-jpeg and libjpeg-turbo by
# up to ~6 steps (see results/accuracy_420.txt).
TOL_420 = 0.12


def encode(arr, fmt="JPEG", mode=None, subsampling="4:4:4"):
    buf = io.BytesIO()
    img = Image.fromarray(arr, mode) if mode else Image.fromarray(arr)
    opts = {"quality": 92, "subsampling": subsampling} if fmt == "JPEG" else {}
    img.save(buf, fmt, **opts)
    return buf.getvalue()


def smooth(h, w, c=3, seed=0):
    """Photo-like image: smooth gradients plus a little noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    chans = [127 + 100 * np.sin(x / (7 + 3 * k) + y / (11 + k)) for k in range(c)]
    img = np.stack(chans, -1) + rng.normal(0, 6, (h, w, c))
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img[..., 0] if c == 1 else img


@pytest.mark.parametrize("h,w", [(200, 200), (50, 80), (480, 640), (300, 1000), (224, 224)])
def test_jpeg_matches_python(h, w):
    b = encode(smooth(h, w))
    out, ref = fastprep.from_bytes(b), reference.from_bytes(b)
    assert out.shape == (3, 224, 224) and out.dtype == np.float32
    assert out.flags.c_contiguous
    assert np.abs(out - ref).max() <= TOL


@pytest.mark.parametrize("h,w", [(200, 200), (480, 640)])
def test_420_jpeg_close_to_python(h, w):
    b = encode(smooth(h, w), subsampling="4:2:0")
    diff = np.abs(fastprep.from_bytes(b) - reference.from_bytes(b))
    assert diff.max() <= TOL_420 and diff.mean() < 0.01


def test_no_resize_is_bit_exact():
    # 224x224 lossless input: no resize, no lossy decode -> only the
    # normalisation runs, and the LUT reproduces numpy's float32 maths exactly.
    rng = np.random.default_rng(1)
    b = encode(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8), "PNG")
    np.testing.assert_array_equal(fastprep.from_bytes(b), reference.from_bytes(b))


def test_grayscale_and_rgba():
    gray = encode(smooth(150, 120, c=1), "JPEG", "L")
    rgba = encode(smooth(150, 120, c=4), "PNG", "RGBA")
    for b in (gray, rgba):
        assert np.abs(fastprep.from_bytes(b) - reference.from_bytes(b)).max() <= TOL


def test_batch_equals_singles_any_thread_count():
    imgs = [encode(smooth(100 + 13 * i, 160, seed=i)) for i in range(9)]
    singles = np.stack([fastprep.from_bytes(b) for b in imgs])
    for threads in (None, 1, 3):
        np.testing.assert_array_equal(fastprep.from_bytes_batch(imgs, threads=threads), singles)


def test_empty_batch():
    assert fastprep.from_bytes_batch([]).shape == (0, 3, 224, 224)


def test_bad_input_raises_with_index():
    good = encode(smooth(64, 64))
    with pytest.raises(ValueError, match="cannot decode"):
        fastprep.from_bytes(b"not an image")
    with pytest.raises(ValueError, match="image 1"):
        fastprep.from_bytes_batch([good, b"\xff\xd8\xff garbage", good])


def test_resize_u8_matches_pillow_within_two():
    img = smooth(333, 251)
    ours = fastprep.resize_u8(img).astype(int)
    pil = np.asarray(Image.fromarray(img).resize((224, 224), Image.BILINEAR)).astype(int)
    assert np.abs(ours - pil).max() <= 2
