# fastprep: Rust rewrite of an image-preprocessing hot path

`fastprep` is a Rust rewrite of the preprocessing stage from
[age-model-serving](https://github.com/Otheneus/age-model-serving), called from Python through PyO3.
That stage turns an uploaded JPEG into the ImageNet-normalised `float32 [3, 224, 224]`
tensor the ResNet-50 age model takes. It's a drop-in replacement:

```python
# before: from app.preprocess import from_bytes
from fastprep import from_bytes           # bytes -> np.float32 [3, 224, 224]
from fastprep import from_bytes_batch     # list[bytes] -> [N, 3, 224, 224], parallel
```

## Results

All numbers are from an i9-13900H (20 threads) under WSL2, Python 3.12, Pillow 13, and NumPy 2.5.
"200×200" means real Face-Age-10K JPEGs. "1024×1024" means the same faces re-encoded at q90 to
stand in for phone uploads. Raw output is in [`results/`](results).

| | 200×200 | 1024×1024 |
|---|---|---|
| single-image latency, median (Python → Rust) | 2623 → 627 µs, **4.2× faster** | 11.3 → 3.3 ms, **3.5× faster** |
| throughput, 1 thread | 335 → 1214 img/s (3.6×) | 85 → 290 img/s (3.4×) |
| throughput, Rust on 20 threads vs Python on 1 | **24.8×** (8328 img/s) | **21.2×** (1815 img/s) |
| throughput, Rust vs Python thread pool (both 20 threads) | 6.7× | 4.2× |
| peak memory, batch of 64 (Rust 1 thread) | 73.6 → 36.7 MB, **50% less** | 71.3 → 39.1 MB, **45% less** |
| model top-1 agreement (fp32 ONNX, 2000 images) | **100%** | 99.9% on 4:2:0 JPEGs |

## Profiling: where the Python version spends its time

[`bench/profile_python.py`](bench/profile_python.py) times each line of the original function
([`bench/reference.py`](bench/reference.py)), averaged over 500 images on one thread:

```
200x200                      Python   share     Rust
  decode                    1320 us     51%   422 us
  convert RGB                 23 us      1%
  resize                     431 us     17%   124 us
  to float /255              163 us      6%  \
  normalize (x-mean)/std     571 us     22%   } 102 us  (one fused pass)
  HWC->CHW copy               63 us      2%  /
  total                     2571 us           647 us
```

What the profile shows:

1. **A third of the time is NumPy arithmetic on a 150k-element array.** `(x - MEAN) / STD`
   broadcasts a `(3,)` vector over the last axis of an `(H, W, 3)` array. NumPy's inner loop then
   runs over that length-3 axis, so each "vectorised" op does 50k tiny loops. It also creates a
   new 600 KB temporary per operator: `/255`, `-mean`, `/std`, and the transpose copy, four in
   all.
2. **Decode is half the time.** On these high-bitrate 4:4:4 JPEGs, zune-jpeg decodes about
   3× faster than Pillow's libjpeg-turbo path.
3. **Resize** for the upscale case is mostly Pillow's per-call overhead plus a separate
   `convert("RGB")` copy.
4. **The GIL.** The server runs `from_bytes` in a thread pool. Pillow releases the GIL inside
   decode and resize, but the NumPy part and all the Python glue hold it. A 20-thread pool only
   reaches 3.7× on 200×200 images.

## What the Rust version does differently

[`src/lib.rs`](src/lib.rs), about 200 lines:

- **One fused pass replaces four NumPy passes.** There are only 256 possible input bytes per
  channel, so `(v/255 - mean[c]) / std[c]` is precomputed into a 3×256 lookup table. The same
  float32 operations run in the same order as NumPy, so the result is bit-identical for equal
  input. Each resized pixel is looked up once and written straight into the CHW output.
  That makes it 1 pass instead of 4, and 0 temporaries instead of 4.
- **The resize uses the same filter, with SIMD.**
  [`fast_image_resize`](https://crates.io/crates/fast_image_resize) does a convolution resize
  with Pillow's antialiased BILINEAR filter (triangle support that scales with the downscale
  factor), using AVX2 at runtime. The `Resizer` and its scratch buffers are thread-local and
  reused between calls.
- **The decode uses `image`'s pure-Rust zune-jpeg decoder.** There's no C dependency, so
  building it only needs `cargo`.
- **The GIL is released for the whole call** (`py.detach`). `from_bytes_batch` spreads images
  over a rayon pool and writes each result directly into its slice of one preallocated
  `[N, 3, 224, 224]` array. The Python version builds a list of N arrays and then copies them
  with `np.stack`, so it needs 2× the output memory. That copy accounts for most of the 50%
  memory saving.
- **Zero-copy hand-off.** The output `Vec<f32>` becomes the NumPy array's buffer
  (`into_pyarray`) and isn't copied back.

## Trade-offs

- **Not bit-exact.** Each difference was measured with
  [`bench/accuracy.py`](bench/accuracy.py), which feeds the same decoded pixels in to isolate
  decode from resize:
  - *Resize.* `fast_image_resize` uses lower-precision fixed-point weights than Pillow, so 4.3%
    of output values differ by 1–2 levels.
  - *Decode, 4:4:4 JPEG.* This is the dataset's format, and the decoded pixels were identical to
    Pillow's on all 2000 images. On other 4:4:4 JPEGs, IDCT rounding differs by 1–3 levels on
    about 1% of values.
  - *Decode, 4:2:0 JPEG* (typical camera output). zune-jpeg's chroma upsampling isn't identical
    to libjpeg-turbo's "fancy upsampling": 17% of values differ, mean 0.19 levels, max 6.
  - *Effect on the model.* Top-1 agreement was 100% on the dataset's JPEGs and 99.9% on 4:2:0
    re-encodes (2 of 2000 predictions flipped). Accuracy was 96.5% vs 96.4%; the 2000 images are
    from the training shard, so the agreement is what matters here, not the absolute number.
    The age model was trained with Pillow preprocessing, so it should be re-validated before
    swapping, as was done here.
  - *If exact parity matters,* you could swap zune-jpeg for libjpeg-turbo (the `turbojpeg`
    crate) and write a Pillow-exact separable resampler. That would cost a C build dependency,
    and the resize would lose some speed by not using SIMD.
- **Parallelism costs memory.** With 20 threads, 20 large images are decoded at once. For
  1024×1024 inputs, peak memory for a batch of 64 is 79 MB vs Python's 71 MB, compared with
  39 MB on 1 thread. The `threads=` argument bounds this.
- **Scaling flattens on big images.** Going from 8 to 20 threads only adds 9% (1664 → 1815
  img/s) at 1024×1024. The 13900H has 6 P-cores and 8 E-cores, and decoding large images is
  limited by memory bandwidth. On 200×200 images it scales further (6612 → 8328).
- **Decode is now the bottleneck** (65–72% of Rust time). The next step, if this were going to
  production for large uploads, is JPEG DCT-domain downscaling (decode at 1/2 or 1/4 size, like
  Pillow's `draft()`). It would be several times faster again, but it changes the pixels, so it
  needs the same accuracy check.
- **Measuring single-image memory is approximate.** The difference is under a page-cache's worth
  of RSS, so the batch numbers are the ones to trust. Memory is measured in a fresh subprocess
  with `MALLOC_MMAP_THRESHOLD_=65536`, which gives every buffer over 64 KB its own mmap and
  makes peak RSS track live buffers.

## Build and run

```bash
# needs Rust (rustup) and Python >= 3.10
python -m venv .venv && . .venv/bin/activate
pip install maturin numpy pillow pytest pyarrow onnxruntime
maturin develop --release
pytest -q tests                                  # 13 tests: parity with Pillow, batching, errors

python bench/profile_python.py                   # stage breakdown -> results/profile.txt
python bench/bench.py                            # latency/throughput/memory -> results/bench.txt
python bench/accuracy.py --model path/to/age_fp32.onnx --n 2000
python bench/accuracy.py --model path/to/age_fp32.onnx --n 2000 --subsample-420
```

The benchmarks read Face-Age-10K from `~/data/faceage/0000.parquet` by default. You can pass
`--source DIR` to use any folder of JPEG/PNG files instead.

## Layout

```
src/lib.rs              Rust implementation + PyO3 bindings
bench/reference.py      the original Python stage, unchanged
bench/profile_python.py per-stage timing (Python and Rust)
bench/bench.py          latency, throughput vs threads, peak memory
bench/accuracy.py       pixel / tensor / model-prediction comparison
tests/                  pytest parity and API tests
results/                raw benchmark output
```
