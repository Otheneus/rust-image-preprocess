"""Is the Rust output close enough to swap in? Pixel diffs + model agreement.

    python bench/accuracy.py --model ../age-model-serving/models/age_fp32.onnx [--n 1000]

Without --model only the pixel/tensor comparison runs.
"""

import argparse
import io

import numpy as np
from PIL import Image

import fastprep
import reference
from common import save
from data import DEFAULT_PARQUET, load_images


def load_labels(n, source):
    import pyarrow.parquet as pq

    return np.array(pq.read_table(source, columns=["label"]).column("label").to_pylist()[:n])


def reencode_420(b):
    buf = io.BytesIO()
    Image.open(io.BytesIO(b)).convert("RGB").save(buf, "JPEG", quality=90, subsampling="4:2:0")
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--source", default=DEFAULT_PARQUET)
    ap.add_argument("--model")
    ap.add_argument("--subsample-420", action="store_true",
                    help="re-encode as q90 4:2:0 JPEG (typical camera/phone output)")
    a = ap.parse_args()
    images = load_images(a.n, a.source)
    if a.subsample_420:
        images = [reencode_420(b) for b in images]

    resize_diff, full_diff, tensor_diff = [], [], []
    for b in images:
        pil_rgb = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))
        pil_224 = np.asarray(Image.fromarray(pil_rgb).resize((224, 224), Image.BILINEAR))
        resize_diff.append(np.abs(fastprep.resize_u8(pil_rgb).astype(int) - pil_224))
        full_diff.append(np.abs(fastprep.decode_resize_u8(b).astype(int) - pil_224))
    resize_diff, full_diff = np.stack(resize_diff), np.stack(full_diff)

    x_py = reference.from_bytes_batch(images)
    x_rs = fastprep.from_bytes_batch(images)
    tensor_diff = np.abs(x_py - x_rs)

    data = {
        "images": len(images),
        "resize_only": {"pct_pixels_differ": float((resize_diff > 0).mean() * 100),
                        "max_abs_u8": int(resize_diff.max())},
        "decode_and_resize": {"pct_pixels_differ": float((full_diff > 0).mean() * 100),
                              "mean_abs_u8": float(full_diff.mean()),
                              "max_abs_u8": int(full_diff.max())},
        "tensor": {"mean_abs": float(tensor_diff.mean()), "max_abs": float(tensor_diff.max())},
    }
    lines = [
        f"{len(images)} images{' re-encoded q90 4:2:0' if a.subsample_420 else ''}, "
        "Rust vs Python (Pillow) output",
        "resize only (same decoded pixels in): "
        f"{data['resize_only']['pct_pixels_differ']:.2f}% of u8 values differ, "
        f"max |diff| {data['resize_only']['max_abs_u8']}",
        "decode + resize: "
        f"{data['decode_and_resize']['pct_pixels_differ']:.2f}% of u8 values differ, "
        f"mean |diff| {data['decode_and_resize']['mean_abs_u8']:.4f}, "
        f"max |diff| {data['decode_and_resize']['max_abs_u8']}",
        f"normalised tensor: mean |diff| {data['tensor']['mean_abs']:.5f}, "
        f"max |diff| {data['tensor']['max_abs']:.4f}",
    ]

    if a.model:
        import onnxruntime as ort

        sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name

        def probs(x):
            logits = np.concatenate([sess.run(None, {name: x[i:i + 64]})[0]
                                     for i in range(0, len(x), 64)])
            e = np.exp(logits - logits.max(1, keepdims=True))
            return e / e.sum(1, keepdims=True)

        p_py, p_rs = probs(x_py), probs(x_rs)
        labels = load_labels(len(images), a.source)
        agree = float((p_py.argmax(1) == p_rs.argmax(1)).mean() * 100)
        acc_py = float((p_py.argmax(1) == labels).mean() * 100)
        acc_rs = float((p_rs.argmax(1) == labels).mean() * 100)
        dprob = np.abs(p_py - p_rs)
        data["model"] = {"top1_agreement_pct": agree, "acc_python_pct": acc_py,
                         "acc_rust_pct": acc_rs, "max_abs_prob_diff": float(dprob.max()),
                         "mean_abs_prob_diff": float(dprob.mean())}
        lines += [
            f"age model (fp32 ONNX): top-1 agreement {agree:.1f}%, "
            f"accuracy {acc_py:.1f}% (python) vs {acc_rs:.1f}% (rust), "
            f"max |prob diff| {dprob.max():.4f}",
        ]
    save("accuracy_420" if a.subsample_420 else "accuracy", data, "\n".join(lines))


if __name__ == "__main__":
    main()
