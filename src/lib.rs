//! Rust rewrite of `app/preprocess.py` from age-model-serving.
//!
//! Python version (per image):
//!   PIL decode -> convert("RGB") -> resize(224, BILINEAR) -> float32 /255
//!   -> (x - mean) / std -> transpose HWC->CHW -> ascontiguousarray
//! That is one decode, one resize and four full-size float passes, each
//! allocating a new 224x224x3 float32 array, all under the GIL.
//!
//! Rust version: decode -> SIMD convolution resize (same filter as Pillow)
//! -> one fused pass that maps each u8 through a 256-entry lookup table and
//! writes straight into the CHW output. The GIL is released for all of it,
//! and batches are spread over a rayon pool.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use fast_image_resize::images::Image;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use numpy::ndarray::{Array3, Array4, ArrayView3};
use numpy::{IntoPyArray, PyArray3, PyArray4, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

const SIZE: u32 = 224;
const PLANE: usize = (SIZE * SIZE) as usize;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// LUT[c][v] == ((v as f32) / 255.0 - MEAN[c]) / STD[c], computed with the
/// same float32 operations numpy does, so equal input bytes give
/// bit-identical floats.
static LUT: LazyLock<[[f32; 256]; 3]> = LazyLock::new(|| {
    let mut t = [[0f32; 256]; 3];
    for (c, row) in t.iter_mut().enumerate() {
        for (v, x) in row.iter_mut().enumerate() {
            *x = ((v as f32) / 255.0f32 - MEAN[c]) / STD[c];
        }
    }
    t
});

thread_local! {
    // Resizer keeps scratch buffers; one per thread avoids reallocating them.
    static RESIZER: RefCell<Resizer> = RefCell::new(Resizer::new());
}

fn resize_options() -> ResizeOptions {
    // Convolution + bilinear is Pillow's BILINEAR: a triangle filter whose
    // support grows with the downscale factor (i.e. antialiased).
    ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear))
}

/// Resize packed RGB8 (w x h) to 224x224 RGB8.
fn resize_rgb(rgb: Vec<u8>, w: u32, h: u32) -> Result<Vec<u8>, String> {
    let src = Image::from_vec_u8(w, h, rgb, PixelType::U8x3).map_err(|e| e.to_string())?;
    let mut dst = Image::new(SIZE, SIZE, PixelType::U8x3);
    RESIZER
        .with(|r| r.borrow_mut().resize(&src, &mut dst, &resize_options()))
        .map_err(|e| e.to_string())?;
    Ok(dst.into_vec())
}

/// Encoded bytes -> 224x224 packed RGB8.
fn decode_resize(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| format!("cannot decode image: {e}"))?
        .into_rgb8();
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Err("empty image".into());
    }
    resize_rgb(img.into_raw(), w, h)
}

/// Packed RGB8 (224x224) -> normalised CHW float32, one pass.
fn normalize_into(px: &[u8], out: &mut [f32]) {
    let lut = &*LUT;
    let (r, rest) = out.split_at_mut(PLANE);
    let (g, b) = rest.split_at_mut(PLANE);
    let (pixels, _) = px.as_chunks::<3>();
    for (((p, r), g), b) in pixels.iter().zip(r).zip(g).zip(b) {
        *r = lut[0][p[0] as usize];
        *g = lut[1][p[1] as usize];
        *b = lut[2][p[2] as usize];
    }
}

fn preprocess_into(bytes: &[u8], out: &mut [f32]) -> Result<(), String> {
    let px = decode_resize(bytes)?;
    normalize_into(&px, out);
    Ok(())
}

/// Cached rayon pools keyed by thread count (building one costs ~100 µs).
static POOLS: LazyLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn pool(threads: usize) -> PyResult<Arc<rayon::ThreadPool>> {
    let mut pools = POOLS.lock().unwrap();
    if let Some(p) = pools.get(&threads) {
        return Ok(p.clone());
    }
    let p = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| PyValueError::new_err(e.to_string()))?,
    );
    pools.insert(threads, p.clone());
    Ok(p)
}

/// Encoded image bytes -> float32 array [3, 224, 224].
#[pyfunction]
fn from_bytes<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let mut out = vec![0f32; 3 * PLANE];
    py.detach(|| preprocess_into(data, &mut out))
        .map_err(PyValueError::new_err)?;
    let arr = Array3::from_shape_vec((3, SIZE as usize, SIZE as usize), out).unwrap();
    Ok(arr.into_pyarray(py))
}

/// List of encoded images -> float32 array [N, 3, 224, 224], decoded in
/// parallel. `threads=None` uses rayon's global pool (one thread per core).
#[pyfunction]
#[pyo3(signature = (images, threads=None))]
fn from_bytes_batch<'py>(
    py: Python<'py>,
    images: Vec<Bound<'py, PyBytes>>,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArray4<f32>>> {
    let slices: Vec<&[u8]> = images.iter().map(|b| b.as_bytes()).collect();
    let n = slices.len();
    let mut out = vec![0f32; n * 3 * PLANE];
    let work = |out: &mut Vec<f32>| {
        out.par_chunks_mut(3 * PLANE)
            .zip(slices.par_iter())
            .enumerate()
            .try_for_each(|(i, (dst, src))| {
                preprocess_into(src, dst).map_err(|e| format!("image {i}: {e}"))
            })
    };
    let res = match threads {
        None => py.detach(|| work(&mut out)),
        Some(t) => {
            let p = pool(t.max(1))?;
            py.detach(|| p.install(|| work(&mut out)))
        }
    };
    res.map_err(PyValueError::new_err)?;
    let arr = Array4::from_shape_vec((n, 3, SIZE as usize, SIZE as usize), out).unwrap();
    Ok(arr.into_pyarray(py))
}

/// Debug helper: encoded bytes -> uint8 [224, 224, 3] (decode + resize only).
#[pyfunction]
fn decode_resize_u8<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let px = py
        .detach(|| decode_resize(data))
        .map_err(PyValueError::new_err)?;
    let arr = Array3::from_shape_vec((SIZE as usize, SIZE as usize, 3), px).unwrap();
    Ok(arr.into_pyarray(py))
}

/// Debug helper: uint8 [H, W, 3] -> uint8 [224, 224, 3] (resize only), so the
/// resize can be compared with Pillow's on identical input pixels.
#[pyfunction]
fn resize_u8<'py>(
    py: Python<'py>,
    rgb: PyReadonlyArray3<'py, u8>,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let view: ArrayView3<u8> = rgb.as_array();
    let (h, w, c) = view.dim();
    if c != 3 {
        return Err(PyValueError::new_err("expected [H, W, 3] uint8"));
    }
    let buf: Vec<u8> = match view.as_slice() {
        Some(s) => s.to_vec(), // C-contiguous: one memcpy
        None => view.iter().copied().collect(),
    };
    let px = py
        .detach(|| resize_rgb(buf, w as u32, h as u32))
        .map_err(PyValueError::new_err)?;
    let arr = Array3::from_shape_vec((SIZE as usize, SIZE as usize, 3), px).unwrap();
    Ok(arr.into_pyarray(py))
}

#[pymodule]
fn fastprep(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(from_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(from_bytes_batch, m)?)?;
    m.add_function(wrap_pyfunction!(decode_resize_u8, m)?)?;
    m.add_function(wrap_pyfunction!(resize_u8, m)?)?;
    m.add("SIZE", SIZE)?;
    Ok(())
}
