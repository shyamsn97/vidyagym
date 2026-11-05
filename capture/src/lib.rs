//! Python bindings for xcap's window listing and capture, used by `vidyagym.capture`.

use pyo3::exceptions::{PyLookupError, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use xcap::Window;

fn err(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// Every window, front to back, as dicts: id, pid, app, title, x, y, z, width, height,
/// minimized, focused.
#[pyfunction]
fn windows(py: Python<'_>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    let found = py.allow_threads(Window::all).map_err(err)?;
    let mut out = Vec::with_capacity(found.len());
    for w in found {
        let d = PyDict::new(py);
        d.set_item("id", w.id().map_err(err)?)?;
        d.set_item("pid", w.pid().map_err(err)?)?;
        d.set_item("app", w.app_name().unwrap_or_default())?;
        d.set_item("title", w.title().unwrap_or_default())?;
        d.set_item("x", w.x().unwrap_or(0))?;
        d.set_item("y", w.y().unwrap_or(0))?;
        d.set_item("z", w.z().unwrap_or(0))?;
        d.set_item("width", w.width().unwrap_or(0))?;
        d.set_item("height", w.height().unwrap_or(0))?;
        d.set_item("minimized", w.is_minimized().unwrap_or(false))?;
        d.set_item("focused", w.is_focused().unwrap_or(false))?;
        out.push(d);
    }
    Ok(out)
}

/// The window's current image as `(width, height, rgba_bytes)`.
#[pyfunction]
fn capture(py: Python<'_>, window_id: u32) -> PyResult<(u32, u32, Bound<'_, PyBytes>)> {
    let image = py
        .allow_threads(|| -> Result<Option<xcap::image::RgbaImage>, String> {
            let all = Window::all().map_err(|e| e.to_string())?;
            match all.into_iter().find(|w| w.id().ok() == Some(window_id)) {
                Some(w) => w.capture_image().map(Some).map_err(|e| e.to_string()),
                None => Ok(None),
            }
        })
        .map_err(err)?
        .ok_or_else(|| PyLookupError::new_err(format!("no window with id {window_id}")))?;
    let (width, height) = image.dimensions();
    Ok((width, height, PyBytes::new(py, image.as_raw())))
}

#[pymodule]
fn vidyagym_capture(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(windows, m)?)?;
    m.add_function(wrap_pyfunction!(capture, m)?)?;
    Ok(())
}
