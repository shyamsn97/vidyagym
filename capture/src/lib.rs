//! Fast universal window capture for `vidyagym.capture` (macOS, Linux/Proton X11, Windows).
//!
//! - Linux X11: persistent `xcb` connection + reusable MIT-SHM (`xcb_shm_get_image`) per
//!   window (no per-frame `Window::all()` enumeration and no Unix-socket pixel copy),
//!   falling back to `xcap` on non-X11 sessions (e.g. Wayland).
//! - macOS & Windows: caches the `xcap::Window` handle per `window_id` so steady-state
//!   capture avoids per-frame `Window::all()` enumeration, automatically re-querying if
//!   the window is recreated.
//! - Provides both backwards-compatible `capture(window_id) -> (w, h, rgba_bytes)` and
//!   fast `capture_rgb(window_id, aspect=None, out_h=None, out_w=None) -> (w, h, rgb_bytes)`
//!   which converts RGBA/BGRA -> tight RGB24, crops aspect, and area-averages in Rust.

use pyo3::exceptions::{PyLookupError, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use xcap::Window;

fn err(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

enum CaptureFailure {
    NotFound,
    Other(String),
}

// ---------------------------------------------------------------------------
// Fast Rust pixel conversion, aspect crop, and area-average resize
// ---------------------------------------------------------------------------

/// Crop top rows (title bar) to match `aspect = width / height`, matching Python `crop_to_aspect`.
fn crop_top_rows(height: usize, width: usize, aspect: Option<f64>) -> (usize, usize) {
    if let Some(a) = aspect {
        if a > 0.0 && a.is_finite() {
            let content = ((width as f64) / a).round() as usize;
            if content > 0 && content < height {
                return (height - content, content);
            }
        }
    }
    (0, height)
}

/// Convert packed 4-byte pixels (`bgra` if `is_bgra`, else `rgba`) to tight RGB24,
/// optionally cropping top rows and resizing to `(out_h, out_w)`.
fn pack_rgb(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    is_bgra: bool,
    aspect: Option<f64>,
    out_shape: Option<(usize, usize)>,
) -> (u32, u32, Vec<u8>) {
    let (y0, crop_h) = crop_top_rows(src_h, src_w, aspect);
    let (r_off, g_off, b_off) = if is_bgra { (2, 1, 0) } else { (0, 1, 2) };

    if let Some((dst_h, dst_w)) = out_shape {
        if dst_h > 0 && dst_w > 0 && (dst_h != crop_h || dst_w != src_w) {
            let mut out = vec![0u8; dst_h * dst_w * 3];
            if crop_h < dst_h || src_w < dst_w {
                // Nearest upsample
                for dy in 0..dst_h {
                    let sy = y0 + (dy * crop_h) / dst_h;
                    let srow = sy * src_w * 4;
                    let drow = dy * dst_w * 3;
                    for dx in 0..dst_w {
                        let sx = (dx * src_w) / dst_w;
                        let si = srow + sx * 4;
                        let di = drow + dx * 3;
                        out[di] = src[si + r_off];
                        out[di + 1] = src[si + g_off];
                        out[di + 2] = src[si + b_off];
                    }
                }
            } else {
                // Fast integer area-average downsample (matches Python `resize`)
                let row_starts: Vec<usize> = (0..=dst_h).map(|i| y0 + (i * crop_h) / dst_h).collect();
                let col_starts: Vec<usize> = (0..=dst_w).map(|i| (i * src_w) / dst_w).collect();
                for dy in 0..dst_h {
                    let sy0 = row_starts[dy];
                    let sy1 = row_starts[dy + 1].max(sy0 + 1);
                    let drow = dy * dst_w * 3;
                    for dx in 0..dst_w {
                        let sx0 = col_starts[dx];
                        let sx1 = col_starts[dx + 1].max(sx0 + 1);
                        let mut sr: u32 = 0;
                        let mut sg: u32 = 0;
                        let mut sb: u32 = 0;
                        let cnt = ((sy1 - sy0) * (sx1 - sx0)) as u32;
                        for sy in sy0..sy1 {
                            let base = sy * src_w * 4;
                            for sx in sx0..sx1 {
                                let si = base + sx * 4;
                                sr += src[si + r_off] as u32;
                                sg += src[si + g_off] as u32;
                                sb += src[si + b_off] as u32;
                            }
                        }
                        let di = drow + dx * 3;
                        out[di] = (sr / cnt) as u8;
                        out[di + 1] = (sg / cnt) as u8;
                        out[di + 2] = (sb / cnt) as u8;
                    }
                }
            }
            return (dst_w as u32, dst_h as u32, out);
        }
    }

    let mut out = vec![0u8; crop_h * src_w * 3];
    let mut di = 0usize;
    for sy in y0..(y0 + crop_h) {
        let row = &src[sy * src_w * 4..(sy + 1) * src_w * 4];
        for px in row.chunks_exact(4) {
            out[di] = px[r_off];
            out[di + 1] = px[g_off];
            out[di + 2] = px[b_off];
            di += 3;
        }
    }
    (src_w as u32, crop_h as u32, out)
}

fn bgra_to_rgba(src: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; src.len()];
    for (dst_px, src_px) in out.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        dst_px[0] = src_px[2];
        dst_px[1] = src_px[1];
        dst_px[2] = src_px[0];
        dst_px[3] = 255;
    }
    out
}

// ---------------------------------------------------------------------------
// Linux X11 persistent MIT-SHM capturer (~0.5–1.5 ms vs ~32 ms via xcap)
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
mod linux_shm {
    use super::CaptureFailure;
    use std::ptr;
    use std::sync::{Mutex, OnceLock};
    use xcb::XidNew;

    struct ShmBuf {
        seg: xcb::shm::Seg,
        addr: *mut u8,
        capacity: usize,
    }

    // SAFETY: guarded exclusively by the global `Mutex<X11State>`.
    unsafe impl Send for ShmBuf {}

    struct X11State {
        conn: xcb::Connection,
        has_shm: bool,
        shm: Option<ShmBuf>,
    }

    // SAFETY: `xcb::Connection` is safe to move behind a `Mutex`.
    unsafe impl Send for X11State {}

    impl X11State {
        fn connect() -> Result<Self, String> {
            let (conn, _screen) = xcb::Connection::connect_with_extensions(
                None,
                &[],
                &[xcb::Extension::Shm],
            )
            .map_err(|e| format!("xcb connect: {e}"))?;
            let has_shm = conn
                .wait_for_reply(conn.send_request(&xcb::shm::QueryVersion {}))
                .is_ok();
            Ok(Self {
                conn,
                has_shm,
                shm: None,
            })
        }

        fn detach_shm(&mut self) {
            if let Some(buf) = self.shm.take() {
                let _ = self.conn.send_request(&xcb::shm::Detach { shmseg: buf.seg });
                let _ = self.conn.flush();
                unsafe {
                    libc::shmdt(buf.addr as *const libc::c_void);
                }
            }
        }

        fn ensure_shm(&mut self, needed: usize) -> bool {
            if !self.has_shm {
                return false;
            }
            if let Some(ref buf) = self.shm {
                if buf.capacity >= needed {
                    return true;
                }
            }
            self.detach_shm();
            unsafe {
                let shmid = libc::shmget(
                    libc::IPC_PRIVATE,
                    needed,
                    libc::IPC_CREAT | 0o600,
                );
                if shmid < 0 {
                    self.has_shm = false;
                    return false;
                }
                let addr = libc::shmat(shmid, ptr::null(), 0);
                if addr == (-1isize) as *mut libc::c_void {
                    libc::shmctl(shmid, libc::IPC_RMID, ptr::null_mut());
                    self.has_shm = false;
                    return false;
                }
                let seg: xcb::shm::Seg = self.conn.generate_id();
                let cookie = self.conn.send_request_checked(&xcb::shm::Attach {
                    shmseg: seg,
                    shmid: shmid as u32,
                    read_only: false,
                });
                let attached = self.conn.check_request(cookie).is_ok();
                // Mark segment for auto-removal immediately after Xorg attaches so it never leaks.
                libc::shmctl(shmid, libc::IPC_RMID, ptr::null_mut());
                if !attached {
                    libc::shmdt(addr);
                    self.has_shm = false;
                    return false;
                }
                self.shm = Some(ShmBuf {
                    seg,
                    addr: addr as *mut u8,
                    capacity: needed,
                });
                true
            }
        }

        fn grab_bgra(&mut self, window_id: u32) -> Result<(usize, usize, Vec<u8>), CaptureFailure> {
            let win = unsafe { xcb::x::Window::new(window_id) };
            let geom = self
                .conn
                .wait_for_reply(self.conn.send_request(&xcb::x::GetGeometry {
                    drawable: xcb::x::Drawable::Window(win),
                }))
                .map_err(|_| CaptureFailure::NotFound)?;

            let raw_w = geom.width() as i32;
            let raw_h = geom.height() as i32;
            if raw_w <= 0 || raw_h <= 0 {
                return Err(CaptureFailure::Other("empty window geometry".into()));
            }

            // Clamp the requested rectangle to the root screen bounds. Under X11,
            // XShmGetImage/XGetImage return BadMatch if even 1px extends off-screen
            // (common with Wine/Proton windows like 1440x1080+0+29 on a 1920x1080 display).
            let mut src_x: i16 = 0;
            let mut src_y: i16 = 0;
            let mut w = raw_w as usize;
            let mut h = raw_h as usize;
            let root = geom.root();
            if let (Ok(root_geom), Ok(trans)) = (
                self.conn.wait_for_reply(self.conn.send_request(&xcb::x::GetGeometry {
                    drawable: xcb::x::Drawable::Window(root),
                })),
                self.conn.wait_for_reply(self.conn.send_request(&xcb::x::TranslateCoordinates {
                    src_window: win,
                    dst_window: root,
                    src_x: 0,
                    src_y: 0,
                })),
            ) {
                let rx = trans.dst_x() as i32;
                let ry = trans.dst_y() as i32;
                let root_w = root_geom.width() as i32;
                let root_h = root_geom.height() as i32;
                let vis_x0 = rx.max(0);
                let vis_y0 = ry.max(0);
                let vis_x1 = (rx + raw_w).min(root_w);
                let vis_y1 = (ry + raw_h).min(root_h);
                if vis_x1 <= vis_x0 || vis_y1 <= vis_y0 {
                    return Err(CaptureFailure::Other(
                        "window is completely outside the X11 root screen bounds".into(),
                    ));
                }
                src_x = (vis_x0 - rx) as i16;
                src_y = (vis_y0 - ry) as i16;
                w = (vis_x1 - vis_x0) as usize;
                h = (vis_y1 - vis_y0) as usize;
            }

            let nbytes = w * h * 4;

            if self.ensure_shm(nbytes) {
                let seg = self.shm.as_ref().unwrap().seg;
                let reply = self.conn.wait_for_reply(self.conn.send_request(
                    &xcb::shm::GetImage {
                        drawable: xcb::x::Drawable::Window(win),
                        x: src_x,
                        y: src_y,
                        width: w as u16,
                        height: h as u16,
                        plane_mask: u32::MAX,
                        format: xcb::x::ImageFormat::ZPixmap as u8,
                        shmseg: seg,
                        offset: 0,
                    },
                ));
                match reply {
                    Ok(rep) if (rep.size() as usize) >= nbytes => {
                        let ptr = self.shm.as_ref().unwrap().addr;
                        let slice = unsafe { std::slice::from_raw_parts(ptr, nbytes) };
                        return Ok((w, h, slice.to_vec()));
                    }
                    Ok(_) => {}
                    Err(_) => {
                        // Window may have been unmapped/destroyed or resized mid-call.
                        return Err(CaptureFailure::NotFound);
                    }
                }
            }

            // Fallback: persistent X11 socket GetImage (still avoids Window::all()!)
            let reply = self
                .conn
                .wait_for_reply(self.conn.send_request(&xcb::x::GetImage {
                    format: xcb::x::ImageFormat::ZPixmap,
                    drawable: xcb::x::Drawable::Window(win),
                    x: src_x,
                    y: src_y,
                    width: w as u16,
                    height: h as u16,
                    plane_mask: u32::MAX,
                }))
                .map_err(|_| CaptureFailure::NotFound)?;
            let data = reply.data();
            if data.len() < nbytes {
                return Err(CaptureFailure::Other("short xcb GetImage payload".into()));
            }
            Ok((w, h, data[..nbytes].to_vec()))
        }
    }

    impl Drop for X11State {
        fn drop(&mut self) {
            self.detach_shm();
        }
    }

    static STATE: OnceLock<Mutex<Option<X11State>>> = OnceLock::new();

    pub fn try_grab_bgra(window_id: u32) -> Option<Result<(usize, usize, Vec<u8>), CaptureFailure>> {
        // Respect explicit opt-out for debugging
        if std::env::var_os("VIDYAGYM_CAPTURE_NO_X11_SHM").is_some() {
            return None;
        }
        let lock = STATE.get_or_init(|| Mutex::new(None));
        let mut guard = lock.lock().ok()?;
        if guard.is_none() {
            match X11State::connect() {
                Ok(st) => *guard = Some(st),
                Err(_) => return None, // Wayland or no DISPLAY -> fall back to xcap
            }
        }
        let res = guard.as_mut().unwrap().grab_bgra(window_id);
        if matches!(res, Err(CaptureFailure::Other(_))) {
            // Reset connection on unexpected transport errors so next call reconnects cleanly.
            *guard = None;
        }
        Some(res)
    }
}

// ---------------------------------------------------------------------------
// Cached xcap::Window handle (macOS, Windows, and Linux Wayland fallback)
// ---------------------------------------------------------------------------

static WINDOW_CACHE: OnceLock<Mutex<HashMap<u32, Window>>> = OnceLock::new();

fn grab_xcap_rgba(window_id: u32) -> Result<(usize, usize, Vec<u8>), CaptureFailure> {
    let cache = WINDOW_CACHE.get_or_init(|| Mutex::new(HashMap::new()));

    // Fast path: reuse cached handle without calling Window::all()
    let cached = {
        let guard = cache.lock().map_err(|e| CaptureFailure::Other(e.to_string()))?;
        guard.get(&window_id).cloned()
    };
    if let Some(win) = cached {
        if let Ok(img) = win.capture_image() {
            let (w, h) = img.dimensions();
            return Ok((w as usize, h as usize, img.into_raw()));
        }
        // Handle went stale (window resized/recreated/closed) -> evict and re-query once
        if let Ok(mut guard) = cache.lock() {
            guard.remove(&window_id);
        }
    }

    let all = Window::all().map_err(|e| CaptureFailure::Other(e.to_string()))?;
    let found = all.into_iter().find(|w| w.id().ok() == Some(window_id));
    let Some(win) = found else {
        return Err(CaptureFailure::NotFound);
    };
    let img = win
        .capture_image()
        .map_err(|e| CaptureFailure::Other(e.to_string()))?;
    if let Ok(mut guard) = cache.lock() {
        guard.insert(window_id, win);
    }
    let (w, h) = img.dimensions();
    Ok((w as usize, h as usize, img.into_raw()))
}

fn grab_raw(window_id: u32) -> Result<(usize, usize, Vec<u8>, bool), CaptureFailure> {
    #[cfg(target_os = "linux")]
    if let Some(res) = linux_shm::try_grab_bgra(window_id) {
        return res.map(|(w, h, data)| (w, h, data, true));
    }
    grab_xcap_rgba(window_id).map(|(w, h, data)| (w, h, data, false))
}

// ---------------------------------------------------------------------------
// Python API
// ---------------------------------------------------------------------------

/// Every window, front to back, as dicts: id, pid, app, title, x, y, z, width, height,
/// minimized, focused.
#[pyfunction]
fn windows(py: Python<'_>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    let found = py.allow_threads(Window::all).map_err(err)?;
    let mut out = Vec::with_capacity(found.len());
    for w in found {
        let Ok(id) = w.id() else { continue };
        let pid = w.pid().unwrap_or(0);
        let d = PyDict::new(py);
        d.set_item("id", id)?;
        d.set_item("pid", pid)?;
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

/// The window's current image as `(width, height, rgba_bytes)` (backwards compatible).
#[pyfunction]
fn capture(py: Python<'_>, window_id: u32) -> PyResult<(u32, u32, Bound<'_, PyBytes>)> {
    let (w, h, rgba) = py
        .allow_threads(|| -> Result<(u32, u32, Vec<u8>), CaptureFailure> {
            let (w, h, raw, is_bgra) = grab_raw(window_id)?;
            let rgba = if is_bgra { bgra_to_rgba(&raw) } else { raw };
            Ok((w as u32, h as u32, rgba))
        })
        .map_err(|f| match f {
            CaptureFailure::NotFound => {
                PyLookupError::new_err(format!("no window with id {window_id}"))
            }
            CaptureFailure::Other(msg) => PyRuntimeError::new_err(msg),
        })?;
    Ok((w, h, PyBytes::new(py, &rgba)))
}

/// Fast path: capture directly to tight RGB24 `(width, height, rgb_bytes)` with optional
/// aspect crop and area-average resize done inside Rust.
#[pyfunction]
#[pyo3(signature = (window_id, aspect=None, out_h=None, out_w=None))]
fn capture_rgb(
    py: Python<'_>,
    window_id: u32,
    aspect: Option<f64>,
    out_h: Option<usize>,
    out_w: Option<usize>,
) -> PyResult<(u32, u32, Bound<'_, PyBytes>)> {
    let out_shape = match (out_h, out_w) {
        (Some(h), Some(w)) => Some((h, w)),
        _ => None,
    };
    let (w, h, rgb) = py
        .allow_threads(|| -> Result<(u32, u32, Vec<u8>), CaptureFailure> {
            let (sw, sh, raw, is_bgra) = grab_raw(window_id)?;
            Ok(pack_rgb(&raw, sw, sh, is_bgra, aspect, out_shape))
        })
        .map_err(|f| match f {
            CaptureFailure::NotFound => {
                PyLookupError::new_err(format!("no window with id {window_id}"))
            }
            CaptureFailure::Other(msg) => PyRuntimeError::new_err(msg),
        })?;
    Ok((w, h, PyBytes::new(py, &rgb)))
}

/// Fast integer area-average downsample (or nearest upsample) on tight RGB24 bytes.
fn resize_rgb_bytes(
    src: &[u8],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Vec<u8> {
    if dst_h == src_h && dst_w == src_w {
        return src[..src_h * src_w * 3].to_vec();
    }
    let mut out = vec![0u8; dst_h * dst_w * 3];
    if src_h < dst_h || src_w < dst_w {
        for dy in 0..dst_h {
            let sy = (dy * src_h) / dst_h;
            let srow = sy * src_w * 3;
            let drow = dy * dst_w * 3;
            for dx in 0..dst_w {
                let sx = (dx * src_w) / dst_w;
                let si = srow + sx * 3;
                let di = drow + dx * 3;
                out[di] = src[si];
                out[di + 1] = src[si + 1];
                out[di + 2] = src[si + 2];
            }
        }
        return out;
    }
    let row_starts: Vec<usize> = (0..=dst_h).map(|i| (i * src_h) / dst_h).collect();
    let col_starts: Vec<usize> = (0..=dst_w).map(|i| (i * src_w) / dst_w).collect();
    for dy in 0..dst_h {
        let sy0 = row_starts[dy];
        let sy1 = row_starts[dy + 1].max(sy0 + 1);
        let drow = dy * dst_w * 3;
        for dx in 0..dst_w {
            let sx0 = col_starts[dx];
            let sx1 = col_starts[dx + 1].max(sx0 + 1);
            let mut sr: u32 = 0;
            let mut sg: u32 = 0;
            let mut sb: u32 = 0;
            let cnt = ((sy1 - sy0) * (sx1 - sx0)) as u32;
            for sy in sy0..sy1 {
                let base = sy * src_w * 3;
                for sx in sx0..sx1 {
                    let si = base + sx * 3;
                    sr += src[si] as u32;
                    sg += src[si + 1] as u32;
                    sb += src[si + 2] as u32;
                }
            }
            let di = drow + dx * 3;
            out[di] = (sr / cnt) as u8;
            out[di + 1] = (sg / cnt) as u8;
            out[di + 2] = (sb / cnt) as u8;
        }
    }
    out
}

/// Resize tight RGB24 buffer `(src_h, src_w, 3)` to `(dst_h, dst_w, 3)` in Rust (~0.3 ms).
#[pyfunction]
fn resize_rgb<'py>(
    py: Python<'py>,
    rgb: &[u8],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let needed = src_h
        .checked_mul(src_w)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| PyRuntimeError::new_err("invalid source image dimensions"))?;
    if rgb.len() < needed || dst_h == 0 || dst_w == 0 || src_h == 0 || src_w == 0 {
        return Err(PyRuntimeError::new_err("invalid rgb buffer or dimensions"));
    }
    let out = py.allow_threads(|| resize_rgb_bytes(&rgb[..needed], src_h, src_w, dst_h, dst_w));
    Ok(PyBytes::new(py, &out))
}

#[pymodule]
fn vidyagym_capture(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(windows, m)?)?;
    m.add_function(wrap_pyfunction!(capture, m)?)?;
    m.add_function(wrap_pyfunction!(capture_rgb, m)?)?;
    m.add_function(wrap_pyfunction!(resize_rgb, m)?)?;
    Ok(())
}
