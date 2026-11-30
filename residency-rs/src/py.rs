//! Python bindings. The surface is small on purpose: build a residency from its layout, feed it routes, ask for the
//! moves of a rebalance, publish each move once the bytes are in place.
//!
//! `count` and `rebalance` read numpy arrays through the buffer protocol, so a forward pass hands over the routed ids
//! without a Python-level loop, and `rebalance` releases the GIL while it computes.

use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::config::{Config, Margin, PriceMode};
use crate::policy::MoveKind;
use crate::residency::{Error, Residency};

fn err(e: Error) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn margin_of(s: &str) -> PyResult<Margin> {
    match s.trim().to_ascii_lowercase().as_str() {
        "z" => Ok(Margin::Z),
        "hyst" | "mult" => Ok(Margin::Hyst),
        other => Err(PyValueError::new_err(format!("unknown margin {:?}: use \"z\" or \"hyst\"", other))),
    }
}

fn price_of(s: &str) -> PyResult<PriceMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "link" => Ok(PriceMode::Link),
        "miss" => Ok(PriceMode::Miss),
        other => Err(PyValueError::new_err(format!("unknown price mode {:?}: use \"link\" or \"miss\"", other))),
    }
}

/// A slot count that is either one number for every layer or one number per layer. Returns the scalar form and the
/// per-layer list (empty for the scalar).
fn geometry_of(name: &str, obj: &Bound<'_, PyAny>, positive: bool) -> PyResult<(usize, Vec<u32>)> {
    if let Ok(v) = obj.extract::<usize>() {
        if positive && v == 0 {
            return Err(PyValueError::new_err(format!("{} must be at least 1", name)));
        }
        return Ok((v, Vec::new()));
    }
    match obj.extract::<Vec<u32>>() {
        Ok(v) if !v.is_empty() => Ok((v[0] as usize, v)),
        _ => Err(PyValueError::new_err(format!(
            "{} must be an int or a non-empty sequence of ints (one per layer)",
            name
        ))),
    }
}

/// One move the caller has to perform, with every index a copy needs.
#[pyclass(name = "Move")]
#[derive(Debug, Clone)]
pub struct PyMove {
    pub ticket: u32,
    pub layer: u32,
    pub kind: &'static str,
    pub expert: u32,
    pub victim: Option<u32>,
    pub vram_row: u32,
    pub host_row: u32,
    pub stage_row: Option<u32>,
    pub gain: f32,
}

#[pymethods]
impl PyMove {
    #[getter]
    fn ticket(&self) -> u32 {
        self.ticket
    }
    #[getter]
    fn layer(&self) -> u32 {
        self.layer
    }
    #[getter]
    fn kind(&self) -> &'static str {
        self.kind
    }
    #[getter]
    fn expert(&self) -> u32 {
        self.expert
    }
    #[getter]
    fn victim(&self) -> Option<u32> {
        self.victim
    }
    #[getter]
    fn vram_row(&self) -> u32 {
        self.vram_row
    }
    #[getter]
    fn host_row(&self) -> u32 {
        self.host_row
    }
    #[getter]
    fn stage_row(&self) -> Option<u32> {
        self.stage_row
    }
    #[getter]
    fn gain(&self) -> f32 {
        self.gain
    }
    fn __repr__(&self) -> String {
        format!(
            "Move(ticket={}, layer={}, kind='{}', expert={}, victim={:?}, vram_row={}, host_row={}, stage_row={:?}, gain={:.3})",
            self.ticket, self.layer, self.kind, self.expert, self.victim, self.vram_row, self.host_row, self.stage_row, self.gain
        )
    }
}

/// The policy and its memory. Every layout choice comes from the constructor: the number of swap and flip slots, and the
/// path of the hot map, which is loaded as the first layout and written back by `save`.
#[pyclass(name = "Residency")]
pub struct PyResidency {
    inner: Residency,
}

#[pymethods]
impl PyResidency {
    #[new]
    #[pyo3(signature = (layers, experts, swap_slots, flip_slots, map_path,
                        decay = 0.85, payback = 0.0, z = 2.0, margin = "z", hyst = 2.0,
                        candidates = 3, actions = 32, rows_max = 128, miss_m0 = 0.002, miss_c = 8.0,
                        price = "link", pcie_gbs = 24.0, row_bytes = 6_640_000, stage_rows = 16,
                        churn_window = 8, arena = false, track_turnover = true))]
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::field_reassign_with_default)]
    fn new(
        layers: usize,
        experts: usize,
        swap_slots: &Bound<'_, PyAny>,
        flip_slots: &Bound<'_, PyAny>,
        map_path: String,
        decay: f32,
        payback: f32,
        z: f32,
        margin: &str,
        hyst: f32,
        candidates: usize,
        actions: u32,
        rows_max: u32,
        miss_m0: f32,
        miss_c: f32,
        price: &str,
        pcie_gbs: f64,
        row_bytes: u64,
        stage_rows: usize,
        churn_window: u32,
        arena: bool,
        track_turnover: bool,
    ) -> PyResult<Self> {
        let mut cfg = Config::default();
        cfg.layers = layers;
        cfg.experts = experts;
        // one number per layer or one number for all of them; a scalar next to a list is expanded to the same length
        let (swap_scalar, mut swap_list) = geometry_of("swap_slots", swap_slots, true)?;
        let (flip_scalar, mut flip_list) = geometry_of("flip_slots", flip_slots, false)?;
        if swap_list.is_empty() && !flip_list.is_empty() {
            swap_list = vec![swap_scalar as u32; flip_list.len()];
        }
        if flip_list.is_empty() && !swap_list.is_empty() {
            flip_list = vec![flip_scalar as u32; swap_list.len()];
        }
        cfg.swap_slots = swap_scalar;
        cfg.flip_slots = flip_scalar;
        cfg.swap_per_layer = swap_list;
        cfg.flip_per_layer = flip_list;
        cfg.map_path = map_path.into();
        cfg.decay = decay;
        // a payback of 0 means "tied to the decay": the price must not depend on the memory length
        cfg.payback = if payback > 0.0 { payback } else { 2.0 / (1.0 - decay) };
        cfg.z = z;
        cfg.margin = margin_of(margin)?;
        cfg.hyst = hyst;
        cfg.candidates = candidates;
        cfg.actions = actions;
        cfg.rows_max = rows_max;
        cfg.miss_m0 = miss_m0;
        cfg.miss_c = miss_c;
        cfg.price = price_of(price)?;
        cfg.pcie_gbs = pcie_gbs;
        cfg.row_bytes = row_bytes;
        cfg.stage_rows = stage_rows;
        cfg.churn_window = churn_window;
        cfg.arena = arena;
        cfg.track_turnover = track_turnover;
        Ok(Self { inner: Residency::new(cfg).map_err(err)? })
    }

    /// Records one batch of routed expert ids for a layer. `ids` is a 1-D integer array; int64 is what a torch `.long()`
    /// gives, and u32/u16 work too.
    #[pyo3(signature = (layer, ids))]
    fn count(&mut self, layer: u32, ids: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(a) = ids.extract::<PyReadonlyArray1<i64>>() {
            for &e in a.as_array().iter() {
                if e >= 0 {
                    self.inner.count(layer, e as u32);
                }
            }
        } else if let Ok(a) = ids.extract::<PyReadonlyArray1<u32>>() {
            for &e in a.as_array().iter() {
                self.inner.count(layer, e);
            }
        } else if let Ok(a) = ids.extract::<PyReadonlyArray1<u16>>() {
            for &e in a.as_array().iter() {
                self.inner.count(layer, e as u32);
            }
        } else if let Ok(a) = ids.extract::<PyReadonlyArray1<i32>>() {
            for &e in a.as_array().iter() {
                if e >= 0 {
                    self.inner.count(layer, e as u32);
                }
            }
        } else {
            return Err(PyValueError::new_err("ids must be a 1-D integer array (int64, int32, uint32 or uint16)"));
        }
        Ok(())
    }

    /// Runs a rebalance and returns its moves. Pass `counts` (a `layers x experts` array) to hand over a whole window at
    /// once instead of calling `count` per route.
    #[pyo3(signature = (counts = None, period = None))]
    fn rebalance(&mut self, py: Python<'_>, counts: Option<&Bound<'_, PyAny>>, period: Option<f64>) -> PyResult<Vec<PyMove>> {
        if let Some(c) = counts {
            self.fold_counts(c)?;
        }
        // `period` is the wall time the caller wants the link estimate to use; without it the library measures the time
        // since the previous call, which is right when the caller rebalances on a timer and wrong for a replay
        let moves = py.detach(|| match period {
            Some(p) => self.inner.rebalance_after(p).to_vec(),
            None => self.inner.rebalance().to_vec(),
        });
        Ok(moves
            .into_iter()
            .map(|m| PyMove {
                ticket: m.ticket,
                layer: m.layer,
                kind: match m.kind {
                    MoveKind::Swap => "swap",
                    MoveKind::Flip => "flip",
                },
                expert: m.expert,
                victim: m.victim,
                vram_row: m.vram_row,
                host_row: m.host_row,
                stage_row: m.stage_row,
                gain: m.gain,
            })
            .collect())
    }

    /// Publishes a move the caller has performed: the candidate becomes resident in the slot the move named.
    /// Adopts the layout the engine materialised at load: residents per swap slot, the flip occupants (0xFFFFFFFF for
    /// an empty flip row) and the host-row order. Scores stay; only occupancy changes.
    #[pyo3(signature = (layer, swap, flip, host = None))]
    fn assign(&mut self, layer: u32, swap: Vec<u32>, flip: Vec<u32>, host: Option<Vec<u32>>) -> PyResult<()> {
        self.inner
            .assign(layer, &swap, &flip, host.as_deref())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn complete(&mut self, ticket: u32) -> PyResult<()> {
        self.inner.complete(ticket).map_err(err)
    }

    /// Drops a move without publishing it, releasing its staging row.
    fn abort(&mut self, ticket: u32) -> PyResult<()> {
        self.inner.abort(ticket).map_err(err)
    }

    /// Reports one engine step, so `stats()["steps"]` means something.
    fn note_step(&mut self) {
        self.inner.note_step();
    }

    /// Writes the score map and the layout back to the map file, atomically.
    fn save(&self) -> PyResult<()> {
        self.inner.save().map_err(err)
    }

    /// The counters of the last rebalance.
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("steps", s.steps)?;
        d.set_item("rebalances", s.rebalances)?;
        d.set_item("swaps", s.swaps)?;
        d.set_item("flips", s.flips)?;
        d.set_item("reswaps", s.reswaps)?;
        d.set_item("miss_last", s.miss_last)?;
        d.set_item("miss_worst", s.miss_worst)?;
        d.set_item("sm_miss", s.sm_miss)?;
        d.set_item("served", s.served)?;
        d.set_item("budget", s.budget)?;
        d.set_item("moved", s.moved)?;
        d.set_item("link", s.link)?;
        d.set_item("price", s.price)?;
        d.set_item("hot_keep", s.hot_keep)?;
        d.set_item("inflight", s.inflight)?;
        d.set_item("nonfinite", s.nonfinite)?;
        let r = PyDict::new(py);
        r.set_item("free", s.rejected.free)?;
        r.set_item("floor", s.rejected.floor)?;
        r.set_item("noise", s.rejected.noise)?;
        r.set_item("hyst", s.rejected.hyst)?;
        r.set_item("no_victim", s.rejected.no_victim)?;
        r.set_item("budget", s.rejected.budget)?;
        r.set_item("stage", s.rejected.stage)?;
        d.set_item("rejected", r)?;
        Ok(d)
    }

    /// The score map as a `layers x experts` float32 array (a copy: it is a diagnostic, not a hot path).
    fn scores<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let cfg = self.inner.config();
        let data = self.inner.scores().to_vec();
        let arr = ndarray::Array2::from_shape_vec((cfg.layers, cfg.experts), data)
            .map_err(|e| PyRuntimeError::new_err(format!("shape: {}", e)))?;
        Ok(PyArray2::from_owned_array(py, arr))
    }

    /// `(swap occupants, flip occupants, host rows)` of a layer.
    fn layout<'py>(&self, py: Python<'py>, layer: u32) -> PyResult<(Vec<u32>, Vec<u32>, Vec<u32>)> {
        let _ = py;
        let (swap, flip, host) = self
            .inner
            .layout(layer)
            .ok_or_else(|| PyValueError::new_err(format!("no layer {}", layer)))?;
        Ok((swap.to_vec(), flip.to_vec(), host.to_vec()))
    }

    /// Bytes a move costs on the link: two rows for a swap, one for a flip.
    fn bytes_per_row(&self) -> u64 {
        self.inner.config().row_bytes
    }

    /// Staging rows still free on the rank.
    fn staging_free(&self) -> usize {
        self.inner.staging_free()
    }

    /// Address of a host row, when `arena=True`.
    fn host_ptr(&self, layer: u32, row: u32) -> PyResult<Option<u64>> {
        Ok(self.inner.host_ptr(layer, row).map(|p| p as u64))
    }

    /// Address of a staging row, when `arena=True`.
    fn stage_ptr(&self, row: u32) -> Option<u64> {
        self.inner.stage_ptr(row).map(|p| p as u64)
    }

    /// The effective configuration, for a log line.
    fn config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let c = self.inner.config();
        let d = PyDict::new(py);
        d.set_item("layers", c.layers)?;
        d.set_item("experts", c.experts)?;
        d.set_item("swap_slots", c.swap_slots)?;
        d.set_item("flip_slots", c.flip_slots)?;
        if c.per_layer_geometry() {
            d.set_item("swap_per_layer", c.swap_per_layer.clone())?;
            d.set_item("flip_per_layer", c.flip_per_layer.clone())?;
        }
        d.set_item("map_path", c.map_path.to_string_lossy().to_string())?;
        d.set_item("decay", c.decay)?;
        d.set_item("payback", c.payback)?;
        d.set_item("routes_per_score", c.routes_per_score())?;
        d.set_item("z", c.z)?;
        d.set_item("margin", if c.margin == Margin::Z { "z" } else { "hyst" })?;
        d.set_item("hyst", c.hyst)?;
        d.set_item("candidates", c.candidates)?;
        d.set_item("actions", c.actions)?;
        d.set_item("rows_max", c.rows_max)?;
        d.set_item("price", if c.price == PriceMode::Link { "link" } else { "miss" })?;
        d.set_item("pcie_gbs", c.pcie_gbs)?;
        d.set_item("row_bytes", c.row_bytes)?;
        d.set_item("stage_rows", c.stage_rows)?;
        Ok(d)
    }
}

impl PyResidency {
    /// Folds a whole `layers x experts` window into the counters, accepting float32, float64 or any integer dtype.
    fn fold_counts(&mut self, counts: &Bound<'_, PyAny>) -> PyResult<()> {
        let (nl, ne) = (self.inner.config().layers, self.inner.config().experts);
        if let Ok(a) = counts.extract::<PyReadonlyArray2<f32>>() {
            let v = a.as_array();
            self.check_shape(v.shape(), nl, ne)?;
            for li in 0..nl {
                for e in 0..ne {
                    let w = v[[li, e]];
                    // a non-finite value goes through so `count_value` can drop and count it: filtering it here would
                    // leave the window's NaN unreported, which is the one thing the counter exists to report
                    if w > 0.0 || !w.is_finite() {
                        self.inner.count_value(li as u32, e as u32, w);
                    }
                }
            }
        } else if let Ok(a) = counts.extract::<PyReadonlyArray2<f64>>() {
            let v = a.as_array();
            self.check_shape(v.shape(), nl, ne)?;
            for li in 0..nl {
                for e in 0..ne {
                    let w = v[[li, e]];
                    if w > 0.0 || !w.is_finite() {
                        self.inner.count_value(li as u32, e as u32, w as f32);
                    }
                }
            }
        } else if let Ok(a) = counts.extract::<PyReadonlyArray2<i64>>() {
            let v = a.as_array();
            self.check_shape(v.shape(), nl, ne)?;
            for li in 0..nl {
                for e in 0..ne {
                    let w = v[[li, e]];
                    if w > 0 {
                        self.inner.count_value(li as u32, e as u32, w as f32);
                    }
                }
            }
        } else if let Ok(a) = counts.extract::<PyReadonlyArray2<u32>>() {
            let v = a.as_array();
            self.check_shape(v.shape(), nl, ne)?;
            for li in 0..nl {
                for e in 0..ne {
                    let w = v[[li, e]];
                    if w > 0 {
                        self.inner.count_value(li as u32, e as u32, w as f32);
                    }
                }
            }
        } else {
            return Err(PyValueError::new_err("counts must be a 2-D array of float32, float64, int64 or uint32"));
        }
        Ok(())
    }

    fn check_shape(&self, shape: &[usize], nl: usize, ne: usize) -> PyResult<()> {
        if shape != [nl, ne] {
            return Err(PyValueError::new_err(format!(
                "counts must be {}x{} (layers x experts), got {}x{}",
                nl,
                ne,
                shape.first().copied().unwrap_or(0),
                shape.get(1).copied().unwrap_or(0)
            )));
        }
        Ok(())
    }
}

/// The module: `import expert_residency`.
#[pymodule]
fn expert_residency(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyResidency>()?;
    m.add_class::<PyMove>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add(
        "__doc__",
        "Adaptive expert-residency policy: hot map, swap/flip slot memory, LFU move mathematics.\n\
         Build with Residency(...), feed routes with count(), ask for moves with rebalance(), publish them with complete().",
    )?;
    Ok(())
}
