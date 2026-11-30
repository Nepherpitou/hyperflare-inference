//! Everything that decides a move is a value here, so the caller owns the physical layout and fuse-layout choices while
//! the library owns the policy. No field has an environment-variable fallback: the whole configuration comes from the
//! caller at initialisation, which is what makes the same code testable on a workstation and on the server.

use std::path::PathBuf;

/// How a move must beat its victim. `Z` is the statistical test on an exponentially weighted Poisson count; `Hyst` is
/// the older multiplicative rule, kept because it is a legitimate A/B and because it is what earlier runs used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Margin {
    /// `diff^2 * (1 + decay) >= z^2 * (s_c + s_a)`: a two-sigma gap by default.
    Z,
    /// `s_c > hyst * s_a`: scale-free, so it cannot express a hot-over-warm exchange.
    Hyst,
}

/// Price of one row copy. `Link` divides by the bandwidth left free, so a copy queued behind a saturated link costs
/// more; `Miss` is the older proxy that lowered the price as the miss grew.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriceMode {
    Link,
    Miss,
}

/// The residency configuration. Defaults are the tuned production values; `validate` rejects combinations that cannot
/// hold the layout invariants (at least one host row, at least one swap slot, a decay in (0,1), and so on).
#[derive(Debug, Clone)]
pub struct Config {
    /// Layers of the model (rows of the hot map).
    pub layers: usize,
    /// Experts per layer, excluding any sentinel column. The map is `layers x experts`.
    pub experts: usize,
    /// VRAM slots per layer whose occupant leaves by a byte exchange (`H2D + D2H + D2D`): 2 rows of traffic.
    pub swap_slots: usize,
    /// VRAM slots per layer whose occupant keeps its own host row: a pointer flip, 1 row of traffic.
    pub flip_slots: usize,
    /// Per-layer swap slots, overriding `swap_slots`. Empty means every layer has the uniform geometry above. The
    /// engine materialises each layer's VRAM rows from this, so the sum is the rank's slot budget and the layers need
    /// not share a capacity: a layer that routes more experts gets more rows, and `save` writes the counts it ran with.
    pub swap_per_layer: Vec<u32>,
    /// Per-layer flip slots, same length rule as `swap_per_layer`.
    pub flip_per_layer: Vec<u32>,
    /// The hot map file. It is loaded at initialisation and is also the initial layout; `save` writes it back.
    pub map_path: PathBuf,

    /// Score decay per rebalance: `s = decay * s + count`. The horizon is `1/(1-decay)` rebalances.
    pub decay: f32,
    /// Rebalances over which a copy has to earn back its traffic. Keep it tied to the decay as `2/(1-decay)`, which
    /// makes `(1-decay)*payback = 2` and therefore leaves the price independent of the decay.
    pub payback: f32,
    /// Sigma multiplier of the statistical margin.
    pub z: f32,
    /// Which margin decides a move.
    pub margin: Margin,
    /// Multiplier of the multiplicative margin.
    pub hyst: f32,
    /// Candidates per layer per rebalance: how many experts a single layer may repair forward.
    pub candidates: usize,

    /// Rows per rebalance at zero miss (the floor of the budget).
    pub actions: u32,
    /// Rows per rebalance at high miss (the ceiling of the budget).
    pub rows_max: u32,
    /// Miss at which the budget has spent half of `rows_max - actions`.
    pub miss_m0: f32,
    /// Coefficient of the `Miss` price mode.
    pub miss_c: f32,
    /// Price mode.
    pub price: PriceMode,
    /// Link ceiling in GB/s (a PCIe 4.0 x16 slot peaks near 24).
    pub pcie_gbs: f64,

    /// Bytes of one expert row on one rank. Used for the traffic accounting and the utilization estimate.
    pub row_bytes: u64,
    /// Staging rows of the rank (one staging tensor, shared by every layer): how many swaps may be in flight at once.
    pub stage_rows: usize,
    /// A swap of the same expert within this many rebalances counts as a re-swap.
    pub churn_window: u32,

    /// Own the host-row and staging arenas, so the memory model is exercised end to end without a GPU. With this off,
    /// the library still tracks every slot and row index but allocates no bytes.
    pub arena: bool,
    /// Measure the turnover of the ideal hot set each rebalance (`stats.hot_keep`).
    pub track_turnover: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            layers: 40,
            experts: 384,
            swap_slots: 230,
            flip_slots: 42,
            swap_per_layer: Vec::new(),
            flip_per_layer: Vec::new(),
            map_path: PathBuf::from("residency.map"),
            decay: 0.85,
            payback: 2.0 / (1.0 - 0.85),
            z: 2.0,
            margin: Margin::Z,
            hyst: 2.0,
            candidates: 3,
            actions: 32,
            rows_max: 128,
            miss_m0: 0.002,
            miss_c: 8.0,
            price: PriceMode::Link,
            pcie_gbs: 24.0,
            row_bytes: 6_640_000,
            stage_rows: 16,
            churn_window: 8,
            arena: true,
            track_turnover: true,
        }
    }
}

/// Why a configuration was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigError {
    NoLayers,
    TooFewExperts,
    NoSwapSlots,
    NoHostRows,
    LayerCountMismatch,
    EmptyMapPath,
    DecayOutOfRange,
    PaybackNotPositive,
    HystNotAboveOne,
    NoCandidates,
    BudgetInverted,
    MissSmoothZero,
    LinkZero,
    RowBytesZero,
    NoStaging,
}

impl core::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            ConfigError::NoLayers => "layers must be at least 1",
            ConfigError::TooFewExperts => "experts must be at least 2",
            ConfigError::NoSwapSlots => "swap_slots must be at least 1",
            ConfigError::NoHostRows => "swap_slots + flip_slots must stay below experts: the layout needs a host row",
            ConfigError::LayerCountMismatch => {
                "swap_per_layer and flip_per_layer must both have one entry per layer"
            }
            ConfigError::EmptyMapPath => "map_path must not be empty",
            ConfigError::DecayOutOfRange => "decay must be in (0, 1)",
            ConfigError::PaybackNotPositive => "payback must be positive",
            ConfigError::HystNotAboveOne => "hyst must be above 1",
            ConfigError::NoCandidates => "candidates must be at least 1",
            ConfigError::BudgetInverted => "rows_max must be at least actions, and actions at least 1",
            ConfigError::MissSmoothZero => "miss_m0 must be positive",
            ConfigError::LinkZero => "pcie_gbs must be positive",
            ConfigError::RowBytesZero => "row_bytes must be positive",
            ConfigError::NoStaging => "stage_rows must be at least 1 when swaps are possible",
        };
        f.write_str(s)
    }
}

impl Config {
    /// True when the caller supplied a geometry per layer instead of one for all of them.
    pub fn per_layer_geometry(&self) -> bool {
        !self.swap_per_layer.is_empty() || !self.flip_per_layer.is_empty()
    }

    /// Swap slots of layer `li`.
    pub fn swap_of(&self, li: usize) -> u32 {
        self.swap_per_layer.get(li).copied().unwrap_or(self.swap_slots as u32)
    }

    /// Flip slots of layer `li`.
    pub fn flip_of(&self, li: usize) -> u32 {
        self.flip_per_layer.get(li).copied().unwrap_or(self.flip_slots as u32)
    }

    /// Routes per rebalance per score unit, times the payback: the divisor of the economic floor. At the default
    /// settings it is exactly 2, which is why the price does not depend on the decay.
    pub fn routes_per_score(&self) -> f32 {
        let per = (1.0 - self.decay) * self.payback;
        if per <= 1e-6 {
            // decay 1 leaves the score cumulative, so a score unit *is* routes
            4.0
        } else {
            per
        }
    }

    /// Rejects a configuration that cannot hold the layout invariants.
    pub fn validate(&self) -> core::result::Result<(), ConfigError> {
        if self.layers == 0 {
            return Err(ConfigError::NoLayers);
        }
        if self.experts < 2 {
            return Err(ConfigError::TooFewExperts);
        }
        if self.per_layer_geometry() {
            if self.swap_per_layer.len() != self.layers || self.flip_per_layer.len() != self.layers {
                return Err(ConfigError::LayerCountMismatch);
            }
            for li in 0..self.layers {
                let swap = self.swap_per_layer[li] as usize;
                let flip = self.flip_per_layer[li] as usize;
                if swap == 0 {
                    return Err(ConfigError::NoSwapSlots);
                }
                if swap + flip >= self.experts {
                    return Err(ConfigError::NoHostRows);
                }
            }
        } else {
            if self.swap_slots == 0 {
                return Err(ConfigError::NoSwapSlots);
            }
            if self.swap_slots + self.flip_slots >= self.experts {
                return Err(ConfigError::NoHostRows);
            }
        }
        if self.map_path.as_os_str().is_empty() {
            return Err(ConfigError::EmptyMapPath);
        }
        if !(self.decay.is_finite() && self.decay > 0.0 && self.decay < 1.0) {
            return Err(ConfigError::DecayOutOfRange);
        }
        if !(self.payback.is_finite() && self.payback > 0.0) {
            return Err(ConfigError::PaybackNotPositive);
        }
        if self.margin == Margin::Hyst && (!self.hyst.is_finite() || self.hyst <= 1.0) {
            return Err(ConfigError::HystNotAboveOne);
        }
        if self.candidates == 0 {
            return Err(ConfigError::NoCandidates);
        }
        if self.actions == 0 || self.rows_max < self.actions {
            return Err(ConfigError::BudgetInverted);
        }
        if !self.miss_m0.is_finite() || self.miss_m0 <= 0.0 {
            return Err(ConfigError::MissSmoothZero);
        }
        if !self.pcie_gbs.is_finite() || self.pcie_gbs <= 0.0 {
            return Err(ConfigError::LinkZero);
        }
        if self.row_bytes == 0 {
            return Err(ConfigError::RowBytesZero);
        }
        if self.stage_rows == 0 {
            return Err(ConfigError::NoStaging);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid_and_price_neutral_in_decay() {
        let c = Config::default();
        assert!(c.validate().is_ok());
        // (1-d)*payback == 2 for any decay whose payback stays tied
        for d in [0.70f32, 0.85, 0.90, 0.93] {
            let mut c = c.clone();
            c.decay = d;
            c.payback = 2.0 / (1.0 - d);
            assert!((c.routes_per_score() - 2.0).abs() < 1e-5, "decay {} gave {}", d, c.routes_per_score());
        }
    }

    #[test]
    fn validation_rejects_broken_layouts() {
        let c = Config { swap_slots: Config::default().experts, ..Config::default() };
        assert_eq!(c.validate(), Err(ConfigError::NoHostRows));
        let c = Config { decay: 1.0, ..Config::default() };
        assert_eq!(c.validate(), Err(ConfigError::DecayOutOfRange));
        let c = Config { rows_max: Config::default().actions - 1, ..Config::default() };
        assert_eq!(c.validate(), Err(ConfigError::BudgetInverted));
    }
}
