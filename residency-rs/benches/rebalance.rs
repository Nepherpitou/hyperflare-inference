//! Throughput at the production shape: 40 layers, 384 experts, 230 swap rows, 42 flip rows per layer.
//!
//! `harness = false`, so it is a plain binary: `cargo bench --bench rebalance`.

use std::time::Instant;

use expert_residency::{Config, Residency};

/// xorshift: a deterministic traffic generator, so two runs measure the same thing.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 33) as u32
    }
}

fn main() {
    let dir = std::env::temp_dir().join("residency-bench");
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = Config {
        layers: 40,
        experts: 384,
        swap_slots: 230,
        flip_slots: 42,
        map_path: dir.join("map.bin"),
        arena: false,
        ..Config::default()
    };
    let _ = std::fs::remove_file(&cfg.map_path);
    let mut r = Residency::new(cfg).unwrap();

    // 12 streams x 6 experts x 6 rows per step, 16 steps per rebalance: the production decode pattern
    const STREAMS: usize = 12;
    const ROWS: usize = 6;
    const EXPERTS: usize = 6;
    const EVERY: usize = 16;
    // each stream carries its own six experts per layer: a routed MoE picks per layer, so the hot set of each layer
    // differs while the topic of the conversation is what stays stable
    let mut streams = vec![vec![[0u32; EXPERTS]; 40]; STREAMS];
    let mut rng = Rng(0x5eed_1234);
    for st in streams.iter_mut() {
        for layer in st.iter_mut() {
            for e in layer.iter_mut() {
                *e = rng.next() % 384;
            }
        }
    }

    // warm up: a few hundred rebalances settle the layout into a realistic occupation
    for sweep in 0..200 {
        for step in 0..EVERY {
            for (si, st) in streams.iter_mut().enumerate() {
                // a topic switch is rare (about one stream's experts per five rebalances of this sweep); the rest of
                // the time the same experts are re-used, which is what the residency is supposed to keep resident
                if (sweep + si) % 5 == 0 && step == 0 {
                    let li = rng.next() as usize % 40;
                    let slot = rng.next() as usize % EXPERTS;
                    st[li][slot] = rng.next() % 384;
                }
                for (li, layer) in st.iter().enumerate() {
                    for &e in layer.iter() {
                        for _ in 0..ROWS {
                            r.count(li as u32, e);
                        }
                    }
                }
            }
        }
        let tickets: Vec<u32> = r.rebalance_after(0.39).iter().map(|m| m.ticket).collect();
        for t in tickets {
            r.complete(t).unwrap();
        }
    }

    // measure the count path: 12 streams x 6 experts x 6 rows x 40 layers per step
    let iters = 200usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        for st in streams.iter() {
            for (li, layer) in st.iter().enumerate() {
                for &e in layer.iter() {
                    for _ in 0..ROWS {
                        r.count(li as u32, e);
                    }
                }
            }
        }
    }
    let count_ns = t0.elapsed().as_nanos() / iters as u128;
    let counts_per_step = STREAMS * EXPERTS * ROWS * 40;

    // measure the rebalance and the completions
    let mut moves_total = 0usize;
    let mut rows_total = 0u64;
    let t0 = Instant::now();
    for it in 0..iters {
        // keep one expert of one stream moving per rebalance, so the measured step includes the selection, the ranking
        // and the move bookkeeping rather than the steady state where nothing has to move
        let li = rng.next() as usize % 40;
        let slot = rng.next() as usize % EXPERTS;
        streams[it % STREAMS][li][slot] = rng.next() % 384;
        for &e in streams[it % STREAMS][li].iter() {
            for _ in 0..ROWS {
                r.count(li as u32, e);
            }
        }
        let row_bytes = r.config().row_bytes;
        let moves: Vec<_> = r.rebalance_after(0.39).to_vec();
        let tickets: Vec<(u32, u64)> = moves.iter().map(|m| (m.ticket, r.bytes_for(m))).collect();
        let _ = row_bytes;
        rows_total += tickets.iter().map(|(_, b)| *b / r.config().row_bytes).sum::<u64>();
        moves_total += tickets.len();
        for (t, _) in tickets {
            r.complete(t).unwrap();
        }
    }
    let reb_ns = t0.elapsed().as_nanos() / iters as u128;
    let st = r.stats();
    println!("shape: {} layers x {} experts, {} swap + {} flip rows per layer", 40, 384, 230, 42);
    println!("count:    {:6.1} us for {} routes ({} counts)", count_ns as f64 / 1000.0, counts_per_step, counts_per_step);
    println!("rebalance:{:6.1} us per call", reb_ns as f64 / 1000.0);
    println!(
        "moves:    {:6.2} per rebalance, {:.1} rows per rebalance, {:.2} ms of link at 24 GB/s",
        moves_total as f64 / iters as f64,
        rows_total as f64 / iters as f64,
        rows_total as f64 / iters as f64 * 6.64e6 / 24e9 * 1e3
    );
    println!(
        "state:    miss {:.2} %, hot_keep {:.1} %, budget {:.1} rows, price x{:.2}, rejections free {} floor {} noise {} no-victim {} budget {} stage {}",
        st.miss_last * 100.0,
        st.hot_keep * 100.0,
        st.budget,
        st.price,
        st.rejected.free,
        st.rejected.floor,
        st.rejected.noise,
        st.rejected.no_victim,
        st.rejected.budget,
        st.rejected.stage
    );
    let _ = std::fs::remove_file(&r.config().map_path);
}
