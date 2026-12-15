//! BrawlOnline-style whole-machine rollback engine for Gopher64.
//!
//! Architecture:
//! - [`mem::RdramDeltaTracker`]: JIT-assisted inline dirty-page bitmap (`rdram_dirty[2048]`)
//!   + 64-byte cache-line undo-log delta snapshots + incremental 64-bit XOR RDRAM hash.
//!   Achieves sub-50 µs save/restore with zero OS signal handlers or `mprotect` syscalls.
//! - [`state::CoreSnapshot`]: Lightweight (~25 KiB) non-RDRAM guest register/event snapshot
//!   skipping 8 MiB RDRAM, 260 KiB static memory/cache tables, and 1.25 MiB Parallel-RDP blobs.
//! - Parallel-RDP resim-skip (`ui::video::set_resimulating(true)`): skips Vulkan draw calls,
//!   texture uploads, and timeline stalls during rolled-back frames while preserving exact
//!   `EVENT_TYPE_DP` cycle timing.

pub mod mem;
pub mod state;

use crate::{device, ui};
use mem::{RdramDeltaTracker, RestoreProfile, SnapshotProfile};
use state::CoreSnapshot;
use std::collections::VecDeque;
use std::time::Instant;

/// Rolling timing telemetry for rollback saves, restores, and resimulation.
#[derive(Debug, Default, Clone)]
pub struct RollbackTimings {
    pub snapshots: u64,
    pub restores: u64,
    pub resim_frames: u64,
    pub total_snap_us: f64,
    pub max_snap_us: f64,
    pub total_dirty_pages: u64,
    pub total_dirty_granules: u64,
    pub total_restore_us: f64,
    pub max_restore_us: f64,
    pub total_granules_restored: u64,
    pub total_resim_ms: f64,
    pub max_resim_frame_ms: f64,
}

impl RollbackTimings {
    pub fn record_snapshot(&mut self, p: SnapshotProfile) {
        self.snapshots += 1;
        self.total_snap_us += p.elapsed_us;
        if p.elapsed_us > self.max_snap_us {
            self.max_snap_us = p.elapsed_us;
        }
        self.total_dirty_pages += p.dirty_pages as u64;
        self.total_dirty_granules += p.dirty_granules as u64;
    }

    pub fn record_restore(&mut self, p: RestoreProfile) {
        self.restores += 1;
        self.total_restore_us += p.elapsed_us;
        if p.elapsed_us > self.max_restore_us {
            self.max_restore_us = p.elapsed_us;
        }
        self.total_granules_restored += p.granules_applied as u64;
    }

    pub fn record_resim_frame(&mut self, ms: f64) {
        self.resim_frames += 1;
        self.total_resim_ms += ms;
        if ms > self.max_resim_frame_ms {
            self.max_resim_frame_ms = ms;
        }
    }
}

/// Built-in local synthetic rollback determinism & performance self-test (`GOPHER64_ROLLBACK_TEST=<depth>`).
struct LocalSelfTest {
    depth: i32,
    interval: i32,
    warmup_frames: i32,
    cycle_start_frame: i32,
    /// Recorded `(frame, ram_hash, core_hash, inputs)` during `RunA`.
    run_a: Vec<(i32, u64, u64, [ui::input::InputData; 4])>,
    /// When `Some(idx)`, we are re-simulating `run_a[idx]` and comparing hashes against `RunA`.
    resim_idx: Option<usize>,
    cycles_passed: u64,
    mismatches: u64,
}

impl LocalSelfTest {
    fn from_env() -> Option<Self> {
        let depth: i32 = std::env::var("GOPHER64_ROLLBACK_TEST")
            .ok()?
            .parse()
            .ok()?;
        if depth <= 0 {
            return None;
        }
        let interval: i32 = std::env::var("GOPHER64_ROLLBACK_TEST_INTERVAL")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(30)
            .max(depth + 2);
        let warmup_frames: i32 = std::env::var("GOPHER64_ROLLBACK_TEST_WARMUP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(60);
        Some(Self {
            depth: depth.min(16),
            interval,
            warmup_frames,
            cycle_start_frame: -1,
            run_a: Vec::with_capacity(16),
            resim_idx: None,
            cycles_passed: 0,
            mismatches: 0,
        })
    }
}

pub struct RollbackEngine {
    pub mem: RdramDeltaTracker,
    core_snaps: VecDeque<CoreSnapshot>,
    core_pool: Vec<CoreSnapshot>,
    pub sim_frame: i32,
    pub max_audio_frame: i32,
    pub resimulating: bool,
    pub replaying_audio: bool,
    pub mute_audio: bool,
    pub current_inputs: Option<[ui::input::InputData; 4]>,
    pub timings: RollbackTimings,
    last_resim_start: Option<Instant>,
    self_test: Option<LocalSelfTest>,
}

impl RollbackEngine {
    pub fn from_env() -> Option<Box<Self>> {
        let self_test = LocalSelfTest::from_env();
        let enabled = self_test.is_some()
            || std::env::var_os("GOPHER64_ROLLBACK").is_some();
        if !enabled {
            return None;
        }
        let mute_audio = std::env::var_os("GOPHER64_MUTE_AUDIO").is_some();
        Some(Box::new(Self {
            mem: RdramDeltaTracker::new(),
            core_snaps: VecDeque::with_capacity(32),
            core_pool: Vec::with_capacity(32),
            sim_frame: 0,
            max_audio_frame: 0,
            resimulating: false,
            replaying_audio: false,
            mute_audio,
            current_inputs: None,
            timings: RollbackTimings::default(),
            last_resim_start: None,
            self_test,
        }))
    }

    pub fn is_active(&self) -> bool {
        self.mem.is_armed()
    }

    /// Capture a full lightweight snapshot (`RdramDeltaTracker` + `CoreSnapshot`) for `frame`.
    /// Returns `(snap_id, ram_hash, core_hash)`.
    pub fn save_frame(&mut self, device: &mut device::Device, frame: i32) -> (u64, u64, u64) {
        let (snap_id, ram_hash) = if !self.mem.is_armed() {
            self.core_snaps.clear();
            self.mem
                .init(frame, &device.rdram.mem, &mut device.jit.cpu_tracking.rdram_dirty)
        } else {
            let (id, hash, prof) = self.mem.snapshot(
                frame,
                &device.rdram.mem,
                &mut device.jit.cpu_tracking.rdram_dirty,
            );
            self.timings.record_snapshot(prof);
            (id, hash)
        };

        let core_hash = if let Some(mut pooled) = self.core_pool.pop() {
            pooled.capture_from(device, snap_id, frame);
            let ch = pooled.core_hash;
            self.core_snaps.push_back(pooled);
            ch
        } else {
            let snap = CoreSnapshot::from_device(device, snap_id, frame);
            let ch = snap.core_hash;
            self.core_snaps.push_back(snap);
            ch
        };

        // Keep bounded ring (max 24 frames).
        if self.core_snaps.len() > 24 {
            let min_frame = frame - 20;
            self.prune_older_than(min_frame);
        }

        (snap_id, ram_hash, core_hash)
    }

    /// Restore both RDRAM delta logs and `CoreSnapshot` back to `frame`.
    pub fn load_frame(&mut self, device: &mut device::Device, frame: i32) -> bool {
        let Some(pos) = self.core_snaps.iter().rposition(|s| s.frame == frame) else {
            return false;
        };
        let target_snap_id = self.core_snaps[pos].snap_id;

        let ct = &mut device.jit.cpu_tracking;
        let rdram_dirty = &mut ct.rdram_dirty;
        let code_pages = &ct.code_pages;
        let code_words = &ct.code_words;
        let dirty_pages = &mut ct.dirty_pages;
        let any_dirty = &mut ct.any_dirty;
        let Some(prof) = self.mem.restore(
            target_snap_id,
            &mut device.rdram.mem,
            rdram_dirty,
            |off, len| {
                // Invalidate CPU JIT code ONLY if restored granule overlaps compiled code words!
                let end_addr = off.saturating_add(len.saturating_sub(1));
                let start_page = (off >> 12) as usize;
                let end_page = (end_addr >> 12) as usize;
                let last = end_page.min(crate::jit::CPU_JIT_PAGES - 1);
                for page in start_page..=last {
                    let word = page >> 6;
                    let bit = 1u64 << (page & 63);
                    if (code_pages[word] & bit) == 0 {
                        continue;
                    }
                    let page_start = (page as u32) << 12;
                    let lo = off.max(page_start);
                    let hi = end_addr.min(page_start + 0xFFF);
                    let w0 = ((lo >> 2) & 0x3FF) as usize;
                    let w1 = ((hi >> 2) & 0x3FF) as usize;
                    let c0 = w0 >> 6;
                    let c1 = w1 >> 6;
                    let hit = code_words[page]
                        .iter()
                        .enumerate()
                        .take(c1 + 1)
                        .skip(c0)
                        .any(|(c, &chunk_bits)| {
                            let lo_b = if c == c0 { w0 & 63 } else { 0 };
                            let hi_b = if c == c1 { w1 & 63 } else { 63 };
                            let m = (u64::MAX >> (63 - (hi_b - lo_b))) << lo_b;
                            (chunk_bits & m) != 0
                        });
                    if hit {
                        dirty_pages[word] |= bit;
                        *any_dirty = true;
                    }
                }
            },
        ) else {
            return false;
        };
        self.timings.record_restore(prof);

        while self.core_snaps.len() > pos + 1 {
            if let Some(old) = self.core_snaps.pop_back()
                && self.core_pool.len() < 48
            {
                self.core_pool.push(old);
            }
        }
        if let Some(target) = self.core_snaps.back() {
            target.restore_into(device);
        }
        self.sim_frame = frame;
        true
    }

    pub fn prune_older_than(&mut self, min_frame: i32) {
        self.mem.prune_older_than(min_frame);
        while self.core_snaps.len() > 1 {
            let should_drop = self
                .core_snaps
                .front()
                .is_some_and(|s| s.frame < min_frame);
            if !should_drop {
                break;
            }
            if let Some(old) = self.core_snaps.pop_front()
                && self.core_pool.len() < 48
            {
                self.core_pool.push(old);
            }
        }
    }

    pub fn set_resimulating(&mut self, resim: bool) {
        if self.resimulating != resim {
            self.resimulating = resim;
            ui::video::set_resimulating(resim);
        }
    }
}

/// True when either legacy GGRS netplay or the BrawlOnline rollback engine is resimulating.
#[inline]
pub fn is_resimulating(device: &device::Device) -> bool {
    device
        .rollback
        .as_ref()
        .is_some_and(|r| r.resimulating)
}

/// True when audio output should be suppressed (replaying already-submitted audio or muted).
#[inline]
pub fn suppress_audio(device: &device::Device) -> bool {
    device
        .rollback
        .as_ref()
        .is_some_and(|r| r.replaying_audio || r.mute_audio)
}

/// Optional deterministic input override for controller channel `0..4`.
#[inline]
pub fn override_input(device: &device::Device, channel: usize) -> Option<ui::input::InputData> {
    if channel < 4 {
        device
            .rollback
            .as_ref()
            .and_then(|r| r.current_inputs.map(|arr| arr[channel]))
    } else {
        None
    }
}

/// Executed at every VI frame boundary (`device::vi::update_screen`) when `device.rollback` is active.
pub fn on_frame_boundary(device: &mut device::Device) {
    let Some(mut rb) = device.rollback.take() else {
        return;
    };

    if let Some(t0) = rb.last_resim_start.take() {
        rb.timings.record_resim_frame(t0.elapsed().as_secs_f64() * 1e3);
    }

    // Drive local synthetic rollback self-test if configured (`GOPHER64_ROLLBACK_TEST=<depth>`).
    if rb.self_test.is_some() {
        handle_self_test_boundary(&mut rb, device);
    }

    device.rollback = Some(rb);
}

fn handle_self_test_boundary(rb: &mut RollbackEngine, device: &mut device::Device) {
    let cur_frame = rb.sim_frame;

    // 1. Capture snapshot at current frame boundary.
    let (_snap_id, ram_hash, core_hash) = rb.save_frame(device, cur_frame);

    let st = rb.self_test.as_mut().unwrap();

    // Case A: currently inside a resimulation pass (`RunB`), verifying bit-exact determinism!
    if let Some(idx) = st.resim_idx {
        let (exp_frame, exp_ram, exp_core, _) = st.run_a[idx];
        if exp_frame != cur_frame || exp_ram != ram_hash || exp_core != core_hash {
            st.mismatches += 1;
            eprintln!(
                "[ROLLBACK-TEST] MISMATCH at frame={} (step {}/{}): ram={:#018x} (exp {:#018x}) core={:#018x} (exp {:#018x})",
                cur_frame,
                idx,
                st.depth,
                ram_hash,
                exp_ram,
                core_hash,
                exp_core
            );
        }

        if idx + 1 < st.run_a.len() {
            // Advance to next resim frame: `run_a[idx].3` produced state `run_a[idx + 1]`.
            let next_idx = idx + 1;
            let next_inputs = st.run_a[idx].3;
            st.resim_idx = Some(next_idx);
            let is_last_resim = next_idx + 1 == st.run_a.len();
            rb.current_inputs = Some(next_inputs);
            rb.sim_frame = cur_frame + 1;
            rb.replaying_audio = rb.sim_frame <= rb.max_audio_frame;
            // Keep RDP skipped for all intermediate resim frames; render normally on the final frame.
            rb.set_resimulating(!is_last_resim);
            rb.last_resim_start = if !is_last_resim {
                Some(Instant::now())
            } else {
                None
            };
            return;
        }

        // Finished entire `RunB` cycle!
        st.resim_idx = None;
        st.run_a.clear();
        st.cycles_passed += 1;
        let cycles = st.cycles_passed;
        let mismatches = st.mismatches;
        let depth = st.depth;
        rb.current_inputs = None;
        rb.set_resimulating(false);
        rb.replaying_audio = false;

        if cycles == 1 || cycles.is_multiple_of(5) {
            let t = &rb.timings;
            let avg_snap = if t.snapshots > 0 {
                t.total_snap_us / t.snapshots as f64
            } else {
                0.0
            };
            let avg_rest = if t.restores > 0 {
                t.total_restore_us / t.restores as f64
            } else {
                0.0
            };
            let avg_pages = if t.snapshots > 0 {
                t.total_dirty_pages as f64 / t.snapshots as f64
            } else {
                0.0
            };
            let avg_gran = if t.snapshots > 0 {
                t.total_dirty_granules as f64 / t.snapshots as f64
            } else {
                0.0
            };
            let avg_resim = if t.resim_frames > 0 {
                t.total_resim_ms / t.resim_frames as f64
            } else {
                0.0
            };
            eprintln!(
                "[ROLLBACK-TEST] depth={} cycles={} mismatches={} | snap={:.1}us (max {:.1}us, {:.0}pg/{:.0}gr) | restore={:.1}us (max {:.1}us) | resim={:.2}ms/f (max {:.2}ms)",
                depth,
                cycles,
                mismatches,
                avg_snap,
                t.max_snap_us,
                avg_pages,
                avg_gran,
                avg_rest,
                t.max_restore_us,
                avg_resim,
                t.max_resim_frame_ms,
            );
        }
    }

    // Case B: normal `RunA` execution (recording inputs + hashes during a test window).
    let st = rb.self_test.as_mut().unwrap();
    if cur_frame >= st.warmup_frames {
        if st.run_a.is_empty() && (cur_frame - st.warmup_frames) % st.interval == 0 {
            st.cycle_start_frame = cur_frame;
            let mut inputs = [ui::input::InputData::default(); 4];
            for (ch, slot) in inputs.iter_mut().enumerate() {
                *slot = ui::input::get(&mut device.ui, ch);
            }
            st.run_a.push((cur_frame, ram_hash, core_hash, inputs));
            rb.current_inputs = Some(inputs);
        } else if !st.run_a.is_empty() {
            let mut inputs = [ui::input::InputData::default(); 4];
            for (ch, slot) in inputs.iter_mut().enumerate() {
                *slot = ui::input::get(&mut device.ui, ch);
            }
            st.run_a.push((cur_frame, ram_hash, core_hash, inputs));

            if st.run_a.len() as i32 > st.depth {
                // We now have `depth + 1` points: `[base, base+1, ..., base+depth]`.
                // Roll back to `cycle_start_frame` and re-simulate frames `base+1 ..= base+depth`!
                // `run_a[0].3` are the inputs that produced state `run_a[1]`.
                let base_frame = st.cycle_start_frame;
                let next_inputs = st.run_a[0].3;
                st.resim_idx = Some(1);
                let is_last_resim = st.run_a.len() == 2;
                let ok = rb.load_frame(device, base_frame);
                assert!(ok, "Rollback self-test failed to load frame {base_frame}");
                rb.current_inputs = Some(next_inputs);
                rb.sim_frame = base_frame + 1;
                rb.replaying_audio = true;
                rb.set_resimulating(!is_last_resim);
                rb.last_resim_start = if !is_last_resim {
                    Some(Instant::now())
                } else {
                    None
                };
                return;
            }
            rb.current_inputs = Some(inputs);
        } else {
            rb.current_inputs = None;
        }
    }

    rb.sim_frame = cur_frame + 1;
    rb.max_audio_frame = rb.max_audio_frame.max(rb.sim_frame);
    rb.replaying_audio = false;
    rb.set_resimulating(false);
}
