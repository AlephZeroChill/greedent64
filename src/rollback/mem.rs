//! Aggressive JIT-assisted dirty-page + 64-byte granule undo-log RDRAM rollback tracker.
//!
//! Instead of copying all 4–8 MiB of N64 RDRAM on every frame (or using OS-specific
//! `mprotect` + `SIGSEGV`/VEH page-fault traps), our Cranelift CPU JIT marks a 2 KiB
//! inline dirty-page byte array (`device.jit.cpu_tracking.rdram_dirty[phys >> 12] = 1`)
//! in a single store instruction on every fast RDRAM write, and every DMA/slow-write
//! marks its page range as well.
//!
//! At each frame boundary:
//! - [`RdramDeltaTracker::snapshot`] scans the 2 KiB bitmap 8 bytes at a time, diffs ONLY
//!   dirty 4 KiB pages in 64-byte cache-line granules against a flat 4–8 MiB shadow buffer,
//!   appends modified `(offset, old_64_bytes)` entries to a pooled undo log, and updates an
//!   incremental 64-bit XOR hash of full RDRAM in the same pass.
//! - [`RdramDeltaTracker::restore`] reverts any uncommitted dirty pages since the latest
//!   snapshot from `shadow`, then rewinds undo logs in reverse chronological order—touching
//!   only the changed 64-byte cache lines (~10–30 µs typical) with zero heap churn.

use crate::jit::CPU_JIT_PAGES;
use std::collections::VecDeque;
use std::time::Instant;

pub const PAGE_SIZE: usize = 4096;
pub const GRANULE_SIZE: usize = 64;
const GRANULES_PER_PAGE: usize = PAGE_SIZE / GRANULE_SIZE;

/// Deterministic 64-bit hash of a 64-byte RDRAM granule at byte offset `offset`.
/// Pure integer arithmetic (bit-identical across x86-64 and AArch64, Windows/macOS/Linux).
#[inline(always)]
fn hash_granule(offset: u32, bytes: &[u8; GRANULE_SIZE]) -> u64 {
    let mut h = (offset as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xbf58_476d_1ce4_e5b9;
    let chunks = bytes.as_chunks::<8>().0;
    for &c in chunks {
        let w = u64::from_le_bytes(c);
        h ^= w.wrapping_mul(0x94d0_49bb_1331_11eb);
        h = h.rotate_left(27).wrapping_mul(0x2545_f491_4f6c_dd1d);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

#[derive(Clone, Copy)]
struct GranuleUndo {
    offset: u32,
    old_bytes: [u8; GRANULE_SIZE],
}

struct DeltaLog {
    snap_id: u64,
    frame: i32,
    /// Full incremental RDRAM XOR hash *at* this snapshot.
    ram_hash: u64,
    /// Pre-snapshot 64-byte values needed to rewind from this snapshot back to the previous one.
    /// Empty for the baseline S0 entry (never rewound past).
    undos: Vec<GranuleUndo>,
}

impl DeltaLog {
    fn new() -> Self {
        Self {
            snap_id: 0,
            frame: 0,
            ram_hash: 0,
            undos: Vec::with_capacity(2048),
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct SnapshotProfile {
    pub dirty_pages: usize,
    pub dirty_granules: usize,
    pub elapsed_us: f64,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct RestoreProfile {
    pub live_dirty_pages: usize,
    pub logs_rewound: usize,
    pub granules_applied: usize,
    pub elapsed_us: f64,
}

pub struct RdramDeltaTracker {
    shadow: Vec<u8>,
    ram_hash: u64,
    next_snap_id: u64,
    logs: VecDeque<DeltaLog>,
    pool: Vec<DeltaLog>,
}

impl RdramDeltaTracker {
    pub fn new() -> Self {
        Self {
            shadow: Vec::new(),
            ram_hash: 0,
            next_snap_id: 1,
            logs: VecDeque::with_capacity(32),
            pool: Vec::with_capacity(32),
        }
    }

    pub fn is_armed(&self) -> bool {
        !self.shadow.is_empty()
    }

    /// Initialize baseline snapshot `S0` from current RDRAM and clear all dirty flags.
    pub fn init(
        &mut self,
        frame: i32,
        rdram: &[u8],
        dirty: &mut [u8; CPU_JIT_PAGES],
    ) -> (u64, u64) {
        self.logs.clear();
        self.shadow.resize(rdram.len(), 0);
        self.shadow.copy_from_slice(rdram);
        dirty.fill(0);

        self.ram_hash = Self::compute_full_hash(&self.shadow);
        let snap_id = self.next_snap_id;
        self.next_snap_id += 1;

        let mut base = self.take_pooled_log();
        base.snap_id = snap_id;
        base.frame = frame;
        base.ram_hash = self.ram_hash;
        base.undos.clear();
        self.logs.push_back(base);

        (snap_id, self.ram_hash)
    }

    /// Compute full RDRAM XOR hash using the exact same 64-byte granule hash (for S0 / verify).
    pub fn compute_full_hash(rdram: &[u8]) -> u64 {
        let mut acc: u64 = 0;
        let granules = rdram.as_chunks::<GRANULE_SIZE>().0;
        for (idx, g) in granules.iter().enumerate() {
            acc ^= hash_granule((idx * GRANULE_SIZE) as u32, g);
        }
        acc
    }

    #[inline]
    pub fn ram_hash(&self) -> u64 {
        self.ram_hash
    }

    #[inline]
    pub fn active_log_count(&self) -> usize {
        self.logs.len()
    }

    fn take_pooled_log(&mut self) -> DeltaLog {
        self.pool.pop().unwrap_or_else(DeltaLog::new)
    }

    fn recycle_log(&mut self, mut log: DeltaLog) {
        log.undos.clear();
        if self.pool.len() < 64 {
            self.pool.push(log);
        }
    }

    #[inline]
    fn diff_dirty_page(
        page: usize,
        rdram: &[u8],
        shadow: &mut [u8],
        hash: &mut u64,
        undos: &mut Vec<GranuleUndo>,
    ) -> usize {
        let page_off = page * PAGE_SIZE;
        let live_g = rdram[page_off..page_off + PAGE_SIZE]
            .as_chunks::<GRANULE_SIZE>()
            .0;
        let shad_g = shadow[page_off..page_off + PAGE_SIZE]
            .as_chunks_mut::<GRANULE_SIZE>()
            .0;
        let mut dirty_granules = 0usize;
        for gi in 0..GRANULES_PER_PAGE {
            if live_g[gi] != shad_g[gi] {
                let off = (page_off + gi * GRANULE_SIZE) as u32;
                let old_bytes = shad_g[gi];
                let new_bytes = live_g[gi];
                *hash ^= hash_granule(off, &old_bytes) ^ hash_granule(off, &new_bytes);
                shad_g[gi] = new_bytes;
                undos.push(GranuleUndo {
                    offset: off,
                    old_bytes,
                });
                dirty_granules += 1;
            }
        }
        dirty_granules
    }

    /// Capture all changes since the previous snapshot into a new delta log, update `shadow`
    /// and the incremental `ram_hash`, and clear `dirty`.
    pub fn snapshot(
        &mut self,
        frame: i32,
        rdram: &[u8],
        dirty: &mut [u8; CPU_JIT_PAGES],
    ) -> (u64, u64, SnapshotProfile) {
        let t0 = Instant::now();
        let num_pages = (rdram.len() / PAGE_SIZE).min(CPU_JIT_PAGES);
        let mut log = self.take_pooled_log();
        let mut dirty_pages = 0usize;
        let mut dirty_granules = 0usize;
        let mut hash = self.ram_hash;

        // Scan 8 dirty flags at a time (2 KiB -> 256 u64 words) to skip clean regions in ~50 ns.
        let word_count = num_pages / 8;
        for w in 0..word_count {
            let base_page = w * 8;
            let flags = u64::from_ne_bytes(dirty[base_page..base_page + 8].try_into().unwrap());
            if flags == 0 {
                continue;
            }
            dirty[base_page..base_page + 8].fill(0);

            for lane in 0..8 {
                if ((flags >> (lane * 8)) & 0xFF) == 0 {
                    continue;
                }
                dirty_pages += 1;
                dirty_granules += Self::diff_dirty_page(
                    base_page + lane,
                    rdram,
                    &mut self.shadow,
                    &mut hash,
                    &mut log.undos,
                );
            }
        }

        // Handle any trailing pages if `num_pages` is not a multiple of 8.
        for (page, flag) in dirty
            .iter_mut()
            .enumerate()
            .take(num_pages)
            .skip(word_count * 8)
        {
            if *flag == 0 {
                continue;
            }
            *flag = 0;
            dirty_pages += 1;
            dirty_granules +=
                Self::diff_dirty_page(page, rdram, &mut self.shadow, &mut hash, &mut log.undos);
        }

        self.ram_hash = hash;
        let snap_id = self.next_snap_id;
        self.next_snap_id += 1;
        log.snap_id = snap_id;
        log.frame = frame;
        log.ram_hash = hash;
        self.logs.push_back(log);

        let prof = SnapshotProfile {
            dirty_pages,
            dirty_granules,
            elapsed_us: t0.elapsed().as_secs_f64() * 1e6,
        };
        (snap_id, hash, prof)
    }

    /// Rewind RDRAM, `shadow`, and `ram_hash` back to `target_snap_id` (keeping `target_snap_id`
    /// in the log ring so subsequent rollbacks can target it again).
    /// Calls `on_rdram_restored(offset, len)` for every restored range so the CPU JIT invalidates
    /// ONLY if a restored range actually overlaps compiled code words.
    pub fn restore<F: FnMut(u32, u32)>(
        &mut self,
        target_snap_id: u64,
        rdram: &mut [u8],
        dirty: &mut [u8; CPU_JIT_PAGES],
        mut on_rdram_restored: F,
    ) -> Option<RestoreProfile> {
        let t0 = Instant::now();
        let target_pos = self.logs.iter().position(|l| l.snap_id == target_snap_id)?;

        // 1. Revert any uncommitted live writes made since the newest snapshot.
        let num_pages = (rdram.len() / PAGE_SIZE).min(CPU_JIT_PAGES);
        let mut live_dirty_pages = 0usize;
        let word_count = num_pages / 8;
        for w in 0..word_count {
            let base_page = w * 8;
            let flags = u64::from_ne_bytes(dirty[base_page..base_page + 8].try_into().unwrap());
            if flags == 0 {
                continue;
            }
            dirty[base_page..base_page + 8].fill(0);
            for lane in 0..8 {
                if ((flags >> (lane * 8)) & 0xFF) == 0 {
                    continue;
                }
                let page = base_page + lane;
                let off = page * PAGE_SIZE;
                rdram[off..off + PAGE_SIZE].copy_from_slice(&self.shadow[off..off + PAGE_SIZE]);
                on_rdram_restored(off as u32, PAGE_SIZE as u32);
                live_dirty_pages += 1;
            }
        }
        for (page, flag) in dirty
            .iter_mut()
            .enumerate()
            .take(num_pages)
            .skip(word_count * 8)
        {
            if *flag != 0 {
                *flag = 0;
                let off = page * PAGE_SIZE;
                rdram[off..off + PAGE_SIZE].copy_from_slice(&self.shadow[off..off + PAGE_SIZE]);
                on_rdram_restored(off as u32, PAGE_SIZE as u32);
                live_dirty_pages += 1;
            }
        }

        // 2. Pop and unwind delta logs newer than `target_snap_id` in reverse order.
        let mut logs_rewound = 0usize;
        let mut granules_applied = 0usize;
        while self.logs.len() > target_pos + 1 {
            let log = self.logs.pop_back().unwrap();
            for u in log.undos.iter().rev() {
                let off = u.offset as usize;
                rdram[off..off + GRANULE_SIZE].copy_from_slice(&u.old_bytes);
                self.shadow[off..off + GRANULE_SIZE].copy_from_slice(&u.old_bytes);
                on_rdram_restored(u.offset, GRANULE_SIZE as u32);
                granules_applied += 1;
            }
            self.recycle_log(log);
            logs_rewound += 1;
        }

        if let Some(target) = self.logs.back() {
            self.ram_hash = target.ram_hash;
        }

        Some(RestoreProfile {
            live_dirty_pages,
            logs_rewound,
            granules_applied,
            elapsed_us: t0.elapsed().as_secs_f64() * 1e6,
        })
    }

    /// Rewind back to the newest snapshot matching `frame`.
    pub fn restore_by_frame<F: FnMut(u32, u32)>(
        &mut self,
        frame: i32,
        rdram: &mut [u8],
        dirty: &mut [u8; CPU_JIT_PAGES],
        on_rdram_restored: F,
    ) -> Option<RestoreProfile> {
        let snap_id = self
            .logs
            .iter()
            .rev()
            .find(|l| l.frame == frame)
            .map(|l| l.snap_id)?;
        self.restore(snap_id, rdram, dirty, on_rdram_restored)
    }

    /// Drop snapshots strictly older than `min_frame`, keeping at least the baseline entry.
    pub fn prune_older_than(&mut self, min_frame: i32) {
        while self.logs.len() > 1 {
            let should_drop = self
                .logs
                .front()
                .is_some_and(|front| front.frame < min_frame);
            if !should_drop {
                break;
            }
            if let Some(old) = self.logs.pop_front() {
                self.recycle_log(old);
            }
        }
        if let Some(front) = self.logs.front_mut() {
            front.undos.clear();
        }
    }

    /// Diagnostic check: verify every non-dirty page in `rdram` matches `shadow` byte-for-byte
    /// (excluding optional framebuffer/Z-buffer ranges written directly by Vulkan GPU).
    /// Returns the count of mismatched pages (should be `0` when all CPU+DMA writes mark dirty).
    pub fn verify_shadow(
        &self,
        rdram: &[u8],
        dirty: &[u8; CPU_JIT_PAGES],
        exclude_ranges: &[(usize, usize)],
    ) -> usize {
        let num_pages = (rdram.len() / PAGE_SIZE).min(CPU_JIT_PAGES);
        let mut bad = 0usize;
        for (page, &flag) in dirty.iter().enumerate().take(num_pages) {
            if flag != 0 {
                continue;
            }
            let off = page * PAGE_SIZE;
            let end = off + PAGE_SIZE;
            if exclude_ranges.iter().any(|&(a, b)| off < b && end > a) {
                continue;
            }
            if rdram[off..end] != self.shadow[off..end] {
                bad += 1;
            }
        }
        bad
    }
}

impl Default for RdramDeltaTracker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_snapshot_restore_and_hash_roundtrip() {
        let mut rdram = vec![0u8; 4 * 1024 * 1024];
        for (i, b) in rdram.iter_mut().enumerate() {
            *b = (i.wrapping_mul(31) ^ (i >> 8)) as u8;
        }
        let mut dirty = [0u8; CPU_JIT_PAGES];
        let mut tracker = RdramDeltaTracker::new();

        let (s0, h0) = tracker.init(0, &rdram, &mut dirty);
        assert_eq!(h0, RdramDeltaTracker::compute_full_hash(&rdram));
        let snap0_bytes = rdram.clone();

        // Frame 1: mutate 2 pages
        rdram[0x2040..0x2080].fill(0xAA);
        dirty[0x2040 >> 12] = 1;
        rdram[0x15000..0x15010].fill(0x55);
        dirty[0x15000 >> 12] = 1;
        let (s1, h1, p1) = tracker.snapshot(1, &rdram, &mut dirty);
        assert_eq!(p1.dirty_pages, 2);
        assert_eq!(p1.dirty_granules, 2);
        assert_eq!(h1, RdramDeltaTracker::compute_full_hash(&rdram));
        let snap1_bytes = rdram.clone();

        // Frame 2: overwrite same granule + new page
        rdram[0x2040..0x2080].fill(0xBB);
        dirty[0x2040 >> 12] = 1;
        rdram[0x3F0000..0x3F0080].fill(0xCC);
        dirty[0x3F0000 >> 12] = 1;
        let (_s2, h2, p2) = tracker.snapshot(2, &rdram, &mut dirty);
        assert_eq!(p2.dirty_pages, 2);
        assert_eq!(p2.dirty_granules, 3);
        assert_eq!(h2, RdramDeltaTracker::compute_full_hash(&rdram));

        // Uncommitted live write after Frame 2
        rdram[0x8000] = 0x99;
        dirty[0x8000 >> 12] = 1;

        // Restore to S1 -> must match snap1_bytes and h1 exactly
        let r1 = tracker
            .restore(s1, &mut rdram, &mut dirty, |_, _| {})
            .unwrap();
        assert_eq!(r1.live_dirty_pages, 1);
        assert_eq!(r1.logs_rewound, 1);
        assert_eq!(rdram, snap1_bytes);
        assert_eq!(tracker.ram_hash(), h1);
        assert_eq!(
            tracker.ram_hash(),
            RdramDeltaTracker::compute_full_hash(&rdram)
        );

        // Repeated restore to S0 -> must match snap0_bytes and h0 exactly
        let r0 = tracker
            .restore(s0, &mut rdram, &mut dirty, |_, _| {})
            .unwrap();
        assert_eq!(r0.logs_rewound, 1);
        assert_eq!(rdram, snap0_bytes);
        assert_eq!(tracker.ram_hash(), h0);
        assert_eq!(
            tracker.ram_hash(),
            RdramDeltaTracker::compute_full_hash(&rdram)
        );
    }
}
