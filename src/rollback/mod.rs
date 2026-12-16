//! BrawlOnline-style whole-machine rollback engine for Greedent64.
//!
//! Architecture:
//! - [`mem::RdramDeltaTracker`]: JIT-assisted inline dirty-page bitmap (`rdram_dirty[2048]`)
//!   with 64-byte cache-line undo-log delta snapshots and incremental 64-bit XOR RDRAM hash
//!   (~40 µs save / ~75 µs 8-frame restore with zero OS signal handlers or `mprotect`).
//! - [`state::CoreSnapshot`]: Lightweight non-RDRAM guest register/cache/event snapshot
//!   skipping 4–8 MiB RDRAM, static memory-map tables, and 1.25 MiB Parallel-RDP blobs.
//! - Parallel-RDP resim-skip (`ui::video::set_resimulating(true)`): skips Vulkan draw calls,
//!   texture uploads, and timeline stalls during rolled-back frames while preserving exact
//!   `EVENT_TYPE_DP` cycle timing (~1.9–2.4 ms/frame during 4P resimulation).
//! - [`net::RollbackNet`]: Vendored BrawlOnline `GekkoLib` 2–4P UDP rollback with `'S'` v1
//!   subframe input suggestions, `'H'` v2 pre-sync ROM/S0 handshake, and `gekko_frames_ahead()` pacing.
//! - [`bridge::BrawlOnlineBridge`]: Vendored BrawlOnline ENet 1.3 + IPv6 `mm.brawlonline.net:43113`
//!   room client and `<User>/Online/` launcher file handoff.
//! - [`harness::RollbackHarness`]: BrawlOnline v1 JSON-over-TCP automation harness.

pub mod bridge;
pub mod camera_smooth;
pub mod ffi;
pub mod harness;
pub mod mem;
pub mod net;
pub mod state;

use crate::{device, ui};
use bridge::{BrawlOnlineBridge, BridgeEvent, ModsRoomConfig, compute_content_build_hash};
use harness::{EmuCommand, HarnessSnapshots, RollbackHarness};
use mem::{RdramDeltaTracker, RestoreProfile, SnapshotProfile};
use net::{AdvanceOp, ContentFingerprint, MachineSessionConfig, RollbackNet};
use sha2::{Digest, Sha256};
use state::CoreSnapshot;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Launch configuration for the rollback / BrawlOnline subsystem (CLI flags + env fallbacks).
#[derive(Clone, Debug, Default)]
pub struct RollbackLaunchConfig {
    pub enabled: bool,
    pub machine_session_json: Option<String>,
    pub mods_room_json: Option<String>,
    pub user_dir: Option<PathBuf>,
    pub online_dir: Option<PathBuf>,
    pub mm_host: Option<String>,
    pub mm_port: Option<u16>,
    pub use_dev_server: bool,
    pub input_delay: Option<u8>,
    pub harness_port: Option<u16>,
    pub mute_audio: bool,
}

fn env_var(suffix: &str) -> Option<String> {
    std::env::var(format!("GREEDENT64_{suffix}"))
        .or_else(|_| std::env::var(format!("GOPHER64_{suffix}")))
        .ok()
        .filter(|s| !s.is_empty())
}

fn has_env(suffix: &str) -> bool {
    std::env::var_os(format!("GREEDENT64_{suffix}")).is_some()
        || std::env::var_os(format!("GOPHER64_{suffix}")).is_some()
}

impl RollbackLaunchConfig {
    /// Merge CLI options with standard BrawlOnline / Greedent64 environment variable fallbacks.
    pub fn resolve_with_env(mut self) -> Self {
        if self.machine_session_json.is_none() {
            self.machine_session_json = std::env::var("PPR_MACHINE_SESSION")
                .ok()
                .filter(|s| !s.is_empty());
        }
        if self.mods_room_json.is_none() {
            self.mods_room_json = std::env::var("PPR_MODS_ROOM")
                .ok()
                .filter(|s| !s.is_empty());
        }
        if self.user_dir.is_none() {
            self.user_dir = env_var("BRAWLONLINE_USER_DIR").map(PathBuf::from);
        }
        if self.online_dir.is_none() {
            self.online_dir = env_var("BRAWLONLINE_ONLINE_DIR").map(PathBuf::from);
        }
        if self.mm_host.is_none() {
            self.mm_host = env_var("MM_HOST");
        }
        if self.mm_port.is_none() {
            self.mm_port = env_var("MM_PORT").and_then(|v| v.parse().ok());
        }
        if self.input_delay.is_none() {
            self.input_delay = env_var("NET_DELAY")
                .and_then(|v| v.parse::<u8>().ok())
                .map(|d| d.min(9));
        }
        if self.harness_port.is_none() {
            self.harness_port = std::env::var("PPR_HARNESS_PORT")
                .ok()
                .and_then(|v| v.parse().ok());
        }
        if !self.mute_audio {
            let env_mute = has_env("MUTE_AUDIO");
            let harness_audio = std::env::var("PPR_HARNESS_AUDIO")
                .map(|v| v == "1")
                .unwrap_or(false);
            self.mute_audio = env_mute || (self.harness_port.is_some() && !harness_audio);
        }
        if self.machine_session_json.is_some()
            || self.mods_room_json.is_some()
            || self.harness_port.is_some()
            || has_env("ROLLBACK")
            || has_env("ROLLBACK_TEST")
        {
            self.enabled = true;
        }
        self
    }

    pub fn resolved_online_dir(&self) -> PathBuf {
        if let Some(od) = &self.online_dir {
            return od.clone();
        }
        if let Some(ud) = &self.user_dir {
            return ud.join("Online");
        }
        ui::get_dirs().data_dir.join("Online")
    }

    pub fn resolved_mm_host(&self) -> String {
        if let Some(h) = &self.mm_host {
            return h.clone();
        }
        if self.use_dev_server {
            return "127.0.0.1".to_string();
        }
        "mm.brawlonline.net".to_string()
    }

    pub fn resolved_mm_port(&self) -> u16 {
        self.mm_port.unwrap_or(43113)
    }
}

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

    pub fn to_json(&self) -> serde_json::Value {
        let avg_snap = if self.snapshots > 0 {
            self.total_snap_us / self.snapshots as f64
        } else {
            0.0
        };
        let avg_restore = if self.restores > 0 {
            self.total_restore_us / self.restores as f64
        } else {
            0.0
        };
        let avg_pages = if self.snapshots > 0 {
            self.total_dirty_pages as f64 / self.snapshots as f64
        } else {
            0.0
        };
        let avg_granules = if self.snapshots > 0 {
            self.total_dirty_granules as f64 / self.snapshots as f64
        } else {
            0.0
        };
        let avg_resim = if self.resim_frames > 0 {
            self.total_resim_ms / self.resim_frames as f64
        } else {
            0.0
        };
        serde_json::json!({
            "snapshots": self.snapshots,
            "avg_snap_us": avg_snap,
            "max_snap_us": self.max_snap_us,
            "avg_dirty_pages": avg_pages,
            "avg_dirty_granules": avg_granules,
            "restores": self.restores,
            "avg_restore_us": avg_restore,
            "max_restore_us": self.max_restore_us,
            "total_granules_restored": self.total_granules_restored,
            "resim_frames": self.resim_frames,
            "avg_resim_ms": avg_resim,
            "max_resim_frame_ms": self.max_resim_frame_ms,
        })
    }
}

/// Built-in local synthetic rollback determinism & performance self-test (`GOPHER64_ROLLBACK_TEST=<depth>`).
struct LocalSelfTest {
    depth: i32,
    interval: i32,
    warmup_frames: i32,
    audit_diff: bool,
    cycle_start_frame: i32,
    run_a: Vec<(i32, u64, u64, [ui::input::InputData; 4])>,
    run_a_ram: Vec<Vec<u8>>,
    resim_idx: Option<usize>,
    cycles_passed: u64,
    mismatches: u64,
}

impl LocalSelfTest {
    fn from_env() -> Option<Self> {
        let depth: i32 = env_var("ROLLBACK_TEST")?.parse().ok()?;
        if depth <= 0 {
            return None;
        }
        let interval: i32 = env_var("ROLLBACK_TEST_INTERVAL")
            .and_then(|v| v.parse().ok())
            .unwrap_or(30)
            .max(depth + 2);
        let warmup_frames: i32 = env_var("ROLLBACK_TEST_WARMUP")
            .and_then(|v| v.parse().ok())
            .unwrap_or(60);
        Some(Self {
            depth: depth.min(16),
            interval,
            warmup_frames,
            audit_diff: has_env("ROLLBACK_AUDIT"),
            cycle_start_frame: -1,
            run_a: Vec::with_capacity(16),
            run_a_ram: Vec::new(),
            resim_idx: None,
            cycles_passed: 0,
            mismatches: 0,
        })
    }
}

/// Owns the delta RDRAM tracker, pooled `CoreSnapshot` ring, and timing telemetry separately
/// from `RollbackNet` so `step_session` can borrow `net`, `store`, and `pending_ops` disjointly.
pub struct RollbackStateStore {
    pub mem: RdramDeltaTracker,
    core_snaps: VecDeque<CoreSnapshot>,
    core_pool: Vec<CoreSnapshot>,
    pub last_ram_hash: u64,
    pub last_core_hash: u64,
    pub timings: RollbackTimings,
}

impl RollbackStateStore {
    fn new() -> Self {
        Self {
            mem: RdramDeltaTracker::new(),
            core_snaps: VecDeque::with_capacity(32),
            core_pool: Vec::with_capacity(32),
            last_ram_hash: 0,
            last_core_hash: 0,
            timings: RollbackTimings::default(),
        }
    }

    /// Capture a full lightweight snapshot (`RdramDeltaTracker` + `CoreSnapshot`) for `frame`.
    /// Returns `(snap_id, ram_hash, core_hash)`.
    pub fn save_frame(&mut self, device: &mut device::Device, frame: i32) -> (u64, u64, u64) {
        let active_rdram = device.rdram.active_slice();
        device
            .rsp
            .shadow_aud_overlay
            .sync_cpu_writes(&device.jit.cpu_tracking.rdram_dirty, active_rdram);
        let (snap_id, ram_hash) = if !self.mem.is_armed() {
            self.core_snaps.clear();
            self.mem.init(
                frame,
                active_rdram,
                &mut device.jit.cpu_tracking.rdram_dirty,
            )
        } else {
            let (id, hash, prof) = self.mem.snapshot(
                frame,
                active_rdram,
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

        self.last_ram_hash = ram_hash;
        self.last_core_hash = core_hash;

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
            device.rdram.active_slice_mut(),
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
            self.last_core_hash = target.core_hash;
        }
        self.last_ram_hash = self.mem.ram_hash();
        true
    }

    pub fn prune_older_than(&mut self, min_frame: i32) {
        self.mem.prune_older_than(min_frame);
        while self.core_snaps.len() > 1 {
            let should_drop = self.core_snaps.front().is_some_and(|s| s.frame < min_frame);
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
}

pub struct RollbackEngine {
    pub store: RollbackStateStore,
    pub net: RollbackNet,
    pub bridge: Option<BrawlOnlineBridge>,
    pub harness: Option<RollbackHarness>,
    pub fingerprint: ContentFingerprint,
    pub game_crc: String,
    pub build_hash: String,
    pub boot_frame: u64,
    pub sim_frame: i32,
    pub max_audio_frame: i32,
    pub resimulating: bool,
    pub replaying_audio: bool,
    pub mute_audio: bool,
    pub shadow_gfx: bool,
    pub current_inputs: Option<[ui::input::InputData; 4]>,
    camera_smooth: Option<camera_smooth::CameraSmoother>,
    pending_ops: VecDeque<AdvanceOp>,
    active_op: Option<AdvanceOp>,
    last_resim_start: Option<Instant>,
    last_hud_text: String,
    self_test: Option<LocalSelfTest>,
}

impl RollbackEngine {
    pub fn from_config(
        cfg: &RollbackLaunchConfig,
        rom_contents: &[u8],
        rdram_size: u32,
        overclock: bool,
    ) -> Option<Box<Self>> {
        let resolved = cfg.clone().resolve_with_env();
        let self_test = LocalSelfTest::from_env();
        if !resolved.enabled && self_test.is_none() {
            return None;
        }

        let rom_sha256: [u8; 32] = Sha256::digest(rom_contents).into();
        let fingerprint = ContentFingerprint::from_rom(&rom_sha256, rdram_size, overclock);
        let build_hash = compute_content_build_hash(&rom_sha256, rdram_size, overclock);
        let game_crc = ui::storage::get_game_crc(rom_contents);

        let mut net = RollbackNet::new();
        net.set_suggestion_profile(net::InputSuggestionProfile::from_rom(rom_contents));
        if let Some(d) = resolved.input_delay {
            net.set_input_delay(d);
        }

        let mut bridge = None;
        if let Some(raw_room) = &resolved.mods_room_json {
            match ModsRoomConfig::from_json_str(raw_room, resolved.input_delay) {
                Ok(mut room_cfg) => {
                    net.configure_mods_room(
                        room_cfg.local_port,
                        room_cfg.delay,
                        room_cfg.rtc,
                        room_cfg.start_boot_frame,
                    );
                    if room_cfg.build_hash.is_empty() {
                        room_cfg.build_hash = build_hash.clone();
                    }
                    bridge = Some(BrawlOnlineBridge::start(
                        resolved.resolved_online_dir(),
                        resolved.resolved_mm_host(),
                        resolved.resolved_mm_port(),
                        room_cfg,
                    ));
                }
                Err(e) => eprintln!("[BrawlOnline] {e}"),
            }
        } else if let Some(raw_sess) = &resolved.machine_session_json {
            match MachineSessionConfig::from_json_str(raw_sess) {
                Ok(mut sess_cfg) => {
                    if let Some(d) = resolved.input_delay {
                        sess_cfg.delay = d.min(9);
                    }
                    if let Err(e) = net.configure_machine_session(sess_cfg) {
                        eprintln!("[RollbackNet] {e}");
                    }
                }
                Err(e) => eprintln!("[RollbackNet] {e}"),
            }
        }

        let harness = if let Some(port) = resolved.harness_port {
            match RollbackHarness::start(port) {
                Ok(h) => Some(h),
                Err(e) => {
                    eprintln!("[RollbackHarness] {e}");
                    None
                }
            }
        } else {
            None
        };

        Some(Box::new(Self {
            store: RollbackStateStore::new(),
            net,
            bridge,
            harness,
            fingerprint,
            game_crc,
            build_hash,
            boot_frame: 0,
            sim_frame: 0,
            max_audio_frame: -1,
            resimulating: false,
            replaying_audio: false,
            mute_audio: resolved.mute_audio,
            shadow_gfx: !has_env("NO_GFX_RSP_SKIP"),
            current_inputs: None,
            camera_smooth: camera_smooth::CameraSmoother::from_rom(rom_contents),
            pending_ops: VecDeque::with_capacity(16),
            active_op: None,
            last_resim_start: None,
            last_hud_text: String::new(),
            self_test,
        }))
    }

    pub fn is_netplay_mode(&self) -> bool {
        self.net.is_configured() || self.bridge.is_some()
    }

    /// True when local cartridge saves, cheats, Transfer Pak, VRU, and RA must be isolated
    /// from disk so all rollback peers boot into an identical deterministic machine state.
    pub fn isolates_local_state(&self) -> bool {
        self.is_netplay_mode() || self.harness.is_some()
    }

    pub fn save_frame(&mut self, device: &mut device::Device, frame: i32) -> (u64, u64, u64) {
        self.store.save_frame(device, frame)
    }

    pub fn load_frame(&mut self, device: &mut device::Device, frame: i32) -> bool {
        let ok = self.store.load_frame(device, frame);
        if ok {
            self.sim_frame = frame;
        }
        ok
    }

    pub fn set_resimulating(&mut self, resim: bool) {
        if self.resimulating != resim {
            self.resimulating = resim;
            ui::video::set_resimulating(resim);
        }
    }

    pub fn on_hidden_gfx_task(&mut self, rdram: &[u8]) {
        if let Some(cs) = &mut self.camera_smooth {
            cs.note_hidden_gfx(rdram);
        }
    }

    pub fn on_shown_gfx_task(
        &mut self,
        rsp_mem: &[u8; 0x2000],
        rdram: &mut [u8],
        undo: &mut Vec<(usize, Vec<u8>)>,
    ) {
        if let Some(cs) = &mut self.camera_smooth {
            let data_ptr = u32::from_be_bytes(rsp_mem[0xFF0..0xFF4].try_into().unwrap());
            cs.prepare_shown_gfx(rdram, data_ptr, undo);
        }
    }

    pub fn shutdown(&mut self) {
        self.set_resimulating(false);
        if let Some(cs) = &mut self.camera_smooth {
            cs.reset();
        }
        if !self.last_hud_text.is_empty() {
            self.last_hud_text.clear();
            ui::video::set_rollback_hud(None);
        }
        self.net.stop_session();
        if let Some(b) = self.bridge.as_mut() {
            b.shutdown();
        }
        if let Some(h) = self.harness.as_mut() {
            h.shutdown();
        }
    }

    fn update_hud(&mut self) {
        // Refresh HUD every ~30 live frames (0.5s) and only upload a new Vulkan texture when text changes.
        if !self.boot_frame.is_multiple_of(30) && !self.last_hud_text.is_empty() {
            return;
        }
        let code = self.bridge.as_ref().map(|b| b.room_code());
        let next = self.net.hud_summary(code.as_deref()).unwrap_or_default();
        if next != self.last_hud_text {
            if next.is_empty() {
                ui::video::set_rollback_hud(None);
            } else {
                ui::video::set_rollback_hud(Some(&next));
            }
            self.last_hud_text = next;
        }
    }

    fn publish_snapshots(&self) {
        let net_status = self.net.build_netplay_status_json();
        let online_status = self
            .bridge
            .as_ref()
            .map(|b| b.online_status_json())
            .unwrap_or_else(|| serde_json::json!({}));
        let mods_status = self
            .bridge
            .as_ref()
            .map(|b| b.mods_status_json())
            .unwrap_or_else(|| serde_json::json!({"kind": "none", "state": "none"}));
        if let Some(b) = &self.bridge {
            b.update_session_telemetry(self.net.build_session_json(), self.net.probe_state());
        }
        if let Some(h) = &self.harness {
            let mut rollback_timings = self.store.timings.to_json();
            if let Some(obj) = rollback_timings.as_object_mut() {
                obj.insert(
                    "camera_smooth".into(),
                    serde_json::json!({
                        "enabled": self.camera_smooth.is_some(),
                        "rollbacks_smoothed": self.camera_smooth.as_ref().map_or(0, |c| c.rollbacks_smoothed),
                        "frames_smoothed": self.camera_smooth.as_ref().map_or(0, |c| c.frames_smoothed),
                    }),
                );
            }
            h.update_snapshots(HarnessSnapshots {
                game_crc: self.game_crc.clone(),
                build_hash: self.build_hash.clone(),
                boot_frame: self.boot_frame,
                sim_frame: self.sim_frame,
                ram_hash: self.store.last_ram_hash,
                core_hash: self.store.last_core_hash,
                audio_muted: self.mute_audio,
                rollback_active: self.store.mem.is_armed() || self.net.is_connected(),
                netplay_status: net_status,
                online_status,
                mods_status,
                rollback_timings,
            });
        }
    }

    fn drain_bridge_events(&mut self) {
        let Some(bridge) = self.bridge.as_ref() else {
            return;
        };
        for ev in bridge.drain_events() {
            match ev {
                BridgeEvent::RoomMembersUpdated {
                    local_slot,
                    members,
                    mm_host,
                    mm_port,
                    token,
                    probed,
                } => {
                    self.net.update_room_members(
                        local_slot, &members, &mm_host, mm_port, &token, probed,
                    );
                }
                BridgeEvent::InputDelayChanged(delay) => {
                    self.net.set_input_delay(delay);
                }
                BridgeEvent::RoomLeft => {
                    self.net.stop_session();
                }
            }
        }
    }

    fn drain_harness_commands(&mut self, device: &device::Device) {
        let Some(harness) = self.harness.as_ref() else {
            return;
        };
        let cmds = harness.drain_commands();
        for req in cmds {
            let reply = match req.cmd {
                EmuCommand::ReadU32 { addr } => {
                    let phys = (addr & 0x1FFF_FFFF) as usize;
                    if phys + 4 <= device.rdram.mem.len() {
                        let val = u32::from_ne_bytes(
                            device.rdram.mem[phys..phys + 4].try_into().unwrap(),
                        );
                        Ok(serde_json::json!({
                            "value": val,
                            "hex": format!("{val:#010x}"),
                        }))
                    } else {
                        Err(format!("address {addr:#010x} out of RDRAM bounds"))
                    }
                }
                EmuCommand::HashMem { addr, len } => {
                    let phys = (addr & 0x1FFF_FFFF) as usize;
                    let n = len as usize;
                    if phys + n <= device.rdram.mem.len() {
                        let digest = Sha256::digest(&device.rdram.mem[phys..phys + n]);
                        let mut hex = String::with_capacity(64);
                        for b in digest {
                            use std::fmt::Write;
                            let _ = write!(&mut hex, "{b:02x}");
                        }
                        Ok(serde_json::json!({"sha256": hex, "len": n}))
                    } else {
                        Err(format!("range {addr:#010x}+{len} out of RDRAM bounds"))
                    }
                }
                EmuCommand::ModsRequest { args } => {
                    if let Some(b) = &self.bridge {
                        b.handle_mods_request(&args)
                            .map(|()| serde_json::json!({"ok": true}))
                    } else {
                        Err("BrawlOnline mods room not active".to_string())
                    }
                }
                EmuCommand::NetplayHost {
                    port,
                    peer_host,
                    peer_port,
                    delay,
                    start_frame,
                } => self
                    .net
                    .configure_direct_host(port, &peer_host, peer_port, delay, start_frame)
                    .map(|()| self.net.build_netplay_status_json()),
                EmuCommand::NetplayJoin {
                    port,
                    host,
                    peer_port,
                    slot,
                    delay,
                    start_frame,
                } => self
                    .net
                    .configure_direct_join(port, &host, peer_port, slot, delay, start_frame)
                    .map(|()| self.net.build_netplay_status_json()),
                EmuCommand::NetplayStart => self
                    .net
                    .request_direct_start()
                    .map(|()| serde_json::json!({"started": true})),
                EmuCommand::NetplayLeave => {
                    self.net.stop_session();
                    Ok(serde_json::json!({"left": true}))
                }
            };
            let _ = req.reply_tx.send(reply);
        }
    }

    fn apply_advance_op(&mut self, op: AdvanceOp) {
        self.current_inputs = Some(op.inputs);
        self.sim_frame = op.frame;
        self.replaying_audio = op.rolling_back || (op.frame <= self.max_audio_frame);
        if !op.rolling_back {
            self.max_audio_frame = self.max_audio_frame.max(op.frame);
        }
        self.set_resimulating(op.rolling_back);
        self.last_resim_start = if op.rolling_back {
            Some(Instant::now())
        } else {
            None
        };
        self.active_op = Some(op);
    }
}

#[inline]
fn fold_checksum32(ram_hash: u64, core_hash: u64) -> u32 {
    let combined = ram_hash ^ core_hash;
    (combined ^ (combined >> 32)) as u32
}

/// True when the rollback engine is currently resimulating rolled-back frames.
#[inline]
pub fn is_resimulating(device: &device::Device) -> bool {
    device.rollback.as_ref().is_some_and(|r| r.resimulating)
}

/// True when rollback mode should shadow-isolate `M_GFXTASK` and `M_AUDTASK` on visible frames
/// and skip them during resimulation.
#[inline]
pub fn shadow_gfx_enabled(device: &device::Device) -> bool {
    device.rollback.as_ref().is_some_and(|r| r.shadow_gfx)
}

/// True when the rollback engine owns 60 Hz frame pacing (`gekko_frames_ahead()` loop).
#[inline]
pub fn owns_pacing(device: &device::Device) -> bool {
    device
        .rollback
        .as_ref()
        .is_some_and(|r| r.net.is_connected())
}

/// True when audio output should be suppressed (replaying already-submitted audio or muted).
#[inline]
pub fn suppress_audio(device: &device::Device) -> bool {
    device
        .rollback
        .as_ref()
        .is_some_and(|r| r.replaying_audio || r.mute_audio)
}

/// Deterministic controller connection mask for rollback netplay sessions.
#[inline]
pub fn controller_connected(device: &device::Device, port: usize) -> Option<bool> {
    let rb = device.rollback.as_ref()?;
    if rb.is_netplay_mode() {
        Some(rb.net.is_slot_connected(port))
    } else {
        None
    }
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

    if rb.bridge.as_ref().is_some_and(|b| b.take_quit_request())
        || rb.harness.as_ref().is_some_and(|h| h.take_quit_request())
    {
        rb.shutdown();
        device.cpu.running = false;
        device.rollback = Some(rb);
        return;
    }

    rb.drain_bridge_events();
    rb.drain_harness_commands(device);

    if let Some(t0) = rb.last_resim_start.take() {
        rb.store
            .timings
            .record_resim_frame(t0.elapsed().as_secs_f64() * 1e3);
    }

    // Complete deferred GekkoSaveEvent attached to the frame that just finished executing.
    if let Some(finished) = rb.active_op.take()
        && let Some((save_frame, checksum_ptr)) = finished.save_after
    {
        let (_id, ram_h, core_h) = rb.save_frame(device, save_frame);
        if !checksum_ptr.is_null() {
            unsafe { *checksum_ptr = fold_checksum32(ram_h, core_h) };
        }
    }

    // If a rollback resimulation batch still has frames queued, pop and execute the next one immediately!
    if let Some(next_op) = rb.pending_ops.pop_front() {
        rb.apply_advance_op(next_op);
        device.rollback = Some(rb);
        return;
    }

    // Live frame boundary reached.
    rb.boot_frame += 1;
    rb.publish_snapshots();
    rb.update_hud();

    // Harness pause / frame_advance gate
    if rb.harness.is_some() {
        loop {
            if rb.harness.as_ref().is_some_and(|h| h.take_quit_request()) {
                rb.shutdown();
                device.cpu.running = false;
                device.rollback = Some(rb);
                return;
            }
            rb.drain_harness_commands(device);
            let paused = rb.harness.as_ref().is_some_and(|h| h.should_wait_paused());
            if !paused || !device.cpu.running {
                break;
            }
            rb.net.poll_network();
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    // Built-in local rollback determinism self-test (`GOPHER64_ROLLBACK_TEST=<depth>`).
    if rb.self_test.is_some() {
        handle_self_test_boundary(&mut rb, device);
        device.rollback = Some(rb);
        return;
    }

    // Auto-start GekkoNet session once `start_boot_frame` & peers are ready.
    if !rb.net.is_connected() && rb.net.should_auto_start_at_boundary(rb.boot_frame) {
        let (_id, s0_ram, s0_core) = rb.save_frame(device, -1);
        let fp = rb.fingerprint.clone();
        if let Err(e) = rb.net.start_session(&fp, s0_ram, s0_core, 20_000) {
            eprintln!("[RollbackNet] start_session failed: {e}");
            rb.net.stop_session();
        }
        rb.publish_snapshots();
    }

    if rb.net.is_connected() {
        let local_slot = rb.net.local_slot();
        let cur_boot_frame = rb.boot_frame;

        // Pace to 60 Hz (with `gekko_frames_ahead()` adjustment) while emitting subframe `'S'` suggestions!
        let harness_ref = rb.harness.as_ref();
        rb.net.pace_and_sample_subframe(|phase| {
            if let Some(h) = harness_ref
                && let Some(inj) = h.try_get_injected_input(local_slot, cur_boot_frame, phase)
            {
                return inj;
            }
            ui::input::get(&mut device.ui, local_slot)
        });

        let local_input = if let Some(h) = rb.harness.as_ref()
            && let Some(inj) = h.try_get_injected_input(local_slot, cur_boot_frame, 1.0)
        {
            inj
        } else {
            ui::input::get(&mut device.ui, local_slot)
        };

        let stepped = rb.net.step_session(
            local_input,
            |ev| match ev {
                net::StepEvent::Save {
                    frame,
                    checksum_out,
                } => {
                    let (_id, ram_h, core_h) = rb.store.save_frame(device, frame);
                    if !checksum_out.is_null() {
                        unsafe { *checksum_out = fold_checksum32(ram_h, core_h) };
                    }
                }
                net::StepEvent::Load { frame } => {
                    if rb.store.load_frame(device, frame) {
                        rb.sim_frame = frame;
                    }
                }
            },
            &mut rb.pending_ops,
        );
        let confirmed = rb.net.confirmed_gekko_frame();

        if confirmed >= 4 {
            rb.store.prune_older_than(confirmed - 4);
        }

        if stepped && let Some(first_op) = rb.pending_ops.pop_front() {
            rb.apply_advance_op(first_op);
        } else {
            rb.set_resimulating(false);
            rb.replaying_audio = false;
        }
        rb.publish_snapshots();
    } else if let Some(h) = rb.harness.as_ref() {
        // Offline harness mode: apply any `pad_set` / `pad_script` overrides cleanly.
        let mut any = false;
        let mut arr = [ui::input::InputData::default(); 4];
        for (ch, slot) in arr.iter_mut().enumerate() {
            if let Some(inj) = h.try_get_injected_input(ch, rb.boot_frame, 0.0) {
                *slot = inj;
                any = true;
            } else {
                *slot = ui::input::get(&mut device.ui, ch);
            }
        }
        rb.current_inputs = if any { Some(arr) } else { None };
    }

    device.rollback = Some(rb);
}

fn handle_self_test_boundary(rb: &mut RollbackEngine, device: &mut device::Device) {
    let cur_frame = rb.sim_frame;
    let (_snap_id, ram_hash, core_hash) = rb.save_frame(device, cur_frame);
    let st = rb.self_test.as_mut().unwrap();

    if let Some(idx) = st.resim_idx {
        let (exp_frame, exp_ram, exp_core, _) = st.run_a[idx];
        if exp_frame != cur_frame || exp_ram != ram_hash || exp_core != core_hash {
            st.mismatches += 1;
            eprintln!(
                "[ROLLBACK-TEST] MISMATCH at frame={} (step {}/{}): ram={:#018x} (exp {:#018x}) core={:#018x} (exp {:#018x})",
                cur_frame, idx, st.depth, ram_hash, exp_ram, core_hash, exp_core
            );
            if st.audit_diff
                && let Some(exp_bytes) = st.run_a_ram.get(idx)
            {
                let mut diff_pages = Vec::new();
                let mut first_diffs = Vec::new();
                let active_rdram = device.rdram.active_slice();
                for p in 0..(active_rdram.len() / 4096) {
                    let s = p * 4096;
                    if active_rdram[s..s + 4096] != exp_bytes[s..s + 4096] {
                        diff_pages.push(p);
                        if first_diffs.len() < 8 {
                            for off in (s..s + 4096).step_by(4) {
                                if device.rdram.mem[off..off + 4] != exp_bytes[off..off + 4] {
                                    let a = u32::from_ne_bytes(
                                        device.rdram.mem[off..off + 4].try_into().unwrap(),
                                    );
                                    let b = u32::from_ne_bytes(
                                        exp_bytes[off..off + 4].try_into().unwrap(),
                                    );
                                    first_diffs.push((off, a, b));
                                    break;
                                }
                            }
                        }
                    }
                }
                eprintln!(
                    "[AUDIT-DIFF] frame={cur_frame} diff_pages={} first_page={:#x?} last_page={:#x?} samples={:x?}",
                    diff_pages.len(),
                    diff_pages.first().map(|p| p * 4096),
                    diff_pages.last().map(|p| p * 4096),
                    first_diffs
                );
            }
        }

        if idx + 1 < st.run_a.len() {
            let next_idx = idx + 1;
            let next_inputs = st.run_a[idx].3;
            st.resim_idx = Some(next_idx);
            let is_last_resim = next_idx + 1 == st.run_a.len();
            rb.current_inputs = Some(next_inputs);
            rb.sim_frame = cur_frame + 1;
            rb.replaying_audio = rb.sim_frame <= rb.max_audio_frame;
            rb.set_resimulating(!is_last_resim);
            rb.last_resim_start = if !is_last_resim {
                Some(Instant::now())
            } else {
                None
            };
            return;
        }

        st.resim_idx = None;
        st.run_a.clear();
        st.run_a_ram.clear();
        st.cycles_passed += 1;
        let cycles = st.cycles_passed;
        let mismatches = st.mismatches;
        let depth = st.depth;
        rb.current_inputs = None;
        rb.set_resimulating(false);
        rb.replaying_audio = false;

        if cycles == 1 || cycles.is_multiple_of(5) {
            let t = &rb.store.timings;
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

    let st = rb.self_test.as_mut().unwrap();
    if cur_frame >= st.warmup_frames {
        if st.run_a.is_empty() && (cur_frame - st.warmup_frames) % st.interval == 0 {
            st.cycle_start_frame = cur_frame;
            let mut inputs = [ui::input::InputData::default(); 4];
            for (ch, slot) in inputs.iter_mut().enumerate() {
                *slot = ui::input::get(&mut device.ui, ch);
            }
            st.run_a.push((cur_frame, ram_hash, core_hash, inputs));
            if st.audit_diff {
                st.run_a_ram.push(device.rdram.active_slice().to_vec());
            }
            rb.current_inputs = Some(inputs);
        } else if !st.run_a.is_empty() {
            let mut inputs = [ui::input::InputData::default(); 4];
            for (ch, slot) in inputs.iter_mut().enumerate() {
                *slot = ui::input::get(&mut device.ui, ch);
            }
            st.run_a.push((cur_frame, ram_hash, core_hash, inputs));
            if st.audit_diff {
                st.run_a_ram.push(device.rdram.active_slice().to_vec());
            }

            if st.run_a.len() as i32 > st.depth {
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
