//! BrawlOnline-compatible 2–4P GekkoNet rollback transport with `'S'` v1 subframe input
//! suggestions, `'H'` v2 pre-sync content/S0 handshake, `gekko_frames_ahead()` pacing,
//! and optional WAN latency/jitter/loss simulation.

use super::ffi::{enet, gekko};
use crate::ui;
use std::collections::VecDeque;
use std::ffi::{CString, c_char, c_int, c_void};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, ToSocketAddrs, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub const MAX_NET_PLAYERS: usize = 4;
const MAX_TRACKED_ROLLBACK_DEPTH: usize = 16;

// BrawlOnline.net wire tags
const SUGGEST_TAG: u8 = b'S';
const SUGGEST_VERSION: u8 = 1;
const SUGGEST_PACKET_LEN: usize = 2 + 4 + 4 + 4; // tag, ver, frame(i32), seq(u32), wire(u32)

const HELLO_TAG: u8 = b'H';
const HELLO_VERSION: u8 = 2;
const HELLO_PACKET_LEN: usize = 44;

/// 4-byte N64 wire input matching `ui::input::InputData::data` directly.
#[repr(C)]
#[derive(Copy, Clone, Default, PartialEq, Eq, Debug)]
pub struct WireInput {
    pub data: u32,
}

impl WireInput {
    #[inline]
    pub fn from_input(input: ui::input::InputData) -> Self {
        Self { data: input.data }
    }

    #[inline]
    pub fn to_input(self) -> ui::input::InputData {
        ui::input::InputData {
            data: self.data,
            pak_change_pressed: false,
        }
    }

    #[inline]
    pub fn buttons(self) -> u16 {
        (self.data & 0x3FFF) as u16
    }

    #[inline]
    pub fn stick_x(self) -> i8 {
        ((self.data >> 16) & 0xFF) as i8
    }

    #[inline]
    pub fn stick_y(self) -> i8 {
        ((self.data >> 24) & 0xFF) as i8
    }
}

/// Coarse N64 stick quantization buckets (deadzone 20, tilt 52, smash 70 out of ±85)
/// matching BrawlOnline's subframe suggestion thresholds.
#[inline]
fn stick_bucket_n64(v: i8) -> i32 {
    let x = v as i32;
    if x <= -70 {
        -3
    } else if x <= -52 {
        -2
    } else if x <= -20 {
        -1
    } else if x >= 70 {
        3
    } else if x >= 52 {
        2
    } else if x >= 20 {
        1
    } else {
        0
    }
}

/// Returns true if `next` crosses a digital button edge or a gameplay stick bucket vs `prev`.
#[inline]
pub fn meaningful_change(prev: WireInput, next: WireInput) -> bool {
    prev.buttons() != next.buttons()
        || stick_bucket_n64(prev.stick_x()) != stick_bucket_n64(next.stick_x())
        || stick_bucket_n64(prev.stick_y()) != stick_bucket_n64(next.stick_y())
}

/// GekkoNet subframe suggestion judge callback (`GekkoSuggestionJudge`).
unsafe extern "C" fn suggestion_worse_cost(
    prev_bytes: *const u8,
    sugg_bytes: *const u8,
    real_bytes: *const u8,
) -> u32 {
    if prev_bytes.is_null() || sugg_bytes.is_null() || real_bytes.is_null() {
        return 0;
    }
    let prev = WireInput {
        data: u32::from_ne_bytes(unsafe { *(prev_bytes as *const [u8; 4]) }),
    };
    let sugg = WireInput {
        data: u32::from_ne_bytes(unsafe { *(sugg_bytes as *const [u8; 4]) }),
    };
    let real = WireInput {
        data: u32::from_ne_bytes(unsafe { *(real_bytes as *const [u8; 4]) }),
    };

    let mut cost = 0u32;
    let sugg_btns_changed = prev.buttons() ^ sugg.buttons();
    let wrong_btns = sugg_btns_changed & (sugg.buttons() ^ real.buttons());
    if wrong_btns != 0 {
        cost += 100;
    }

    let px = stick_bucket_n64(prev.stick_x());
    let sx = stick_bucket_n64(sugg.stick_x());
    let rx = stick_bucket_n64(real.stick_x());
    if sx != px && sx != rx {
        cost += 50;
    }

    let py = stick_bucket_n64(prev.stick_y());
    let sy = stick_bucket_n64(sugg.stick_y());
    let ry = stick_bucket_n64(real.stick_y());
    if sy != py && sy != ry {
        cost += 50;
    }

    cost
}

#[derive(Clone, Debug, Default)]
pub struct PeerSlot {
    pub active: bool,
    pub is_local: bool,
    pub slot: usize,
    pub host: String,
    pub port: u16,
    pub addr: Option<SocketAddrV4>,
    pub name: String,
    pub code: String,
    pub gekko_handle: i32,
    pub hello_received: bool,
    pub hello_acked: bool,
    pub connected: bool,
}

#[derive(Clone, Debug)]
pub struct ContentFingerprint {
    pub rom_hash_lo: u64,
    pub rom_hash_hi: u64,
    pub rdram_size: u32,
    pub overclock: bool,
}

impl ContentFingerprint {
    pub fn from_rom(rom_sha256: &[u8; 32], rdram_size: u32, overclock: bool) -> Self {
        let rom_hash_lo = u64::from_le_bytes(rom_sha256[0..8].try_into().unwrap());
        let rom_hash_hi = u64::from_le_bytes(rom_sha256[8..16].try_into().unwrap());
        Self {
            rom_hash_lo,
            rom_hash_hi,
            rdram_size,
            overclock,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct NetStats {
    pub frames_simulated: u64,
    pub rollbacks_triggered: u64,
    pub rollback_frames_total: u64,
    pub max_rollback_depth: u64,
    pub desyncs_detected: u64,
    pub stall_waits: u64,
    pub suggestions_received: u64,
    pub by_depth: [u64; MAX_TRACKED_ROLLBACK_DEPTH + 1],
}

/// One frame advance command produced by GekkoNet.
pub struct AdvanceOp {
    pub frame: i32,
    pub rolling_back: bool,
    pub inputs: [ui::input::InputData; MAX_NET_PLAYERS],
    pub save_after: Option<(i32, *mut u32)>,
}

// SAFETY: `AdvanceOp` (and its raw checksum pointer into GekkoNet's state ring) is only
// dereferenced by the single emulator thread that owns `RollbackNet`.
unsafe impl Send for AdvanceOp {}

pub enum StepEvent {
    Save { frame: i32, checksum_out: *mut u32 },
    Load { frame: i32 },
}

struct PendingPacket {
    from_slot: i32,
    bytes: Vec<u8>,
}

struct DelayedPacket {
    deliver_at: Instant,
    pkt: PendingPacket,
}

#[derive(Clone, Copy, Debug)]
struct NetSimConfig {
    latency_ms: u64,
    jitter_ms: u64,
    loss_pct: u32,
}

impl NetSimConfig {
    fn from_env() -> Self {
        let get = |suffix: &str| {
            std::env::var(format!("GREEDENT64_{suffix}"))
                .or_else(|_| std::env::var(format!("GOPHER64_{suffix}")))
                .ok()
        };
        let latency_ms = get("NET_SIM_LATENCY_MS")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let jitter_ms = get("NET_SIM_JITTER_MS")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let loss_pct = get("NET_SIM_LOSS_PCT")
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0)
            .min(50);
        Self {
            latency_ms,
            jitter_ms,
            loss_pct,
        }
    }
}

struct SharedIo {
    ready_packets: Vec<PendingPacket>,
    delay_queue: Vec<DelayedPacket>,
    sim_rng: u64,
    last_known_by_peer: WireInput,
}

struct SharedPeers {
    peers: [PeerSlot; MAX_NET_PLAYERS],
    phase: String,
    last_error: String,
    probe_state: String,
    last_probe_token: String,
    local_public_host: String,
    room_ready_for_start: bool,
    num_players: usize,
    local_player: usize,
    local_port: u16,
    input_delay: u8,
    connected: bool,
}

/// Active adapter pointer used by C-ABI GekkoNet callbacks (single active session per process).
static ACTIVE_ADAPTER_PTR: std::sync::atomic::AtomicPtr<AdapterState> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

struct AdapterState {
    sock: UdpSocket,
    shared_peers: Arc<Mutex<SharedPeers>>,
    shared_io: Arc<Mutex<SharedIo>>,
    packets_sent: Arc<AtomicU64>,
    gekko_inbox: VecDeque<PendingPacket>,
    adapter_results: Vec<*mut gekko::GekkoNetResult>,
    subframe_enabled: bool,
    gekko: *mut gekko::GekkoSession,
    suggestions_received: u64,
}

fn send_raw_to_slot(
    sock: &UdpSocket,
    peers: &Arc<Mutex<SharedPeers>>,
    packets_sent: &AtomicU64,
    slot: usize,
    data: &[u8],
) {
    if slot >= MAX_NET_PLAYERS {
        return;
    }
    let dst = {
        let g = peers.lock().unwrap();
        let p = &g.peers[slot];
        if !p.active || p.is_local {
            return;
        }
        p.addr
    };
    if let Some(addr) = dst {
        let _ = sock.send_to(data, SocketAddr::V4(addr));
        packets_sent.fetch_add(1, Ordering::Relaxed);
    }
}

fn send_raw_broadcast(
    sock: &UdpSocket,
    peers: &Arc<Mutex<SharedPeers>>,
    packets_sent: &AtomicU64,
    data: &[u8],
) {
    let addrs: Vec<SocketAddrV4> = {
        let g = peers.lock().unwrap();
        g.peers
            .iter()
            .filter(|p| p.active && !p.is_local)
            .filter_map(|p| p.addr)
            .collect()
    };
    for addr in addrs {
        let _ = sock.send_to(data, SocketAddr::V4(addr));
        packets_sent.fetch_add(1, Ordering::Relaxed);
    }
}

fn match_peer_slot(peers: &Arc<Mutex<SharedPeers>>, src: SocketAddrV4) -> i32 {
    let g = peers.lock().unwrap();
    let mut single_remote = -1i32;
    let mut remote_count = 0usize;
    for (i, p) in g.peers.iter().enumerate() {
        if !p.active || p.is_local {
            continue;
        }
        remote_count += 1;
        single_remote = i as i32;
        if p.addr == Some(src) {
            return i as i32;
        }
    }
    if remote_count == 1 { single_remote } else { -1 }
}

fn drain_adapter_inbox(st: &mut AdapterState) {
    let batch: Vec<PendingPacket> = {
        let mut io = st.shared_io.lock().unwrap();
        std::mem::take(&mut io.ready_packets)
    };
    for pp in batch {
        if pp.bytes.len() == SUGGEST_PACKET_LEN
            && pp.bytes[0] == SUGGEST_TAG
            && pp.bytes[1] == SUGGEST_VERSION
        {
            let remote_handle = if pp.from_slot >= 0 && (pp.from_slot as usize) < MAX_NET_PLAYERS {
                st.shared_peers.lock().unwrap().peers[pp.from_slot as usize].gekko_handle
            } else {
                -1
            };
            if st.subframe_enabled && !st.gekko.is_null() && remote_handle >= 0 {
                let frame = i32::from_le_bytes(pp.bytes[2..6].try_into().unwrap());
                let seq = u32::from_le_bytes(pp.bytes[6..10].try_into().unwrap());
                let wire = u32::from_le_bytes(pp.bytes[10..14].try_into().unwrap());
                let wire_bytes = wire.to_ne_bytes();
                unsafe {
                    gekko::gekko_add_input_suggestion(
                        st.gekko,
                        remote_handle,
                        frame,
                        seq,
                        wire_bytes.as_ptr() as *const c_void,
                    );
                }
                st.suggestions_received += 1;
            }
        } else if pp.bytes.len() == HELLO_PACKET_LEN
            && pp.bytes[0] == HELLO_TAG
            && pp.bytes[1] == HELLO_VERSION
        {
            // Ignore late handshake datagrams once GekkoNet is running.
        } else {
            st.gekko_inbox.push_back(pp);
        }
    }
}

unsafe extern "C" fn adapter_send(
    addr: *mut gekko::GekkoNetAddress,
    data: *const c_char,
    length: c_int,
) {
    let ptr = ACTIVE_ADAPTER_PTR.load(Ordering::Acquire);
    if ptr.is_null() || data.is_null() || length <= 0 {
        return;
    }
    let st = unsafe { &*ptr };
    let slice = unsafe { std::slice::from_raw_parts(data as *const u8, length as usize) };
    if !addr.is_null() {
        let a = unsafe { &*addr };
        if !a.data.is_null() && a.size >= 1 {
            let slot = unsafe { *(a.data as *const u8) } as usize;
            send_raw_to_slot(&st.sock, &st.shared_peers, &st.packets_sent, slot, slice);
            return;
        }
    }
    send_raw_broadcast(&st.sock, &st.shared_peers, &st.packets_sent, slice);
}

unsafe extern "C" fn adapter_receive(length: *mut c_int) -> *mut *mut gekko::GekkoNetResult {
    let ptr = ACTIVE_ADAPTER_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        if !length.is_null() {
            unsafe { *length = 0 };
        }
        return std::ptr::null_mut();
    }
    let st = unsafe { &mut *ptr };
    drain_adapter_inbox(st);
    st.adapter_results.clear();
    while let Some(pkt) = st.gekko_inbox.pop_front() {
        if pkt.from_slot < 0 || (pkt.from_slot as usize) >= MAX_NET_PLAYERS {
            continue;
        }
        unsafe {
            let data_buf = libc_malloc(pkt.bytes.len()) as *mut u8;
            std::ptr::copy_nonoverlapping(pkt.bytes.as_ptr(), data_buf, pkt.bytes.len());
            let slot_buf = libc_malloc(1) as *mut u8;
            *slot_buf = pkt.from_slot as u8;
            let res = libc_malloc(std::mem::size_of::<gekko::GekkoNetResult>())
                as *mut gekko::GekkoNetResult;
            (*res).addr = gekko::GekkoNetAddress {
                data: slot_buf as *mut c_void,
                size: 1,
            };
            (*res).data_len = pkt.bytes.len() as u32;
            (*res).data = data_buf as *mut c_void;
            st.adapter_results.push(res);
        }
    }
    if !length.is_null() {
        unsafe { *length = st.adapter_results.len() as c_int };
    }
    if st.adapter_results.is_empty() {
        std::ptr::null_mut()
    } else {
        st.adapter_results.as_mut_ptr()
    }
}

unsafe extern "C" fn adapter_free(data_ptr: *mut c_void) {
    if !data_ptr.is_null() {
        unsafe { libc_free(data_ptr) };
    }
}

unsafe extern "C" {
    #[link_name = "malloc"]
    fn libc_malloc(size: usize) -> *mut c_void;
    #[link_name = "free"]
    fn libc_free(ptr: *mut c_void);
}

fn resolve_ipv4(host: &str, port: u16) -> Option<SocketAddrV4> {
    if let Ok(ip) = host.parse::<Ipv4Addr>() {
        return Some(SocketAddrV4::new(ip, port));
    }
    (host, port)
        .to_socket_addrs()
        .ok()?
        .find_map(|sa| match sa {
            SocketAddr::V4(v4) => Some(v4),
            SocketAddr::V6(_) => None,
        })
}

pub fn detect_lan_ip() -> String {
    if let Ok(sock) = UdpSocket::bind("0.0.0.0:0")
        && sock.connect("8.8.8.8:53").is_ok()
        && let Ok(SocketAddr::V4(v4)) = sock.local_addr()
    {
        return v4.ip().to_string();
    }
    "127.0.0.1".to_string()
}

fn encode_hello(
    is_ack: bool,
    player_slot: u8,
    num_players: u8,
    fp: &ContentFingerprint,
    ram_hash: u64,
    core_hash: u64,
) -> [u8; HELLO_PACKET_LEN] {
    let mut b = [0u8; HELLO_PACKET_LEN];
    b[0] = HELLO_TAG;
    b[1] = HELLO_VERSION;
    b[2] = u8::from(is_ack);
    b[3] = player_slot;
    b[4] = num_players;
    b[5] = u8::from(fp.overclock);
    b[6..8].copy_from_slice(&0u16.to_le_bytes());
    b[8..12].copy_from_slice(&fp.rdram_size.to_le_bytes());
    b[12..20].copy_from_slice(&fp.rom_hash_lo.to_le_bytes());
    b[20..28].copy_from_slice(&fp.rom_hash_hi.to_le_bytes());
    b[28..36].copy_from_slice(&ram_hash.to_le_bytes());
    b[36..44].copy_from_slice(&core_hash.to_le_bytes());
    b
}

struct ParsedHello {
    is_ack: bool,
    player_slot: usize,
    num_players: usize,
    overclock: bool,
    rdram_size: u32,
    rom_hash_lo: u64,
    rom_hash_hi: u64,
    ram_hash: u64,
    core_hash: u64,
}

fn decode_hello(b: &[u8]) -> Option<ParsedHello> {
    if b.len() != HELLO_PACKET_LEN || b[0] != HELLO_TAG || b[1] != HELLO_VERSION {
        return None;
    }
    Some(ParsedHello {
        is_ack: b[2] != 0,
        player_slot: b[3] as usize,
        num_players: b[4] as usize,
        overclock: b[5] != 0,
        rdram_size: u32::from_le_bytes(b[8..12].try_into().unwrap()),
        rom_hash_lo: u64::from_le_bytes(b[12..20].try_into().unwrap()),
        rom_hash_hi: u64::from_le_bytes(b[20..28].try_into().unwrap()),
        ram_hash: u64::from_le_bytes(b[28..36].try_into().unwrap()),
        core_hash: u64::from_le_bytes(b[36..44].try_into().unwrap()),
    })
}

#[derive(Clone, Debug)]
pub struct MachineSessionConfig {
    pub local_slot: usize,
    pub local_port: u16,
    pub delay: u8,
    pub max_rollback: u8,
    pub subframe: bool,
    pub rtc: i64,
    pub rng_seed: u64,
    pub start_boot_frame: u64,
    pub peers: Vec<(usize, String, u16)>,
}

impl MachineSessionConfig {
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let v: serde_json::Value =
            serde_json::from_str(raw).map_err(|e| format!("invalid machine-session JSON: {e}"))?;
        let o = v
            .as_object()
            .ok_or_else(|| "machine-session must be a JSON object".to_string())?;

        let local_slot = o
            .get("slot")
            .and_then(|x| x.as_u64())
            .unwrap_or(0)
            .min((MAX_NET_PLAYERS - 1) as u64) as usize;
        let local_port = o
            .get("port")
            .and_then(|x| x.as_u64())
            .unwrap_or((7000 + local_slot) as u64)
            .min(65535) as u16;
        let delay = o.get("delay").and_then(|x| x.as_u64()).unwrap_or(2).min(9) as u8;
        let max_rollback = o
            .get("max_rollback")
            .and_then(|x| x.as_u64())
            .unwrap_or(8)
            .clamp(1, 12) as u8;
        let subframe = o.get("subframe").and_then(|x| x.as_bool()).unwrap_or(true);
        let rtc = o
            .get("rtc")
            .and_then(|x| x.as_i64())
            .unwrap_or(1_767_225_600);
        let rng_seed = o
            .get("rng_seed")
            .and_then(|x| x.as_u64())
            .unwrap_or(0x6464_6464_5353_4236);
        let start_boot_frame = o
            .get("start_boot_frame")
            .and_then(|x| x.as_u64())
            .unwrap_or(1)
            .max(1);

        let mut peers = Vec::new();
        if let Some(arr) = o.get("peers").and_then(|x| x.as_array()) {
            for pv in arr {
                let Some(po) = pv.as_object() else { continue };
                let Some(slot) = po.get("slot").and_then(|x| x.as_u64()) else {
                    continue;
                };
                let Some(host) = po.get("host").and_then(|x| x.as_str()) else {
                    continue;
                };
                let Some(port) = po.get("port").and_then(|x| x.as_u64()) else {
                    continue;
                };
                let s = slot as usize;
                if s < MAX_NET_PLAYERS
                    && s != local_slot
                    && !host.is_empty()
                    && port > 0
                    && port <= 65535
                {
                    peers.push((s, host.to_string(), port as u16));
                }
            }
        }

        Ok(Self {
            local_slot,
            local_port,
            delay,
            max_rollback,
            subframe,
            rtc,
            rng_seed,
            start_boot_frame,
            peers,
        })
    }
}

pub struct RollbackNet {
    room_mode: bool,
    configured: AtomicBool,
    connected: AtomicBool,
    direct_start_requested: AtomicBool,
    stop_requested: AtomicBool,
    subframe_enabled: bool,
    max_rollback: u8,
    pub start_boot_frame: u64,
    pub rtc: i64,
    pub rng_seed: u64,
    local_lan_host: String,
    local_handle: i32,
    session_started: bool,
    suggest_seq: u32,
    next_frame_wall: Instant,
    sim_cfg: NetSimConfig,
    shared_peers: Arc<Mutex<SharedPeers>>,
    shared_io: Arc<Mutex<SharedIo>>,
    packets_sent: Arc<AtomicU64>,
    packets_received: Arc<AtomicU64>,
    suggestions_sent: Arc<AtomicU64>,
    sock: Option<UdpSocket>,
    adapter_box: Option<Box<AdapterState>>,
    adapter_struct: Option<Box<gekko::GekkoNetAdapter>>,
    gekko: *mut gekko::GekkoSession,
    io_stop: Arc<AtomicBool>,
    io_thread: Option<JoinHandle<()>>,
    pub stats: NetStats,
}

// SAFETY: Raw GekkoNet pointers inside `RollbackNet` are exclusively accessed on the
// single emulator thread owning `Device`; `Send` is required by `Device`'s savestate task.
unsafe impl Send for RollbackNet {}

impl RollbackNet {
    pub fn new() -> Self {
        let mut peers: [PeerSlot; MAX_NET_PLAYERS] = Default::default();
        for (i, p) in peers.iter_mut().enumerate() {
            p.slot = i;
            p.gekko_handle = -1;
        }
        let max_rollback = std::env::var("GREEDENT64_NET_MAX_ROLLBACK")
            .or_else(|_| std::env::var("GOPHER64_NET_MAX_ROLLBACK"))
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(8)
            .clamp(1, 12);
        let subframe_enabled = std::env::var("GREEDENT64_NET_SUBFRAME")
            .or_else(|_| std::env::var("GOPHER64_NET_SUBFRAME"))
            .or_else(|_| std::env::var("PPR_GPRB_SUGGEST"))
            .map(|v| !v.starts_with('0'))
            .unwrap_or(true);
        let input_delay = std::env::var("GREEDENT64_NET_DELAY")
            .or_else(|_| std::env::var("GOPHER64_NET_DELAY"))
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(2)
            .min(9);

        Self {
            room_mode: false,
            configured: AtomicBool::new(false),
            connected: AtomicBool::new(false),
            direct_start_requested: AtomicBool::new(false),
            stop_requested: AtomicBool::new(false),
            subframe_enabled,
            max_rollback,
            start_boot_frame: 1,
            rtc: 1_767_225_600,
            rng_seed: 0x6464_6464_5353_4236,
            local_lan_host: detect_lan_ip(),
            local_handle: -1,
            session_started: false,
            suggest_seq: 0,
            next_frame_wall: Instant::now(),
            sim_cfg: NetSimConfig::from_env(),
            shared_peers: Arc::new(Mutex::new(SharedPeers {
                peers,
                phase: "idle".to_string(),
                last_error: String::new(),
                probe_state: "idle".to_string(),
                last_probe_token: String::new(),
                local_public_host: String::new(),
                room_ready_for_start: false,
                num_players: 2,
                local_player: 0,
                local_port: 0,
                input_delay,
                connected: false,
            })),
            shared_io: Arc::new(Mutex::new(SharedIo {
                ready_packets: Vec::with_capacity(64),
                delay_queue: Vec::with_capacity(64),
                sim_rng: 0x9e37_79b9_7f4a_7c15,
                last_known_by_peer: WireInput::default(),
            })),
            packets_sent: Arc::new(AtomicU64::new(0)),
            packets_received: Arc::new(AtomicU64::new(0)),
            suggestions_sent: Arc::new(AtomicU64::new(0)),
            sock: None,
            adapter_box: None,
            adapter_struct: None,
            gekko: std::ptr::null_mut(),
            io_stop: Arc::new(AtomicBool::new(false)),
            io_thread: None,
            stats: NetStats::default(),
        }
    }

    pub fn is_configured(&self) -> bool {
        self.configured.load(Ordering::Acquire)
    }

    pub fn is_connected(&self) -> bool {
        self.connected.load(Ordering::Acquire)
    }

    pub fn local_slot(&self) -> usize {
        self.shared_peers.lock().unwrap().local_player
    }

    pub fn is_slot_connected(&self, port: usize) -> bool {
        if port >= MAX_NET_PLAYERS {
            return false;
        }
        let g = self.shared_peers.lock().unwrap();
        if self.configured.load(Ordering::Acquire) {
            g.peers[port].active
        } else {
            port < g.num_players
        }
    }

    pub fn configure_machine_session(&mut self, cfg: MachineSessionConfig) -> Result<(), String> {
        self.room_mode = false;
        self.subframe_enabled = cfg.subframe;
        self.max_rollback = cfg.max_rollback;
        self.rtc = cfg.rtc;
        self.rng_seed = cfg.rng_seed;
        self.start_boot_frame = cfg.start_boot_frame;

        {
            let mut g = self.shared_peers.lock().unwrap();
            for (i, p) in g.peers.iter_mut().enumerate() {
                *p = PeerSlot {
                    slot: i,
                    gekko_handle: -1,
                    ..Default::default()
                };
            }
            g.local_player = cfg.local_slot;
            g.local_port = cfg.local_port;
            g.input_delay = cfg.delay;
            g.peers[cfg.local_slot].active = true;
            g.peers[cfg.local_slot].is_local = true;

            let mut max_slot = cfg.local_slot;
            for (slot, host, port) in &cfg.peers {
                let addr = resolve_ipv4(host, *port)
                    .ok_or_else(|| format!("failed to resolve peer host '{host}:{port}'"))?;
                let p = &mut g.peers[*slot];
                p.active = true;
                p.is_local = false;
                p.host = host.clone();
                p.port = *port;
                p.addr = Some(addr);
                max_slot = max_slot.max(*slot);
            }
            g.num_players = (max_slot + 1).max(2);
            g.phase = "armed".to_string();
            g.last_error.clear();
        }

        self.ensure_socket_bound()?;
        self.direct_start_requested.store(true, Ordering::Release);
        self.configured.store(true, Ordering::Release);
        Ok(())
    }

    pub fn configure_mods_room(
        &mut self,
        local_port: u16,
        delay: u8,
        rtc: i64,
        start_boot_frame: u64,
    ) {
        self.room_mode = true;
        self.rtc = rtc;
        self.start_boot_frame = start_boot_frame.max(1);
        {
            let mut g = self.shared_peers.lock().unwrap();
            g.local_port = local_port;
            g.input_delay = delay.min(9);
            g.phase = "armed".to_string();
            g.last_error.clear();
        }
        self.direct_start_requested.store(true, Ordering::Release);
        self.configured.store(true, Ordering::Release);
    }

    pub fn configure_direct_host(
        &mut self,
        local_port: u16,
        peer_host: &str,
        peer_port: u16,
        delay: u8,
        start_boot_frame: u64,
    ) -> Result<(), String> {
        if self.is_connected() {
            return Err("netplay session already running".to_string());
        }
        if peer_host.is_empty() || peer_port == 0 {
            return Err("peer_host and peer_port are required".to_string());
        }
        let addr = resolve_ipv4(peer_host, peer_port)
            .ok_or_else(|| format!("failed to resolve peer host '{peer_host}'"))?;
        self.room_mode = false;
        self.start_boot_frame = start_boot_frame;
        {
            let mut g = self.shared_peers.lock().unwrap();
            for (i, p) in g.peers.iter_mut().enumerate() {
                *p = PeerSlot {
                    slot: i,
                    gekko_handle: -1,
                    ..Default::default()
                };
            }
            g.local_player = 0;
            g.local_port = local_port;
            g.input_delay = delay.min(9);
            g.num_players = 2;
            g.peers[0].active = true;
            g.peers[0].is_local = true;
            g.peers[1].active = true;
            g.peers[1].host = peer_host.to_string();
            g.peers[1].port = peer_port;
            g.peers[1].addr = Some(addr);
            g.phase = "hosting".to_string();
            g.last_error.clear();
        }
        self.ensure_socket_bound()?;
        self.direct_start_requested.store(false, Ordering::Release);
        self.configured.store(true, Ordering::Release);
        Ok(())
    }

    pub fn configure_direct_join(
        &mut self,
        local_port: u16,
        peer_host: &str,
        peer_port: u16,
        slot: usize,
        delay: u8,
        start_boot_frame: u64,
    ) -> Result<(), String> {
        if self.is_connected() {
            return Err("netplay session already running".to_string());
        }
        if peer_host.is_empty() || peer_port == 0 {
            return Err("host and peer_port are required".to_string());
        }
        if !(1..MAX_NET_PLAYERS).contains(&slot) {
            return Err("slot must be 1..3".to_string());
        }
        let addr = resolve_ipv4(peer_host, peer_port)
            .ok_or_else(|| format!("failed to resolve host '{peer_host}'"))?;
        self.room_mode = false;
        self.start_boot_frame = start_boot_frame;
        {
            let mut g = self.shared_peers.lock().unwrap();
            for (i, p) in g.peers.iter_mut().enumerate() {
                *p = PeerSlot {
                    slot: i,
                    gekko_handle: -1,
                    ..Default::default()
                };
            }
            g.local_player = slot;
            g.local_port = local_port;
            g.input_delay = delay.min(9);
            g.num_players = slot + 1;
            g.peers[slot].active = true;
            g.peers[slot].is_local = true;
            g.peers[0].active = true;
            g.peers[0].host = peer_host.to_string();
            g.peers[0].port = peer_port;
            g.peers[0].addr = Some(addr);
            g.phase = "joining".to_string();
            g.last_error.clear();
        }
        self.ensure_socket_bound()?;
        self.direct_start_requested.store(true, Ordering::Release);
        self.configured.store(true, Ordering::Release);
        Ok(())
    }

    pub fn request_direct_start(&mut self) -> Result<(), String> {
        if !self.is_configured() {
            return Err("netplay session is not configured".to_string());
        }
        self.direct_start_requested.store(true, Ordering::Release);
        Ok(())
    }

    pub fn input_delay(&self) -> u8 {
        self.shared_peers.lock().unwrap().input_delay
    }

    pub fn set_input_delay(&mut self, delay: u8) {
        let clamped = delay.min(9);
        self.shared_peers.lock().unwrap().input_delay = clamped;
        if !self.gekko.is_null() && self.local_handle >= 0 {
            unsafe { gekko::gekko_set_local_delay(self.gekko, self.local_handle, clamped) };
        }
    }

    pub fn should_auto_start_at_boundary(&self, boot_frame: u64) -> bool {
        if !self.is_configured() || self.is_connected() {
            return false;
        }
        if boot_frame < self.start_boot_frame {
            return false;
        }
        if !self.direct_start_requested.load(Ordering::Acquire) {
            return false;
        }
        if self.room_mode {
            return self.shared_peers.lock().unwrap().room_ready_for_start;
        }
        true
    }

    pub fn probe_state(&self) -> String {
        self.shared_peers.lock().unwrap().probe_state.clone()
    }

    /// Update active room slots from `BrawlOnlineBridge`, running the ENet `mods-endpoint`
    /// NAT probe on the exact P2P UDP port if the server hasn't seen our endpoint yet.
    pub fn update_room_members(
        &mut self,
        local_slot: usize,
        members: &[super::bridge::RoomMember],
        mm_host: &str,
        mm_port: u16,
        token: &str,
        probed: bool,
    ) {
        if local_slot >= MAX_NET_PLAYERS {
            return;
        }
        if !probed && !token.is_empty() && !self.is_connected() {
            self.run_mm_endpoint_probe(mm_host, mm_port, token);
        }

        let mut g = self.shared_peers.lock().unwrap();
        g.local_player = local_slot;
        for m in members {
            if m.slot == local_slot && !m.host.is_empty() {
                g.local_public_host = m.host.clone();
            }
        }
        if self.is_connected() {
            return;
        }
        for (i, p) in g.peers.iter_mut().enumerate() {
            *p = PeerSlot {
                slot: i,
                gekko_handle: -1,
                ..Default::default()
            };
        }
        let my_pub = g.local_public_host.clone();
        let mut max_slot = local_slot;
        let mut total_remotes = 0usize;
        let mut ready_remotes = 0usize;
        for m in members {
            if m.slot >= MAX_NET_PLAYERS {
                continue;
            }
            let is_local = m.slot == local_slot;
            let mut ps = PeerSlot {
                active: true,
                is_local,
                slot: m.slot,
                name: m.display_name.clone(),
                code: m.connect_code.clone(),
                gekko_handle: -1,
                ..Default::default()
            };
            if !is_local {
                total_remotes += 1;
                let same_lan = !my_pub.is_empty()
                    && !m.host.is_empty()
                    && m.host == my_pub
                    && !m.lan_host.is_empty()
                    && m.lan_port > 0;
                ps.host = if same_lan {
                    m.lan_host.clone()
                } else {
                    m.host.clone()
                };
                ps.port = if same_lan { m.lan_port } else { m.port };
                if !ps.host.is_empty() && ps.port > 0 {
                    ps.addr = resolve_ipv4(&ps.host, ps.port);
                    if ps.addr.is_some() {
                        ready_remotes += 1;
                    }
                }
            }
            g.peers[m.slot] = ps;
            max_slot = max_slot.max(m.slot);
        }
        g.num_players = (max_slot + 1).max(2);
        g.room_ready_for_start = total_remotes > 0 && ready_remotes == total_remotes;
    }

    fn run_mm_endpoint_probe(&mut self, mm_host: &str, mm_port: u16, token: &str) {
        if token.is_empty() || mm_host.is_empty() || mm_port == 0 || self.is_connected() {
            return;
        }
        let local_port = {
            let mut g = self.shared_peers.lock().unwrap();
            if g.last_probe_token == token && g.probe_state == "done" {
                return;
            }
            g.last_probe_token = token.to_string();
            g.probe_state = "probing".to_string();
            if g.local_port == 0 {
                // BrawlOnline P2P UDP range 41000..50999
                let seed = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.subsec_nanos())
                    .unwrap_or(12345);
                g.local_port = 41000 + (seed % 10000) as u16;
            }
            g.local_port
        };

        // Temporarily release P2P socket so ENet probes from the exact local_port.
        self.sock = None;

        let ok = unsafe {
            let bind_addr = enet::ENetAddress {
                host: enet::ENET_HOST_ANY,
                port: local_port,
            };
            let probe_host = enet::enet_host_create(&bind_addr, 1, 2, 0, 0);
            if probe_host.is_null() {
                false
            } else {
                let mut mm_addr = enet::ENetAddress {
                    host: 0,
                    port: mm_port,
                };
                let c_host = CString::new(mm_host).unwrap_or_default();
                let mut probe_ok = false;
                if enet::enet_address_set_host(&mut mm_addr, c_host.as_ptr()) == 0 {
                    let peer = enet::enet_host_connect(probe_host, &mm_addr, 2, 0);
                    if !peer.is_null() {
                        let deadline = Instant::now() + Duration::from_millis(2500);
                        let mut sent = false;
                        while Instant::now() < deadline && !probe_ok {
                            let mut ev = std::mem::zeroed::<enet::ENetEvent>();
                            while enet::enet_host_service(probe_host, &mut ev, 20) > 0 {
                                match ev.type_ {
                                    enet::ENET_EVENT_TYPE_CONNECT if !sent => {
                                        let payload = serde_json::json!({
                                            "type": "mods-endpoint",
                                            "token": token,
                                            "lan": {
                                                "host": self.local_lan_host,
                                                "port": local_port,
                                            }
                                        })
                                        .to_string();
                                        let pkt = enet::enet_packet_create(
                                            payload.as_ptr() as *const c_void,
                                            payload.len(),
                                            enet::ENET_PACKET_FLAG_RELIABLE,
                                        );
                                        if !pkt.is_null() {
                                            enet::enet_peer_send(peer, 0, pkt);
                                            enet::enet_host_flush(probe_host);
                                            sent = true;
                                        }
                                    }
                                    enet::ENET_EVENT_TYPE_RECEIVE => {
                                        if !ev.packet.is_null() {
                                            let data = std::slice::from_raw_parts(
                                                (*ev.packet).data,
                                                (*ev.packet).dataLength,
                                            );
                                            if let Ok(s) = std::str::from_utf8(data)
                                                && s.contains("mods-endpoint-resp")
                                            {
                                                probe_ok = true;
                                            }
                                            enet::enet_packet_destroy(ev.packet);
                                        }
                                    }
                                    enet::ENET_EVENT_TYPE_DISCONNECT => break,
                                    _ => {}
                                }
                            }
                        }
                        enet::enet_peer_reset(peer);
                    }
                }
                enet::enet_host_destroy(probe_host);
                probe_ok
            }
        };

        self.shared_peers.lock().unwrap().probe_state = if ok {
            "done".to_string()
        } else {
            "failed: timeout".to_string()
        };
        let _ = self.ensure_socket_bound();
    }

    fn ensure_socket_bound(&mut self) -> Result<(), String> {
        if self.sock.is_some() {
            return Ok(());
        }
        let port = self.shared_peers.lock().unwrap().local_port;
        let sock = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, port))
            .map_err(|e| format!("UDP bind failed on port {port}: {e}"))?;
        sock.set_nonblocking(true)
            .map_err(|e| format!("set_nonblocking failed: {e}"))?;
        if let Ok(SocketAddr::V4(v4)) = sock.local_addr() {
            self.shared_peers.lock().unwrap().local_port = v4.port();
        }
        self.sock = Some(sock);
        Ok(())
    }

    /// Run Phase A (`'H'` v2 pre-sync ROM/config/S0 handshake) and Phase B (GekkoNet 2–4P sync).
    pub fn start_session(
        &mut self,
        fp: &ContentFingerprint,
        local_ram_hash: u64,
        local_core_hash: u64,
        timeout_ms: u64,
    ) -> Result<(), String> {
        if !self.is_configured() {
            return Err("netplay session is not configured".to_string());
        }
        self.ensure_socket_bound()?;
        self.stop_requested.store(false, Ordering::Release);

        let (local_slot, remote_slots) = {
            let mut g = self.shared_peers.lock().unwrap();
            g.phase = "connecting".to_string();
            g.last_error.clear();
            let mut remotes = Vec::new();
            for p in &mut g.peers {
                p.hello_received = false;
                p.hello_acked = false;
                p.gekko_handle = -1;
                p.connected = p.is_local;
                if p.active && !p.is_local {
                    remotes.push(p.slot);
                }
            }
            (g.local_player, remotes)
        };
        if remote_slots.is_empty() {
            let err = "No remote peers configured".to_string();
            let mut g = self.shared_peers.lock().unwrap();
            g.phase = "error".to_string();
            g.last_error = err.clone();
            return Err(err);
        }

        let num_players = remote_slots.len() + 1;
        let hello_pkt = encode_hello(
            false,
            local_slot as u8,
            num_players as u8,
            fp,
            local_ram_hash,
            local_core_hash,
        );
        let ack_pkt = encode_hello(
            true,
            local_slot as u8,
            num_players as u8,
            fp,
            local_ram_hash,
            local_core_hash,
        );

        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        let mut last_send = Instant::now() - Duration::from_secs(1);
        let mut early_gekko_packets: Vec<PendingPacket> = Vec::new();
        let mut mismatch_err: Option<String> = None;

        let sock = self.sock.as_ref().unwrap();
        let mut buf = [0u8; 2048];

        while Instant::now() < deadline
            && mismatch_err.is_none()
            && !self.stop_requested.load(Ordering::Acquire)
        {
            let all_done = {
                let g = self.shared_peers.lock().unwrap();
                remote_slots
                    .iter()
                    .all(|&s| g.peers[s].hello_received && g.peers[s].hello_acked)
            };
            if all_done {
                break;
            }

            if last_send.elapsed() >= Duration::from_millis(20) {
                for &s in &remote_slots {
                    send_raw_to_slot(sock, &self.shared_peers, &self.packets_sent, s, &hello_pkt);
                    let got = self.shared_peers.lock().unwrap().peers[s].hello_received;
                    if got {
                        send_raw_to_slot(sock, &self.shared_peers, &self.packets_sent, s, &ack_pkt);
                    }
                }
                last_send = Instant::now();
            }

            while let Ok((n, src)) = sock.recv_from(&mut buf) {
                let SocketAddr::V4(src_v4) = src else {
                    continue;
                };
                self.packets_received.fetch_add(1, Ordering::Relaxed);
                if let Some(pkt) = decode_hello(&buf[..n]) {
                    let s = pkt.player_slot;
                    if s < MAX_NET_PLAYERS && s != local_slot {
                        if pkt.rom_hash_lo != fp.rom_hash_lo
                            || pkt.rom_hash_hi != fp.rom_hash_hi
                            || pkt.rdram_size != fp.rdram_size
                            || pkt.overclock != fp.overclock
                            || pkt.num_players != num_players
                        {
                            mismatch_err = Some(format!(
                                "Build/config mismatch with P{}: local rom={:016x}{:016x} rdram={} oc={} n={}, peer rom={:016x}{:016x} rdram={} oc={} n={}",
                                s + 1,
                                fp.rom_hash_lo,
                                fp.rom_hash_hi,
                                fp.rdram_size,
                                fp.overclock,
                                num_players,
                                pkt.rom_hash_lo,
                                pkt.rom_hash_hi,
                                pkt.rdram_size,
                                pkt.overclock,
                                pkt.num_players
                            ));
                            break;
                        }
                        let first_hello = {
                            let mut g = self.shared_peers.lock().unwrap();
                            let first = !g.peers[s].hello_received;
                            g.peers[s].hello_received = true;
                            if pkt.is_ack {
                                g.peers[s].hello_acked = true;
                            }
                            first
                        };
                        if !pkt.is_ack {
                            send_raw_to_slot(
                                sock,
                                &self.shared_peers,
                                &self.packets_sent,
                                s,
                                &ack_pkt,
                            );
                        }
                        if first_hello {
                            eprintln!(
                                "[RollbackNet] P{} Hello from P{}: rom=MATCH ram={} core={}",
                                local_slot,
                                s,
                                if pkt.ram_hash == local_ram_hash {
                                    "MATCH"
                                } else {
                                    "DIFF"
                                },
                                if pkt.core_hash == local_core_hash {
                                    "MATCH"
                                } else {
                                    "DIFF"
                                }
                            );
                        }
                    }
                } else {
                    let from_slot = match_peer_slot(&self.shared_peers, src_v4);
                    early_gekko_packets.push(PendingPacket {
                        from_slot,
                        bytes: buf[..n].to_vec(),
                    });
                }
            }
            thread::sleep(Duration::from_millis(2));
        }

        if let Some(err) = mismatch_err {
            eprintln!("[RollbackNet] P{local_slot} ABORTED: {err}");
            let mut g = self.shared_peers.lock().unwrap();
            g.phase = "error".to_string();
            g.last_error = err.clone();
            return Err(err);
        }

        let all_done = {
            let g = self.shared_peers.lock().unwrap();
            remote_slots
                .iter()
                .all(|&s| g.peers[s].hello_received && g.peers[s].hello_acked)
        };
        if !all_done {
            let err = "Peer handshake timed out".to_string();
            let mut g = self.shared_peers.lock().unwrap();
            g.phase = "error".to_string();
            g.last_error = err.clone();
            return Err(err);
        }
        send_raw_broadcast(sock, &self.shared_peers, &self.packets_sent, &ack_pkt);

        // Phase B: Create and sync GekkoNet session for all active slots (2–4P)
        self.shared_peers.lock().unwrap().phase = "starting".to_string();
        unsafe {
            gekko::gekko_set_suggestion_judge(if self.subframe_enabled {
                Some(suggestion_worse_cost)
            } else {
                None
            });
            let mut sess: *mut gekko::GekkoSession = std::ptr::null_mut();
            if !gekko::gekko_create(&mut sess, gekko::GekkoGameSession) || sess.is_null() {
                let err = "gekko_create() failed".to_string();
                let mut g = self.shared_peers.lock().unwrap();
                g.phase = "error".to_string();
                g.last_error = err.clone();
                return Err(err);
            }
            self.gekko = sess;
        }

        // Put any early packets into ready_packets before starting the I/O thread
        if !early_gekko_packets.is_empty() {
            self.shared_io
                .lock()
                .unwrap()
                .ready_packets
                .extend(early_gekko_packets);
        }

        let sock_clone = sock
            .try_clone()
            .map_err(|e| format!("UDP socket try_clone failed: {e}"))?;
        let mut adapter_state = Box::new(AdapterState {
            sock: sock_clone,
            shared_peers: Arc::clone(&self.shared_peers),
            shared_io: Arc::clone(&self.shared_io),
            packets_sent: Arc::clone(&self.packets_sent),
            gekko_inbox: VecDeque::with_capacity(64),
            adapter_results: Vec::with_capacity(64),
            subframe_enabled: self.subframe_enabled,
            gekko: self.gekko,
            suggestions_received: 0,
        });
        let adapter_ptr: *mut AdapterState = &mut *adapter_state;
        ACTIVE_ADAPTER_PTR.store(adapter_ptr, Ordering::Release);
        self.adapter_box = Some(adapter_state);

        let ordered_slots: Vec<usize> = {
            let g = self.shared_peers.lock().unwrap();
            (0..MAX_NET_PLAYERS)
                .filter(|&i| g.peers[i].active)
                .collect()
        };
        let input_delay = {
            let mut g = self.shared_peers.lock().unwrap();
            g.num_players = ordered_slots.len();
            g.input_delay
        };

        let mut cfg = gekko::GekkoConfig {
            num_players: ordered_slots.len() as u8,
            max_spectators: 0,
            input_prediction_window: self.max_rollback,
            spectator_delay: 0,
            input_size: std::mem::size_of::<WireInput>() as u32,
            state_size: std::mem::size_of::<u64>() as u32,
            limited_saving: false,
            desync_detection: true,
            check_distance: 15,
        };

        let mut adapter = Box::new(gekko::GekkoNetAdapter {
            send_data: Some(adapter_send),
            receive_data: Some(adapter_receive),
            free_data: Some(adapter_free),
        });
        let adapter_raw: *mut gekko::GekkoNetAdapter = &mut *adapter;
        self.adapter_struct = Some(adapter);

        unsafe {
            gekko::gekko_start(self.gekko, &mut cfg);
            gekko::gekko_net_adapter_set(self.gekko, adapter_raw);
            gekko::gekko_set_disconnect_timeout(self.gekko, 15000);
        }

        for &s in &ordered_slots {
            if s == local_slot {
                let h = unsafe {
                    gekko::gekko_add_actor(
                        self.gekko,
                        gekko::GekkoLocalPlayer,
                        std::ptr::null_mut(),
                    )
                };
                self.local_handle = h;
                self.shared_peers.lock().unwrap().peers[s].gekko_handle = h;
            } else {
                let mut slot_byte = s as u8;
                let mut peer_addr = gekko::GekkoNetAddress {
                    data: &mut slot_byte as *mut u8 as *mut c_void,
                    size: 1,
                };
                let h = unsafe {
                    gekko::gekko_add_actor(self.gekko, gekko::GekkoRemotePlayer, &mut peer_addr)
                };
                self.shared_peers.lock().unwrap().peers[s].gekko_handle = h;
            }
        }
        unsafe {
            gekko::gekko_set_local_delay(self.gekko, self.local_handle, input_delay);
        }

        self.start_io_thread()?;
        self.session_started = false;
        while Instant::now() < deadline
            && !self.session_started
            && !self.stop_requested.load(Ordering::Acquire)
        {
            unsafe {
                gekko::gekko_network_poll(self.gekko);
                let mut ev_count: c_int = 0;
                gekko::gekko_update_session(self.gekko, &mut ev_count);
            }
            self.process_session_events();
            if !self.session_started {
                thread::sleep(Duration::from_millis(2));
            }
        }

        if !self.session_started {
            let err = "GekkoNet sync timed out".to_string();
            let mut g = self.shared_peers.lock().unwrap();
            g.phase = "error".to_string();
            g.last_error = err.clone();
            return Err(err);
        }

        {
            let mut g = self.shared_peers.lock().unwrap();
            g.phase = "running".to_string();
            g.connected = true;
        }
        self.connected.store(true, Ordering::Release);
        self.next_frame_wall = Instant::now();
        eprintln!(
            "[RollbackNet] P{local_slot} GekkoNet session STARTED ({} players, delay={input_delay}f, maxRb={}f, subframe={})",
            ordered_slots.len(),
            self.max_rollback,
            if self.subframe_enabled { "ON" } else { "OFF" }
        );
        Ok(())
    }

    fn start_io_thread(&mut self) -> Result<(), String> {
        if self.io_thread.is_some() {
            return Ok(());
        }
        let sock = self
            .sock
            .as_ref()
            .ok_or_else(|| "socket not bound".to_string())?
            .try_clone()
            .map_err(|e| format!("try_clone failed: {e}"))?;
        let stop = Arc::clone(&self.io_stop);
        stop.store(false, Ordering::Release);
        let peers = Arc::clone(&self.shared_peers);
        let io = Arc::clone(&self.shared_io);
        let rx_cnt = Arc::clone(&self.packets_received);
        let sim = self.sim_cfg;

        self.io_thread = Some(
            thread::Builder::new()
                .name("greedent64-net-io".to_string())
                .spawn(move || {
                    let mut buf = [0u8; 2048];
                    while !stop.load(Ordering::Acquire) {
                        let now = Instant::now();
                        while let Ok((n, src)) = sock.recv_from(&mut buf) {
                            let SocketAddr::V4(src_v4) = src else {
                                continue;
                            };
                            rx_cnt.fetch_add(1, Ordering::Relaxed);
                            let from_slot = match_peer_slot(&peers, src_v4);
                            let pkt = PendingPacket {
                                from_slot,
                                bytes: buf[..n].to_vec(),
                            };
                            let mut guard = io.lock().unwrap();
                            if sim.loss_pct > 0 {
                                guard.sim_rng ^= guard.sim_rng << 13;
                                guard.sim_rng ^= guard.sim_rng >> 7;
                                guard.sim_rng ^= guard.sim_rng << 17;
                                if (guard.sim_rng % 100) < sim.loss_pct as u64 {
                                    continue;
                                }
                            }
                            if sim.latency_ms > 0 || sim.jitter_ms > 0 {
                                let jitter = if sim.jitter_ms > 0 {
                                    guard.sim_rng ^= guard.sim_rng << 13;
                                    guard.sim_rng ^= guard.sim_rng >> 7;
                                    guard.sim_rng ^= guard.sim_rng << 17;
                                    let span = sim.jitter_ms * 2 + 1;
                                    (guard.sim_rng % span) as i64 - sim.jitter_ms as i64
                                } else {
                                    0
                                };
                                let delay_ms = (sim.latency_ms as i64 + jitter).max(0) as u64;
                                guard.delay_queue.push(DelayedPacket {
                                    deliver_at: now + Duration::from_millis(delay_ms),
                                    pkt,
                                });
                            } else {
                                guard.ready_packets.push(pkt);
                            }
                        }

                        {
                            let mut guard = io.lock().unwrap();
                            if !guard.delay_queue.is_empty() {
                                let mut i = 0;
                                while i < guard.delay_queue.len() {
                                    if guard.delay_queue[i].deliver_at <= now {
                                        let dp = guard.delay_queue.swap_remove(i);
                                        guard.ready_packets.push(dp.pkt);
                                    } else {
                                        i += 1;
                                    }
                                }
                            }
                        }

                        thread::sleep(Duration::from_micros(500));
                    }
                })
                .map_err(|e| format!("failed to spawn net-io thread: {e}"))?,
        );
        Ok(())
    }

    pub fn poll_network(&mut self) {
        if let Some(st) = self.adapter_box.as_mut() {
            drain_adapter_inbox(st);
            self.stats.suggestions_received = st.suggestions_received;
        }
        if !self.gekko.is_null() {
            unsafe { gekko::gekko_network_poll(self.gekko) };
            self.process_session_events();
        }
    }

    fn process_session_events(&mut self) {
        if self.gekko.is_null() {
            return;
        }
        let mut count: c_int = 0;
        let events = unsafe { gekko::gekko_session_events(self.gekko, &mut count) };
        if events.is_null() || count <= 0 {
            return;
        }
        let slice = unsafe { std::slice::from_raw_parts(events, count as usize) };
        let local_slot = self.local_slot();
        for &ev_ptr in slice {
            if ev_ptr.is_null() {
                continue;
            }
            let ev = unsafe { &*ev_ptr };
            match ev.type_ {
                gekko::GekkoSessionStarted => {
                    self.session_started = true;
                }
                gekko::GekkoPlayerConnected => {
                    let handle = unsafe { ev.data.connected.handle };
                    let mut g = self.shared_peers.lock().unwrap();
                    if let Some(p) = g
                        .peers
                        .iter_mut()
                        .find(|p| p.active && !p.is_local && p.gekko_handle == handle)
                    {
                        p.connected = true;
                    }
                }
                gekko::GekkoPlayerDisconnected => {
                    let handle = unsafe { ev.data.disconnected.handle };
                    let mut g = self.shared_peers.lock().unwrap();
                    if let Some(p) = g
                        .peers
                        .iter_mut()
                        .find(|p| p.active && !p.is_local && p.gekko_handle == handle)
                    {
                        p.connected = false;
                    }
                }
                gekko::GekkoDesyncDetected => {
                    let d = unsafe { ev.data.desynced };
                    self.stats.desyncs_detected += 1;
                    eprintln!(
                        "[RollbackNet] P{} GEKKONET DESYNC DETECTED frame={} local={:#010x} remote={:#010x} (handle={})",
                        local_slot, d.frame, d.local_checksum, d.remote_checksum, d.remote_handle
                    );
                }
                _ => {}
            }
        }
    }

    fn send_subframe_suggestion(&mut self, frame: i32, input: WireInput) {
        let Some(sock) = self.sock.as_ref() else {
            return;
        };
        self.suggest_seq = self.suggest_seq.wrapping_add(1);
        let mut pkt = [0u8; SUGGEST_PACKET_LEN];
        pkt[0] = SUGGEST_TAG;
        pkt[1] = SUGGEST_VERSION;
        pkt[2..6].copy_from_slice(&frame.to_le_bytes());
        pkt[6..10].copy_from_slice(&self.suggest_seq.to_le_bytes());
        pkt[10..14].copy_from_slice(&input.data.to_le_bytes());
        send_raw_broadcast(sock, &self.shared_peers, &self.packets_sent, &pkt);
        self.suggestions_sent.fetch_add(1, Ordering::Relaxed);
    }

    /// 60 Hz frame pacing with `gekko_frames_ahead()` adjustment + 1000 Hz subframe `'S'` polling.
    pub fn pace_and_sample_subframe<F>(&mut self, mut sample_local: F)
    where
        F: FnMut(f64) -> ui::input::InputData,
    {
        const BASE_FRAME_NS: i64 = 16_666_667;
        let ahead = if !self.gekko.is_null() {
            unsafe { gekko::gekko_frames_ahead(self.gekko) }
        } else {
            0.0
        };
        let adj_ns: i64 = if ahead > 0.5 {
            ((ahead * 750_000.0) as i64).min(2_000_000)
        } else if ahead < -0.5 {
            ((ahead * 750_000.0) as i64).max(-1_500_000)
        } else {
            0
        };

        let period = Duration::from_nanos((BASE_FRAME_NS + adj_ns).max(1_000_000) as u64);
        let frame_start = self.next_frame_wall;
        self.next_frame_wall += period;
        let now0 = Instant::now();
        if now0 > self.next_frame_wall + Duration::from_nanos(BASE_FRAME_NS as u64) {
            self.next_frame_wall = now0;
        }

        let target_frame = if !self.gekko.is_null() {
            unsafe { gekko::gekko_local_input_frame(self.gekko, self.local_handle) + 1 }
        } else {
            0
        };

        while !self.stop_requested.load(Ordering::Acquire) {
            let now = Instant::now();
            self.poll_network();
            if self.subframe_enabled && !self.gekko.is_null() {
                let elapsed = now.saturating_duration_since(frame_start);
                let phase = (elapsed.as_secs_f64() / period.as_secs_f64()).clamp(0.0, 0.99);
                if phase >= 0.05 {
                    let cur = WireInput::from_input(sample_local(phase));
                    let changed = {
                        let mut io = self.shared_io.lock().unwrap();
                        if meaningful_change(io.last_known_by_peer, cur) {
                            io.last_known_by_peer = cur;
                            true
                        } else {
                            false
                        }
                    };
                    if changed {
                        self.send_subframe_suggestion(target_frame, cur);
                    }
                }
            }
            if now >= self.next_frame_wall {
                break;
            }
            let rem = self.next_frame_wall - now;
            thread::sleep(rem.min(Duration::from_millis(1)));
        }
    }

    /// Submit local input to GekkoNet, drain events (handling immediate `Save`/`Load`), and
    /// return the ordered queue of `AdvanceOp`s to execute.
    pub fn step_session<F>(
        &mut self,
        local_input: ui::input::InputData,
        mut on_event: F,
        out_ops: &mut VecDeque<AdvanceOp>,
    ) -> bool
    where
        F: FnMut(StepEvent),
    {
        out_ops.clear();
        if self.gekko.is_null() || !self.is_connected() {
            return false;
        }

        let mut wire = WireInput::from_input(local_input);
        unsafe {
            gekko::gekko_add_local_input(
                self.gekko,
                self.local_handle,
                &mut wire as *mut WireInput as *mut c_void,
            );
            gekko::gekko_send_local_inputs(self.gekko);
        }
        {
            let mut io = self.shared_io.lock().unwrap();
            io.last_known_by_peer = wire;
        }

        let ordered_slots: Vec<usize> = {
            let g = self.shared_peers.lock().unwrap();
            (0..MAX_NET_PLAYERS)
                .filter(|&i| g.peers[i].active)
                .collect()
        };

        let mut count: c_int = 0;
        let mut events: *mut *mut gekko::GekkoGameEvent = std::ptr::null_mut();
        while !self.stop_requested.load(Ordering::Acquire) {
            events = unsafe { gekko::gekko_update_session(self.gekko, &mut count) };
            self.process_session_events();
            let slice = if !events.is_null() && count > 0 {
                unsafe { std::slice::from_raw_parts(events, count as usize) }
            } else {
                &[]
            };
            let has_advance = slice
                .iter()
                .any(|&ep| !ep.is_null() && unsafe { (*ep).type_ } == gekko::GekkoAdvanceEvent);
            if has_advance {
                break;
            }
            for &ep in slice {
                if !ep.is_null() && unsafe { (*ep).type_ } == gekko::GekkoSaveEvent {
                    let s = unsafe { (*ep).data.save };
                    if !s.state_len.is_null() {
                        unsafe { *s.state_len = std::mem::size_of::<u64>() as u32 };
                    }
                    on_event(StepEvent::Save {
                        frame: s.frame,
                        checksum_out: s.checksum,
                    });
                }
            }
            self.stats.stall_waits += 1;
            thread::sleep(Duration::from_micros(500));
            self.poll_network();
        }
        if self.stop_requested.load(Ordering::Acquire) || events.is_null() || count <= 0 {
            return false;
        }

        let slice = unsafe { std::slice::from_raw_parts(events, count as usize) };
        let mut saw_load = false;
        let mut rollback_count_in_batch = 0u64;
        for &ep in slice {
            if ep.is_null() {
                continue;
            }
            let e = unsafe { &*ep };
            match e.type_ {
                gekko::GekkoSaveEvent => {
                    let s = unsafe { e.data.save };
                    if !s.state_len.is_null() {
                        unsafe { *s.state_len = std::mem::size_of::<u64>() as u32 };
                    }
                    if let Some(last) = out_ops.back_mut() {
                        last.save_after = Some((s.frame, s.checksum));
                    } else {
                        on_event(StepEvent::Save {
                            frame: s.frame,
                            checksum_out: s.checksum,
                        });
                    }
                }
                gekko::GekkoLoadEvent => {
                    let l = unsafe { e.data.load };
                    saw_load = true;
                    on_event(StepEvent::Load { frame: l.frame });
                }
                gekko::GekkoAdvanceEvent => {
                    let adv = unsafe { e.data.adv };
                    let mut inputs = [ui::input::InputData::default(); MAX_NET_PLAYERS];
                    let expected_bytes = ordered_slots.len() * std::mem::size_of::<WireInput>();
                    if !adv.inputs.is_null() && (adv.input_len as usize) >= expected_bytes {
                        let raw = unsafe { std::slice::from_raw_parts(adv.inputs, expected_bytes) };
                        for (idx, &slot) in ordered_slots.iter().enumerate() {
                            let off = idx * 4;
                            let w = WireInput {
                                data: u32::from_ne_bytes(raw[off..off + 4].try_into().unwrap()),
                            };
                            inputs[slot] = w.to_input();
                        }
                    }
                    if adv.rolling_back {
                        rollback_count_in_batch += 1;
                    }
                    out_ops.push_back(AdvanceOp {
                        frame: adv.frame,
                        rolling_back: adv.rolling_back,
                        inputs,
                        save_after: None,
                    });
                }
                _ => {}
            }
        }

        if saw_load {
            self.stats.rollbacks_triggered += 1;
            let depth = rollback_count_in_batch.max(1);
            self.stats.rollback_frames_total += depth;
            if depth > self.stats.max_rollback_depth {
                self.stats.max_rollback_depth = depth;
            }
            let bucket = (depth as usize).min(MAX_TRACKED_ROLLBACK_DEPTH);
            self.stats.by_depth[bucket] += 1;
        }
        self.stats.frames_simulated += 1;
        !out_ops.is_empty()
    }

    pub fn current_gekko_frame(&self) -> i32 {
        if self.gekko.is_null() {
            0
        } else {
            unsafe { gekko::gekko_current_frame(self.gekko) }
        }
    }

    pub fn confirmed_gekko_frame(&self) -> i32 {
        if self.gekko.is_null() {
            -1
        } else {
            unsafe { gekko::gekko_confirmed_frame(self.gekko) }
        }
    }

    pub fn frames_ahead(&self) -> f32 {
        if self.gekko.is_null() {
            0.0
        } else {
            unsafe { gekko::gekko_frames_ahead(self.gekko) }
        }
    }

    pub fn stop_session(&mut self) {
        self.stop_requested.store(true, Ordering::Release);
        self.connected.store(false, Ordering::Release);
        self.io_stop.store(true, Ordering::Release);
        if let Some(t) = self.io_thread.take() {
            let _ = t.join();
        }
        if !self.gekko.is_null() {
            unsafe { gekko::gekko_destroy(&mut self.gekko) };
            self.gekko = std::ptr::null_mut();
        }
        if let Some(mut ab) = self.adapter_box.take() {
            let expected: *mut AdapterState = &mut *ab;
            let _ = ACTIVE_ADAPTER_PTR.compare_exchange(
                expected,
                std::ptr::null_mut(),
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
        self.adapter_struct = None;
        let mut g = self.shared_peers.lock().unwrap();
        g.phase = "stopped".to_string();
        g.connected = false;
    }

    pub fn hud_summary(&self, room_code: Option<&str>) -> Option<String> {
        if !self.is_configured() {
            return None;
        }
        let g = self.shared_peers.lock().unwrap();
        let delay = g.input_delay;
        if !self.is_connected() {
            if let Some(code) = room_code.filter(|c| !c.is_empty()) {
                return Some(format!("Room: {code} | Delay: {delay}f | {}", g.phase));
            }
            return Some(format!("RB {delay}f | {}", g.phase));
        }

        let mut max_rtt: Option<u32> = None;
        if !self.gekko.is_null() {
            for p in &g.peers {
                if !p.active || p.is_local || p.gekko_handle < 0 {
                    continue;
                }
                let mut ns = unsafe { std::mem::zeroed::<gekko::GekkoNetworkStats>() };
                unsafe { gekko::gekko_network_stats(self.gekko, p.gekko_handle, &mut ns) };
                if ns.avg_ping > 0.0 {
                    let ping = ns.avg_ping.round() as u32;
                    max_rtt = Some(max_rtt.map_or(ping, |cur| cur.max(ping)));
                }
            }
        }
        let rtt_str = max_rtt.map_or_else(|| "--ms".to_string(), |ms| format!("{ms}ms"));
        let mut text = format!(
            "RB {delay}f | {rtt_str} | rb:{} (max {}f)",
            self.stats.rollbacks_triggered, self.stats.max_rollback_depth
        );
        if self.stats.desyncs_detected > 0 {
            text.push_str(&format!(" | DESYNC:{}", self.stats.desyncs_detected));
        }
        Some(text)
    }

    pub fn build_session_json(&self) -> serde_json::Value {
        let g = self.shared_peers.lock().unwrap();
        let mut peers = Vec::new();
        for (i, p) in g.peers.iter().enumerate() {
            if !p.active || p.is_local {
                continue;
            }
            let mut rtt = -1.0f64;
            if !self.gekko.is_null() && p.gekko_handle >= 0 {
                let mut ns = unsafe { std::mem::zeroed::<gekko::GekkoNetworkStats>() };
                unsafe { gekko::gekko_network_stats(self.gekko, p.gekko_handle, &mut ns) };
                rtt = ns.avg_ping as f64;
            }
            peers.push(serde_json::json!({
                "slot": i + 1,
                "connected": p.connected,
                "rttMs": rtt,
            }));
        }
        serde_json::json!({
            "phase": g.phase,
            "error": g.last_error,
            "players": g.num_players,
            "epoch": 1,
            "frame": self.current_gekko_frame(),
            "confirmed_frame": self.confirmed_gekko_frame(),
            "slot": g.local_player,
            "delay": g.input_delay,
            "stall_polls": self.stats.stall_waits,
            "frames_ahead": self.frames_ahead(),
            "rollbacks": self.stats.rollbacks_triggered,
            "frames_resimulated": self.stats.rollback_frames_total,
            "max_rollback_depth": self.stats.max_rollback_depth,
            "desyncs": self.stats.desyncs_detected,
            "peers": peers,
        })
    }

    pub fn build_netplay_status_json(&self) -> serde_json::Value {
        let mut obj = self.build_session_json();
        let g = self.shared_peers.lock().unwrap();
        let mut by_depth = serde_json::Map::new();
        for (d, &cnt) in self
            .stats
            .by_depth
            .iter()
            .enumerate()
            .take(MAX_TRACKED_ROLLBACK_DEPTH + 1)
            .skip(1)
        {
            if cnt > 0 {
                by_depth.insert(d.to_string(), serde_json::json!(cnt));
            }
        }
        let mut sugg = unsafe { std::mem::zeroed::<gekko::GekkoSuggestionStats>() };
        if !self.gekko.is_null() {
            unsafe { gekko::gekko_suggestion_stats(self.gekko, &mut sugg) };
        }
        if let Some(map) = obj.as_object_mut() {
            map.insert("configured".into(), serde_json::json!(self.is_configured()));
            map.insert("connected".into(), serde_json::json!(self.is_connected()));
            map.insert("local_port".into(), serde_json::json!(g.local_port));
            map.insert("subframe".into(), serde_json::json!(self.subframe_enabled));
            map.insert(
                "packets_sent".into(),
                serde_json::json!(self.packets_sent.load(Ordering::Relaxed)),
            );
            map.insert(
                "packets_received".into(),
                serde_json::json!(self.packets_received.load(Ordering::Relaxed)),
            );
            map.insert(
                "suggestions_sent".into(),
                serde_json::json!(self.suggestions_sent.load(Ordering::Relaxed)),
            );
            map.insert(
                "suggestions_received".into(),
                serde_json::json!(self.stats.suggestions_received),
            );
            map.insert(
                "suggestion_stats".into(),
                serde_json::json!({
                    "received": sugg.received,
                    "stale": sugg.stale,
                    "changed": sugg.changed,
                    "checked": sugg.checked,
                    "wrong": sugg.wrong,
                    "helped": sugg.helped,
                    "hurt": sugg.hurt,
                    "shown_wrong": sugg.shown_wrong,
                    "worse": sugg.worse,
                    "ignored": sugg.ignored,
                }),
            );
            map.insert(
                "rollback".into(),
                serde_json::json!({
                    "count": self.stats.rollbacks_triggered,
                    "frames": self.stats.rollback_frames_total,
                    "max_depth": self.stats.max_rollback_depth,
                    "desyncs": self.stats.desyncs_detected,
                    "by_depth": by_depth,
                }),
            );
        }
        obj
    }
}

impl Default for RollbackNet {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for RollbackNet {
    fn drop(&mut self) {
        self.stop_session();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_wire(buttons: u16, sx: i8, sy: i8) -> WireInput {
        WireInput {
            data: (buttons as u32) | ((sx as u8 as u32) << 16) | ((sy as u8 as u32) << 24),
        }
    }

    #[test]
    fn wire_input_meaningful_change_and_judge() {
        let neutral = pack_wire(0, 0, 0);
        let deadzone_wiggle = pack_wire(0, 12, -15);
        let tilt_right = pack_wire(0, 60, 0);
        let smash_right = pack_wire(0, 80, 0);
        let press_a = pack_wire(1 << 7, 0, 0);

        assert!(!meaningful_change(neutral, deadzone_wiggle));
        assert!(meaningful_change(neutral, tilt_right));
        assert!(meaningful_change(tilt_right, smash_right));
        assert!(meaningful_change(neutral, press_a));

        let p = neutral.data.to_ne_bytes();
        let s = press_a.data.to_ne_bytes();
        let r_right = press_a.data.to_ne_bytes();
        let r_wrong = neutral.data.to_ne_bytes();
        assert_eq!(
            unsafe { suggestion_worse_cost(p.as_ptr(), s.as_ptr(), r_right.as_ptr()) },
            0
        );
        assert_eq!(
            unsafe { suggestion_worse_cost(p.as_ptr(), s.as_ptr(), r_wrong.as_ptr()) },
            100
        );
    }

    #[test]
    fn machine_session_json_roundtrip() {
        let cfg = MachineSessionConfig::from_json_str(
            r#"{"slot":1,"port":7101,"delay":2,"max_rollback":8,"subframe":true,"rtc":1767225600,"peers":[{"slot":0,"host":"127.0.0.1","port":7100},{"slot":2,"host":"127.0.0.1","port":7102}]}"#,
        )
        .unwrap();
        assert_eq!(cfg.local_slot, 1);
        assert_eq!(cfg.local_port, 7101);
        assert_eq!(cfg.delay, 2);
        assert_eq!(cfg.peers.len(), 2);
    }
}
