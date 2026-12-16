//! BrawlOnline.net ENet `mm` room client and `<User>/Online/` launcher file handoff.
//!
//! Wire-compatible with `brawlonline.net` (`mm.brawlonline.net:43113`, ENet 1.3 + `ENET_BRAWL_IPV6=1`)
//! and `launcher/src/dolphin/mods/room_files.ts`:
//! - Reads `user.json`, `mods-request.json`, and `input-delay.json` from `<OnlineDir>`
//! - Atomically writes `mods-room.json` on state changes and every 5 s heartbeat
//! - Handles `hello`/`hello-resp`, `mods-create`, `mods-join`, `mods-state`, `mods-leave`,
//!   `mods-kick`, `mods-slot`, `mods-public`, `mods-controller`, `mods-error`

use super::ffi::enet;
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::ffi::{CString, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime};

const APP_VERSION: &str = "0.1.0";
#[cfg(target_os = "windows")]
const APP_PLATFORM: &str = "windows";
#[cfg(target_os = "macos")]
const APP_PLATFORM: &str = "macos";
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
const APP_PLATFORM: &str = "linux";

const MM_CHANNELS: usize = 3;
const BUILD_HASH_LEN: usize = 64;
const MAX_MSG_BYTES: usize = 16 * 1024;
const MAX_REQ_FILE_BYTES: usize = 8192;

#[derive(Clone, Debug, Default)]
pub struct UserInfo {
    pub logged_in: bool,
    pub uid: String,
    pub play_key: String,
    pub display_name: String,
    pub connect_code: String,
    pub latest_version: String,
}

#[derive(Clone, Debug, Default)]
pub struct RoomMember {
    pub slot: usize, // 0..3
    pub display_name: String,
    pub connect_code: String,
    pub controller: String,
    pub host: String,
    pub port: u16,
    pub lan_host: String,
    pub lan_port: u16,
    pub host6: String,
    pub port6: u16,
}

#[derive(Clone, Debug)]
pub struct ModsRoomConfig {
    pub active: bool,
    pub is_host: bool,
    pub join_code: String,
    pub build_hash: String,
    pub build_name: String,
    pub is_public: bool,
    pub controller: String,
    pub delay: u8,
    pub local_port: u16,
    pub rtc: i64,
    pub start_boot_frame: u64,
}

impl Default for ModsRoomConfig {
    fn default() -> Self {
        Self {
            active: false,
            is_host: false,
            join_code: String::new(),
            build_hash: String::new(),
            build_name: String::new(),
            is_public: true,
            controller: "n64".to_string(),
            delay: 2,
            local_port: 0,
            rtc: 1_767_225_600,
            start_boot_frame: 1,
        }
    }
}

impl ModsRoomConfig {
    pub fn from_json_str(raw: &str, cli_delay: Option<u8>) -> Result<Self, String> {
        let v: serde_json::Value =
            serde_json::from_str(raw).map_err(|e| format!("--mods-room invalid JSON: {e}"))?;
        let o = v
            .as_object()
            .ok_or_else(|| "--mods-room is not a JSON object".to_string())?;
        let build = o.get("build").and_then(|x| x.as_object());
        let hash = build
            .and_then(|b| b.get("hash"))
            .and_then(|x| x.as_str())
            .unwrap_or("");
        if !hash.is_empty()
            && (hash.len() != BUILD_HASH_LEN
                || !hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
        {
            return Err("--mods-room: build.hash must be 64 lowercase hex digits".to_string());
        }
        let is_host = o.get("host").and_then(|x| x.as_bool()).unwrap_or(false);
        let join_code = o
            .get("join")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .chars()
            .take(16)
            .collect::<String>();
        if is_host == !join_code.is_empty() {
            return Err(
                "--mods-room: specify either \"host\": true or \"join\": \"<code>\"".to_string(),
            );
        }

        let default_delay = cli_delay.unwrap_or(2).min(9) as u64;
        let delay = o
            .get("delay")
            .and_then(|x| x.as_u64())
            .unwrap_or(default_delay)
            .min(9) as u8;
        let local_port = o
            .get("port")
            .and_then(|x| x.as_u64())
            .unwrap_or(0)
            .min(65535) as u16;
        let rtc = o
            .get("rtc")
            .and_then(|x| x.as_i64())
            .filter(|&r| r >= 946_684_800)
            .unwrap_or(1_767_225_600);
        let start_boot_frame = o
            .get("start_boot_frame")
            .and_then(|x| x.as_u64())
            .unwrap_or(1)
            .max(1);

        Ok(Self {
            active: true,
            is_host,
            join_code,
            build_hash: hash.to_string(),
            build_name: build
                .and_then(|b| b.get("name"))
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .chars()
                .take(64)
                .collect(),
            is_public: o.get("public").and_then(|x| x.as_bool()).unwrap_or(true),
            controller: o
                .get("controller")
                .and_then(|x| x.as_str())
                .unwrap_or("n64")
                .chars()
                .take(16)
                .collect(),
            delay,
            local_port,
            rtc,
            start_boot_frame,
        })
    }
}

#[derive(Clone, Debug)]
pub enum BridgeEvent {
    RoomMembersUpdated {
        local_slot: usize,
        members: Vec<RoomMember>,
        mm_host: String,
        mm_port: u16,
        token: String,
        probed: bool,
    },
    InputDelayChanged(u8),
    RoomLeft,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ConnState {
    Down,
    Connecting,
    Hello,
    Online,
}

impl ConnState {
    fn as_str(self) -> &'static str {
        match self {
            ConnState::Down => "down",
            ConnState::Connecting => "connecting",
            ConnState::Hello => "hello",
            ConnState::Online => "online",
        }
    }
}

#[derive(Clone, Debug)]
struct RoomView {
    code: String,
    is_public: bool,
    build_hash: String,
    build_name: String,
    host: i32,
    you: i32,
    token: String,
    open: [bool; 4],
    slots: [Option<RoomMember>; 4],
}

struct BridgeState {
    online_dir: PathBuf,
    mm_host: String,
    mm_port: u16,
    user: UserInfo,
    user_mtime: Option<SystemTime>,
    cfg: ModsRoomConfig,
    conn: ConnState,
    conn_error: String,
    conn_hold: bool,
    connects: u64,
    hellos: u64,
    drops: u64,
    sent: u64,
    received: u64,
    sent_on_conn: u64,
    room_code: String,
    room_slot: i32,
    leaving: bool,
    done: bool,
    ever_in: bool,
    quit_after_write: bool,
    leave_at: Option<Instant>,
    view: Option<RoomView>,
    error: String,
    states: u64,
    outbox: VecDeque<String>,
    log_lines: VecDeque<String>,
    last_request: serde_json::Value,
    last_delay_req_id: String,
    last_written_key: String,
    last_written_at: Option<Instant>,
    session_json: serde_json::Value,
    probe_state: String,
    events: VecDeque<BridgeEvent>,
}

impl BridgeState {
    fn push_log(&mut self, line: String) {
        eprintln!("[BrawlOnline] {line}");
        if self.log_lines.len() >= 64 {
            self.log_lines.pop_front();
        }
        self.log_lines.push_back(line);
    }
}

pub struct BrawlOnlineBridge {
    state: Arc<Mutex<BridgeState>>,
    running: Arc<AtomicBool>,
    quit_requested: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    enet_inited: bool,
}

impl BrawlOnlineBridge {
    pub fn start(online_dir: PathBuf, mm_host: String, mm_port: u16, cfg: ModsRoomConfig) -> Self {
        let enet_inited = unsafe { enet::enet_initialize() == 0 };
        let state = Arc::new(Mutex::new(BridgeState {
            online_dir,
            mm_host,
            mm_port,
            user: UserInfo::default(),
            user_mtime: None,
            cfg,
            conn: ConnState::Down,
            conn_error: String::new(),
            conn_hold: false,
            connects: 0,
            hellos: 0,
            drops: 0,
            sent: 0,
            received: 0,
            sent_on_conn: 0,
            room_code: String::new(),
            room_slot: 0,
            leaving: false,
            done: false,
            ever_in: false,
            quit_after_write: false,
            leave_at: None,
            view: None,
            error: String::new(),
            states: 0,
            outbox: VecDeque::new(),
            log_lines: VecDeque::new(),
            last_request: serde_json::Value::Null,
            last_delay_req_id: String::new(),
            last_written_key: String::new(),
            last_written_at: None,
            session_json: serde_json::json!({}),
            probe_state: "idle".to_string(),
            events: VecDeque::new(),
        }));

        poll_user_json(&state);

        let running = Arc::new(AtomicBool::new(true));
        let quit_requested = Arc::new(AtomicBool::new(false));
        let st_clone = Arc::clone(&state);
        let run_clone = Arc::clone(&running);
        let quit_clone = Arc::clone(&quit_requested);

        let worker = thread::Builder::new()
            .name("greedent64-brawlonline".to_string())
            .spawn(move || worker_main(st_clone, run_clone, quit_clone))
            .ok();

        Self {
            state,
            running,
            quit_requested,
            worker,
            enet_inited,
        }
    }

    pub fn drain_events(&self) -> Vec<BridgeEvent> {
        let mut g = self.state.lock().unwrap();
        g.events.drain(..).collect()
    }

    pub fn update_session_telemetry(&self, session_json: serde_json::Value, probe_state: String) {
        let mut g = self.state.lock().unwrap();
        g.session_json = session_json;
        g.probe_state = probe_state;
    }

    pub fn take_quit_request(&self) -> bool {
        self.quit_requested.swap(false, Ordering::AcqRel)
    }

    pub fn room_code(&self) -> String {
        self.state.lock().unwrap().room_code.clone()
    }

    pub fn handle_mods_request(
        &self,
        args: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<(), String> {
        handle_mods_request_inner(&self.state, args)
    }

    pub fn online_status_json(&self) -> serde_json::Value {
        let g = self.state.lock().unwrap();
        serde_json::json!({
            "logged_in": g.user.logged_in,
            "uid": g.user.uid,
            "display_name": g.user.display_name,
            "connect_code": g.user.connect_code,
            "latest_version": g.user.latest_version,
            "app_version": APP_VERSION,
            "platform": APP_PLATFORM,
            "online_dir": g.online_dir.to_string_lossy(),
            "mm_host": g.mm_host,
            "mm_port": g.mm_port,
            "conn": g.conn.as_str(),
            "conn_error": g.conn_error,
        })
    }

    pub fn mods_status_json(&self) -> serde_json::Value {
        let g = self.state.lock().unwrap();
        let kind = if !g.cfg.active {
            "none"
        } else if g.cfg.is_host {
            "host"
        } else {
            "join"
        };
        let state = if !g.cfg.active {
            "none"
        } else if g.done {
            "left"
        } else if g.view.is_some() {
            "in"
        } else {
            "joining"
        };
        let mut out = serde_json::json!({
            "kind": kind,
            "state": state,
            "error": g.error,
            "done": g.done,
            "states": g.states,
            "conn": g.conn.as_str(),
            "probe": g.probe_state,
            "log": g.log_lines.iter().cloned().collect::<Vec<_>>(),
        });
        if let Some(v) = &g.view {
            let slots: Vec<serde_json::Value> = (0..4)
                .map(|i| {
                    let mut so = serde_json::json!({
                        "slot": i + 1,
                        "open": v.open[i],
                    });
                    if let Some(m) = &v.slots[i]
                        && let Some(map) = so.as_object_mut()
                    {
                        map.insert("name".into(), serde_json::json!(m.display_name));
                        map.insert("code".into(), serde_json::json!(m.connect_code));
                        map.insert("controller".into(), serde_json::json!(m.controller));
                        let ep = if m.host.is_empty() {
                            String::new()
                        } else {
                            format!("{}:{}", m.host, m.port)
                        };
                        let ep6 = if m.host6.is_empty() {
                            String::new()
                        } else {
                            format!("[{}]:{}", m.host6, m.port6)
                        };
                        let lan = if m.lan_host.is_empty() {
                            String::new()
                        } else {
                            format!("{}:{}", m.lan_host, m.lan_port)
                        };
                        map.insert("endpoint".into(), serde_json::json!(ep));
                        map.insert("endpoint6".into(), serde_json::json!(ep6));
                        map.insert("lan".into(), serde_json::json!(lan));
                    }
                    so
                })
                .collect();
            if let Some(map) = out.as_object_mut() {
                map.insert(
                    "room".into(),
                    serde_json::json!({
                        "code": v.code,
                        "public": v.is_public,
                        "build": v.build_hash,
                        "build_name": v.build_name,
                        "host": v.host,
                        "you": v.you,
                        "slots": slots,
                    }),
                );
            }
        }
        out
    }

    pub fn shutdown(&mut self) {
        self.running.store(false, Ordering::Release);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
        if self.enet_inited {
            unsafe { enet::enet_deinitialize() };
            self.enet_inited = false;
        }
    }
}

impl Drop for BrawlOnlineBridge {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Deterministic 64-char lowercase SHA-256 content build hash for BrawlOnline room matching.
pub fn compute_content_build_hash(
    rom_sha256: &[u8; 32],
    rdram_size: u32,
    overclock: bool,
) -> String {
    let mut rom_hex = String::with_capacity(64);
    for b in rom_sha256 {
        use std::fmt::Write;
        let _ = write!(&mut rom_hex, "{b:02x}");
    }
    let material = format!(
        "greedent64-n64-v1:{rom_hex}:rdram={rdram_size}:oc={}",
        u8::from(overclock)
    );
    let digest = Sha256::digest(material.as_bytes());
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn write_file_atomic(target: &std::path::Path, content: &str) {
    if let Some(parent) = target.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut tmp = target.as_os_str().to_os_string();
    tmp.push(".tmp");
    let tmp_path = PathBuf::from(tmp);
    if std::fs::write(&tmp_path, content).is_ok() && std::fs::rename(&tmp_path, target).is_err() {
        let _ = std::fs::remove_file(target);
        let _ = std::fs::rename(&tmp_path, target);
    }
}

fn iso_utc_now() -> String {
    let now = time::OffsetDateTime::now_utc();
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        now.year(),
        u8::from(now.month()),
        now.day(),
        now.hour(),
        now.minute(),
        now.second()
    )
}

fn parse_endpoint(
    o: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<(String, u16)> {
    let ep = o.get(key)?.as_object()?;
    let h = ep.get("host")?.as_str()?;
    let p = ep.get("port")?.as_u64()?;
    if h.is_empty() || p == 0 || p > 65535 {
        return None;
    }
    Some((h.chars().take(64).collect(), p as u16))
}

fn parse_mods_state(o: &serde_json::Map<String, serde_json::Value>) -> Option<RoomView> {
    let code = o
        .get("code")?
        .as_str()?
        .chars()
        .take(16)
        .collect::<String>();
    let is_public = o.get("public").and_then(|x| x.as_bool()).unwrap_or(false);
    let build = o.get("build").and_then(|x| x.as_object());
    let build_hash = build
        .and_then(|b| b.get("hash"))
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .chars()
        .take(BUILD_HASH_LEN)
        .collect();
    let build_name = build
        .and_then(|b| b.get("name"))
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .chars()
        .take(64)
        .collect();
    let host = o.get("host")?.as_i64()? as i32;
    let you = o.get("you")?.as_i64()? as i32;
    let token = o
        .get("token")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .chars()
        .take(128)
        .collect();
    if code.is_empty() || !(1..=4).contains(&you) || !(1..=4).contains(&host) {
        return None;
    }
    let slots_arr = o.get("slots")?.as_array()?;
    let mut open = [false; 4];
    let mut slots: [Option<RoomMember>; 4] = Default::default();
    for entry in slots_arr {
        let Some(so) = entry.as_object() else {
            continue;
        };
        let slot = so.get("slot").and_then(|x| x.as_i64()).unwrap_or(0) as i32;
        if !(1..=4).contains(&slot) {
            continue;
        }
        let idx = (slot - 1) as usize;
        open[idx] = so.get("open").and_then(|x| x.as_bool()).unwrap_or(false);
        let Some(po) = so.get("player").and_then(|x| x.as_object()) else {
            continue;
        };
        let mut m = RoomMember {
            slot: idx,
            display_name: po
                .get("displayName")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .chars()
                .take(64)
                .collect(),
            connect_code: po
                .get("connectCode")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .chars()
                .take(16)
                .collect(),
            controller: po
                .get("controller")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .chars()
                .take(16)
                .collect(),
            ..Default::default()
        };
        if let Some((h, p)) = parse_endpoint(po, "endpoint") {
            m.host = h;
            m.port = p;
        }
        if let Some((h, p)) = parse_endpoint(po, "lan") {
            m.lan_host = h;
            m.lan_port = p;
        }
        if let Some((h, p)) = parse_endpoint(po, "endpoint6") {
            m.host6 = h;
            m.port6 = p;
        }
        slots[idx] = Some(m);
    }
    slots[(you - 1) as usize].as_ref()?;
    Some(RoomView {
        code,
        is_public,
        build_hash,
        build_name,
        host,
        you,
        token,
        open,
        slots,
    })
}

fn build_room_json_for_file(v: &RoomView) -> serde_json::Value {
    let slots: Vec<serde_json::Value> = (0..4)
        .map(|i| {
            let mut so = serde_json::json!({
                "slot": i + 1,
                "open": v.open[i],
            });
            if let Some(m) = &v.slots[i]
                && let Some(map) = so.as_object_mut()
            {
                map.insert(
                    "player".into(),
                    serde_json::json!({
                        "displayName": m.display_name,
                        "connectCode": m.connect_code,
                        "controller": m.controller,
                        "connected": !m.host.is_empty(),
                    }),
                );
            }
            so
        })
        .collect();
    serde_json::json!({
        "code": v.code,
        "public": v.is_public,
        "build": {
            "hash": v.build_hash,
            "name": v.build_name,
        },
        "host": v.host,
        "you": v.you,
        "slots": slots,
    })
}

fn poll_user_json(state: &Arc<Mutex<BridgeState>>) {
    let (path, prev_mtime, was_logged_in) = {
        let g = state.lock().unwrap();
        (
            g.online_dir.join("user.json"),
            g.user_mtime,
            g.user.logged_in,
        )
    };
    let Ok(meta) = std::fs::metadata(&path) else {
        return;
    };
    if meta.len() > 65536 {
        return;
    }
    let mtime = meta.modified().ok();
    if was_logged_in && mtime.is_some() && mtime == prev_mtime {
        return;
    }
    let Ok(content) = std::fs::read_to_string(&path) else {
        return;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&content) else {
        return;
    };
    let Some(o) = v.as_object() else {
        return;
    };
    let uid = o
        .get("uid")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .chars()
        .take(128)
        .collect::<String>();
    let play_key = o
        .get("playKey")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .chars()
        .take(256)
        .collect::<String>();
    if uid.is_empty() || play_key.is_empty() {
        return;
    }
    let info = UserInfo {
        logged_in: true,
        uid,
        play_key,
        display_name: o
            .get("displayName")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .chars()
            .take(64)
            .collect(),
        connect_code: o
            .get("connectCode")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .chars()
            .take(32)
            .collect(),
        latest_version: o
            .get("latestVersion")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .chars()
            .take(32)
            .collect(),
    };
    let mut g = state.lock().unwrap();
    let changed = g.user.uid != info.uid || g.user.connect_code != info.connect_code;
    g.user = info;
    g.user_mtime = mtime;
    if changed {
        let msg = format!(
            "Logged in as {} ({})",
            g.user.display_name, g.user.connect_code
        );
        g.push_log(msg);
    }
}

fn handle_mods_request_inner(
    state: &Arc<Mutex<BridgeState>>,
    args: &serde_json::Map<String, serde_json::Value>,
) -> Result<(), String> {
    let op = args.get("op").and_then(|x| x.as_str()).unwrap_or("");
    match op {
        "leave" => {
            let mut g = state.lock().unwrap();
            if g.leaving || g.view.is_none() {
                g.done = true;
                g.leaving = true;
                g.quit_after_write = true;
                g.events.push_back(BridgeEvent::RoomLeft);
            } else {
                g.leaving = true;
                g.leave_at = Some(Instant::now());
                g.outbox
                    .push_back(serde_json::json!({"type": "mods-leave"}).to_string());
            }
            Ok(())
        }
        "kick" | "slot" => {
            let slot = args.get("slot").and_then(|x| x.as_u64()).unwrap_or(0);
            if !(1..=4).contains(&slot) {
                return Err("slot must be 1 to 4".to_string());
            }
            let msg = if op == "kick" {
                serde_json::json!({"type": "mods-kick", "slot": slot})
            } else {
                let open = args.get("open").and_then(|x| x.as_bool()).unwrap_or(true);
                serde_json::json!({"type": "mods-slot", "slot": slot, "open": open})
            };
            let mut g = state.lock().unwrap();
            if g.view.is_none() {
                return Err("not in a room".to_string());
            }
            g.outbox.push_back(msg.to_string());
            Ok(())
        }
        "public" => {
            let is_pub = args.get("public").and_then(|x| x.as_bool()).unwrap_or(true);
            let mut g = state.lock().unwrap();
            if g.view.is_none() {
                return Err("not in a room".to_string());
            }
            g.outbox.push_back(
                serde_json::json!({"type": "mods-public", "public": is_pub}).to_string(),
            );
            Ok(())
        }
        "controller" => {
            let ctrl = args
                .get("controller")
                .and_then(|x| x.as_str())
                .unwrap_or("n64");
            let mut g = state.lock().unwrap();
            let ctrl_s: String = ctrl.chars().take(16).collect();
            g.cfg.controller = ctrl_s.clone();
            if g.view.is_some() {
                g.outbox.push_back(
                    serde_json::json!({"type": "mods-controller", "controller": ctrl_s})
                        .to_string(),
                );
            }
            Ok(())
        }
        "configure" => Ok(()),
        _ => Err("op must be leave, kick, slot, public, controller or configure".to_string()),
    }
}

fn poll_launcher_files(state: &Arc<Mutex<BridgeState>>, quit_requested: &AtomicBool) {
    let dir = state.lock().unwrap().online_dir.clone();

    // 1. Live input-delay handoff (<OnlineDir>/input-delay.json)
    let delay_path = dir.join("input-delay.json");
    if let Ok(meta) = std::fs::metadata(&delay_path) {
        let text = if meta.len() <= MAX_REQ_FILE_BYTES as u64 {
            std::fs::read_to_string(&delay_path).ok()
        } else {
            None
        };
        let _ = std::fs::remove_file(&delay_path);
        if let Some(txt) = text
            && let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt)
            && let Some(o) = v.as_object()
        {
            let id = o.get("id").and_then(|x| x.as_str()).unwrap_or("");
            if let Some(delay) = o.get("delay").and_then(|x| x.as_u64())
                && delay <= 9
            {
                let mut g = state.lock().unwrap();
                if id.is_empty() || id != g.last_delay_req_id {
                    g.last_delay_req_id = id.chars().take(100).collect();
                    g.cfg.delay = delay as u8;
                    g.push_log(format!("Launcher set input delay to {delay}f"));
                    g.events
                        .push_back(BridgeEvent::InputDelayChanged(delay as u8));
                }
            }
        }
    }

    let active = state.lock().unwrap().cfg.active;
    if !active {
        return;
    }

    // 2. Room commands (<OnlineDir>/mods-request.json)
    let req_path = dir.join("mods-request.json");
    if let Ok(meta) = std::fs::metadata(&req_path) {
        let text = if meta.len() <= MAX_REQ_FILE_BYTES as u64 {
            std::fs::read_to_string(&req_path).ok()
        } else {
            None
        };
        let _ = std::fs::remove_file(&req_path);
        let answer = if let Some(txt) = text
            && let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt)
            && let Some(o) = v.as_object()
        {
            let id = o
                .get("id")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .chars()
                .take(100)
                .collect::<String>();
            let ver = o.get("version").and_then(|x| x.as_u64()).unwrap_or(0);
            if ver != 1 || id.is_empty() {
                serde_json::json!({"id": id, "result": "failed", "error": "not version 1 with an id"})
            } else {
                match handle_mods_request_inner(state, o) {
                    Ok(()) => serde_json::json!({"id": id, "result": "ok"}),
                    Err(e) => serde_json::json!({"id": id, "result": "failed", "error": e}),
                }
            }
        } else {
            serde_json::json!({"result": "failed", "error": "not a JSON object"})
        };
        state.lock().unwrap().last_request = answer;
    }

    // 3. Leave timeout guard
    {
        let mut g = state.lock().unwrap();
        if g.leaving
            && !g.done
            && g.leave_at
                .is_some_and(|t| t.elapsed() > Duration::from_secs(3))
        {
            g.push_log("No answer to mods-leave; closing room cleanly".to_string());
            g.view = None;
            g.room_code.clear();
            g.done = true;
            g.quit_after_write = true;
            g.events.push_back(BridgeEvent::RoomLeft);
        }
    }

    // 4. Write <OnlineDir>/mods-room.json on change or every 5s heartbeat
    let to_write = {
        let mut g = state.lock().unwrap();
        let mut out = serde_json::json!({
            "version": 1,
            "kind": if g.cfg.is_host { "host" } else { "join" },
            "state": if g.done { "left" } else if g.view.is_some() { "in" } else { "joining" },
            "error": g.error,
            "room": g.view.as_ref().map(build_room_json_for_file),
            "session": g.session_json,
            "input": {
                "controller": g.cfg.controller,
                "index": 1,
                "device": "N64 Controller",
                "plugged": true,
                "real": true,
            },
            "lastRequest": g.last_request,
            "pid": std::process::id(),
        });

        let mut keyed = out.clone();
        if let Some(s) = keyed.get_mut("session").and_then(|x| x.as_object_mut()) {
            s.remove("frame");
        }
        let key = keyed.to_string();
        let due = g
            .last_written_at
            .is_none_or(|t| t.elapsed() >= Duration::from_secs(5));
        if key != g.last_written_key || due {
            g.last_written_key = key;
            g.last_written_at = Some(Instant::now());
            if let Some(map) = out.as_object_mut() {
                map.insert("updatedAt".into(), serde_json::json!(iso_utc_now()));
            }
            Some(serde_json::to_string_pretty(&out).unwrap_or_default())
        } else {
            if std::mem::take(&mut g.quit_after_write) {
                quit_requested.store(true, Ordering::Release);
            }
            None
        }
    };

    if let Some(content) = to_write {
        write_file_atomic(&dir.join("mods-room.json"), &content);
        let mut g = state.lock().unwrap();
        if std::mem::take(&mut g.quit_after_write) {
            quit_requested.store(true, Ordering::Release);
        }
    }
}

fn handle_server_json(state: &Arc<Mutex<BridgeState>>, text: &str) {
    if text.len() > MAX_MSG_BYTES {
        return;
    }
    let Ok(v) = serde_json::from_str::<serde_json::Value>(text) else {
        return;
    };
    let Some(o) = v.as_object() else {
        return;
    };
    let msg_type = o.get("type").and_then(|x| x.as_str()).unwrap_or("");
    match msg_type {
        "hello-resp" => {
            let mut g = state.lock().unwrap();
            g.conn = ConnState::Online;
            g.conn_error.clear();
            g.hellos += 1;
            g.push_log("Connected to BrawlOnline mm server (hello-resp)".to_string());
        }
        "error" => {
            let err = o
                .get("error")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .chars()
                .take(200)
                .collect::<String>();
            let mut g = state.lock().unwrap();
            g.conn_error = err.clone();
            g.push_log(format!("Server error: {err}"));
            if err == "Signed in from another game." || err == "This account is banned." {
                g.conn_hold = true;
                g.error = err;
                g.view = None;
                g.room_code.clear();
                g.done = true;
                g.quit_after_write = !g.ever_in;
                g.events.push_back(BridgeEvent::RoomLeft);
            }
        }
        "mods-state" => {
            let Some(view) = parse_mods_state(o) else {
                state
                    .lock()
                    .unwrap()
                    .push_log("Received malformed mods-state".to_string());
                return;
            };
            let mut members = Vec::new();
            let mut probed = false;
            for (i, slot) in view.slots.iter().enumerate() {
                if let Some(m) = slot {
                    members.push(m.clone());
                    if i == (view.you - 1) as usize {
                        probed = !m.host.is_empty();
                    }
                }
            }
            let mut g = state.lock().unwrap();
            let changed = g
                .view
                .as_ref()
                .is_none_or(|prev| prev.code != view.code || prev.you != view.you);
            if changed {
                g.push_log(format!(
                    "In room {} (slot {}, host slot {}, members={})",
                    view.code,
                    view.you,
                    view.host,
                    members.len()
                ));
            }
            let local_slot = (view.you - 1) as usize;
            let token = view.token.clone();
            let mm_host = g.mm_host.clone();
            let mm_port = g.mm_port;
            g.room_code = view.code.clone();
            g.room_slot = view.you;
            g.view = Some(view);
            g.ever_in = true;
            g.error.clear();
            g.states += 1;
            g.events.push_back(BridgeEvent::RoomMembersUpdated {
                local_slot,
                members,
                mm_host,
                mm_port,
                token,
                probed,
            });
        }
        "mods-left" => {
            let mut g = state.lock().unwrap();
            let msg = if g.leaving {
                "Left the room"
            } else {
                "Removed from the room"
            };
            g.push_log(msg.to_string());
            if !g.leaving {
                let why = o
                    .get("reason")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .chars()
                    .take(200)
                    .collect::<String>();
                g.error = if why.is_empty() {
                    "You were removed from the room.".to_string()
                } else {
                    why
                };
            }
            g.view = None;
            g.room_code.clear();
            g.done = true;
            g.quit_after_write = true;
            g.events.push_back(BridgeEvent::RoomLeft);
        }
        "mods-error" => {
            let op = o.get("op").and_then(|x| x.as_str()).unwrap_or("");
            let why = o
                .get("error")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .chars()
                .take(200)
                .collect::<String>();
            let mut g = state.lock().unwrap();
            g.push_log(format!("mods-error ({op}): {why}"));
            g.error = why;
            if (op == "mods-create" || op == "mods-join") && g.view.is_none() {
                g.done = true;
                if !g.ever_in {
                    g.quit_after_write = true;
                    g.events.push_back(BridgeEvent::RoomLeft);
                }
            }
        }
        _ => {}
    }
}

fn worker_main(
    state: Arc<Mutex<BridgeState>>,
    running: Arc<AtomicBool>,
    quit_requested: Arc<AtomicBool>,
) {
    let mut host: *mut enet::ENetHost = std::ptr::null_mut();
    let mut peer: *mut enet::ENetPeer = std::ptr::null_mut();
    let mut state_since = Instant::now();
    let mut next_connect_at = Instant::now();
    let mut last_user_poll = Instant::now() - Duration::from_secs(10);
    let mut last_file_poll = Instant::now() - Duration::from_secs(10);
    let mut backoff_sec = 1u64;

    let close_conn =
        |host: &mut *mut enet::ENetHost, peer: &mut *mut enet::ENetPeer, polite: bool| {
            unsafe {
                if !(*peer).is_null() {
                    if polite {
                        enet::enet_peer_disconnect(*peer, 0);
                        if !(*host).is_null() {
                            enet::enet_host_flush(*host);
                        }
                    } else {
                        enet::enet_peer_reset(*peer);
                    }
                    *peer = std::ptr::null_mut();
                }
                if !(*host).is_null() {
                    enet::enet_host_destroy(*host);
                    *host = std::ptr::null_mut();
                }
            }
            state.lock().unwrap().conn = ConnState::Down;
        };

    let send_reliable = |host: *mut enet::ENetHost, peer: *mut enet::ENetPeer, msg: &str| {
        if host.is_null() || peer.is_null() {
            return;
        }
        unsafe {
            let pkt = enet::enet_packet_create(
                msg.as_ptr() as *const c_void,
                msg.len(),
                enet::ENET_PACKET_FLAG_RELIABLE,
            );
            if !pkt.is_null() {
                enet::enet_peer_send(peer, 0, pkt);
                state.lock().unwrap().sent += 1;
            }
        }
    };

    while running.load(Ordering::Acquire) {
        let now = Instant::now();
        if now.duration_since(last_user_poll) >= Duration::from_millis(500) {
            last_user_poll = now;
            poll_user_json(&state);
        }
        if now.duration_since(last_file_poll) >= Duration::from_millis(250) {
            last_file_poll = now;
            poll_launcher_files(&state, &quit_requested);
        }

        let (want_online, user_copy, mm_host, mm_port) = {
            let g = state.lock().unwrap();
            (
                g.cfg.active && !g.conn_hold && !g.done && g.user.logged_in,
                g.user.clone(),
                g.mm_host.clone(),
                g.mm_port,
            )
        };

        if want_online && host.is_null() && now >= next_connect_at {
            unsafe {
                host = enet::enet_host_create(std::ptr::null(), 1, MM_CHANNELS, 0, 0);
                if !host.is_null() {
                    let mut addr = enet::ENetAddress {
                        host: 0,
                        port: mm_port,
                    };
                    let c_host = CString::new(mm_host.as_str()).unwrap_or_default();
                    if enet::enet_address_set_host(&mut addr, c_host.as_ptr()) == 0 {
                        peer = enet::enet_host_connect(host, &addr, MM_CHANNELS, 0);
                        if !peer.is_null() {
                            state_since = now;
                            let mut g = state.lock().unwrap();
                            g.conn = ConnState::Connecting;
                            g.connects += 1;
                            g.push_log(format!("Connecting to mm {mm_host}:{mm_port}"));
                        } else {
                            close_conn(&mut host, &mut peer, false);
                            next_connect_at = now + Duration::from_secs(backoff_sec);
                            backoff_sec = (backoff_sec * 2).min(30);
                        }
                    } else {
                        {
                            let mut g = state.lock().unwrap();
                            g.conn_error = format!("Could not resolve mm host '{mm_host}'");
                            let msg = g.conn_error.clone();
                            g.push_log(msg);
                        }
                        close_conn(&mut host, &mut peer, false);
                        next_connect_at = now + Duration::from_secs(backoff_sec);
                        backoff_sec = (backoff_sec * 2).min(30);
                    }
                }
            }
        }

        if !host.is_null() {
            unsafe {
                let mut ev = std::mem::zeroed::<enet::ENetEvent>();
                while enet::enet_host_service(host, &mut ev, 10) > 0 {
                    match ev.type_ {
                        enet::ENET_EVENT_TYPE_CONNECT => {
                            let hello = serde_json::json!({
                                "type": "hello",
                                "user": {
                                    "uid": user_copy.uid,
                                    "playKey": user_copy.play_key,
                                },
                                "appVersion": APP_VERSION,
                                "platform": APP_PLATFORM,
                                "gameAlive": true,
                            })
                            .to_string();
                            send_reliable(host, peer, &hello);
                            state_since = Instant::now();
                            state.lock().unwrap().conn = ConnState::Hello;
                        }
                        enet::ENET_EVENT_TYPE_RECEIVE => {
                            if !ev.packet.is_null() {
                                let slice = std::slice::from_raw_parts(
                                    (*ev.packet).data,
                                    (*ev.packet).dataLength,
                                );
                                let text = String::from_utf8_lossy(slice).into_owned();
                                enet::enet_packet_destroy(ev.packet);
                                state.lock().unwrap().received += 1;
                                handle_server_json(&state, &text);
                            }
                        }
                        enet::ENET_EVENT_TYPE_DISCONNECT => {
                            {
                                let mut g = state.lock().unwrap();
                                g.drops += 1;
                                g.push_log("Disconnected from mm server".to_string());
                            }
                            peer = std::ptr::null_mut();
                            close_conn(&mut host, &mut peer, false);
                            next_connect_at = Instant::now() + Duration::from_secs(backoff_sec);
                            backoff_sec = (backoff_sec * 2).min(30);
                            break;
                        }
                        _ => {}
                    }
                }
            }

            if !host.is_null() {
                let (cur_conn, cur_conn_id) = {
                    let g = state.lock().unwrap();
                    (g.conn, g.connects)
                };
                if (cur_conn == ConnState::Connecting
                    && state_since.elapsed() > Duration::from_secs(5))
                    || (cur_conn == ConnState::Hello
                        && state_since.elapsed() > Duration::from_secs(5))
                {
                    {
                        let mut g = state.lock().unwrap();
                        g.conn_error = if cur_conn == ConnState::Connecting {
                            "Can't reach the server.".to_string()
                        } else {
                            "Server hello timed out.".to_string()
                        };
                        let msg = g.conn_error.clone();
                        g.push_log(msg);
                    }
                    close_conn(&mut host, &mut peer, false);
                    next_connect_at = Instant::now() + Duration::from_secs(backoff_sec);
                    backoff_sec = (backoff_sec * 2).min(30);
                } else if cur_conn == ConnState::Online {
                    backoff_sec = 1;
                    let to_send: Vec<String> = {
                        let mut g = state.lock().unwrap();
                        let mut msgs = Vec::new();
                        if g.cfg.active && !g.done {
                            if g.sent_on_conn != cur_conn_id {
                                g.sent_on_conn = cur_conn_id;
                                g.outbox.clear();
                                g.view = None;
                                if !g.room_code.is_empty() {
                                    let mut m = serde_json::json!({
                                        "type": "mods-join",
                                        "code": g.room_code,
                                        "build": {"hash": g.cfg.build_hash},
                                        "controller": g.cfg.controller,
                                    });
                                    if g.room_slot > 0
                                        && let Some(map) = m.as_object_mut()
                                    {
                                        map.insert("slot".into(), serde_json::json!(g.room_slot));
                                    }
                                    msgs.push(m.to_string());
                                } else if g.cfg.is_host {
                                    msgs.push(
                                        serde_json::json!({
                                            "type": "mods-create",
                                            "build": {
                                                "hash": g.cfg.build_hash,
                                                "name": g.cfg.build_name,
                                            },
                                            "public": g.cfg.is_public,
                                            "controller": g.cfg.controller,
                                        })
                                        .to_string(),
                                    );
                                } else {
                                    msgs.push(
                                        serde_json::json!({
                                            "type": "mods-join",
                                            "code": g.cfg.join_code,
                                            "build": {"hash": g.cfg.build_hash},
                                            "controller": g.cfg.controller,
                                        })
                                        .to_string(),
                                    );
                                }
                            }
                            while let Some(m) = g.outbox.pop_front() {
                                msgs.push(m);
                            }
                        }
                        msgs
                    };
                    for m in &to_send {
                        send_reliable(host, peer, m);
                    }
                    if !to_send.is_empty() {
                        unsafe { enet::enet_host_flush(host) };
                    }
                }
            }
        } else {
            thread::sleep(Duration::from_millis(20));
        }
    }

    if !host.is_null() && !peer.is_null() {
        let send_leave = {
            let g = state.lock().unwrap();
            g.cfg.active && g.view.is_some() && !g.done
        };
        if send_leave {
            send_reliable(host, peer, r#"{"type":"mods-leave"}"#);
            unsafe {
                enet::enet_host_flush(host);
                let mut ev = std::mem::zeroed::<enet::ENetEvent>();
                enet::enet_host_service(host, &mut ev, 100);
            }
        }
        close_conn(&mut host, &mut peer, true);
    }

    {
        let mut g = state.lock().unwrap();
        if g.cfg.active {
            g.done = true;
            g.view = None;
            g.last_written_key.clear();
        }
    }
    poll_launcher_files(&state, &quit_requested);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mods_room_config_and_build_hash() {
        let hash = compute_content_build_hash(&[0xAB; 32], 0x80_0000, false);
        assert_eq!(hash.len(), 64);
        assert!(hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));

        let raw = format!(
            r#"{{"host":true,"build":{{"hash":"{hash}","name":"Smash Remix 2.0.1"}},"public":true,"controller":"n64","delay":2}}"#
        );
        let cfg = ModsRoomConfig::from_json_str(&raw, None).unwrap();
        assert!(cfg.active && cfg.is_host && cfg.is_public);
        assert_eq!(cfg.delay, 2);
        assert_eq!(cfg.build_hash, hash);

        assert!(
            ModsRoomConfig::from_json_str(
                r#"{"host":true,"join":"ABCD","build":{"hash":"bad"}}"#,
                None
            )
            .is_err()
        );
    }
}
