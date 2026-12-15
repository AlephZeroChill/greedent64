//! BrawlOnline v1 JSON-over-TCP automation harness (`--harness-port` / `PPR_HARNESS_PORT`).
//!
//! Newline-delimited JSON on `127.0.0.1:<port>`:
//! - Request: `{"id": 1, "cmd": "<name>", "args": { ... }}\n`
//! - Reply:   `{"id": 1, "ok": true, "result": { ... }}\n`
//!
//! Supports `ping`, `status`, `wait_frame`, `pause`, `resume`, `frame_advance`, `read_u32`,
//! `hash_mem`, `pad_set`, `pad_clear`, `pad_script`, `pad_script_status`, `online_status`,
//! `mods_status`, `mods_request`, `netplay_host`, `netplay_join`, `netplay_start`,
//! `netplay_status`, `machine_status`, `netplay_leave`, `rollback_timings`, `log_mark`,
//! `stop_game`, and `quit`.

use crate::ui;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[derive(Copy, Clone, Default)]
pub struct ScriptStep {
    pub port: usize,
    pub start_frame: f64,
    pub end_frame: f64,
    pub input: ui::input::InputData,
}

#[derive(Clone, Debug)]
pub enum EmuCommand {
    ReadU32 {
        addr: u32,
    },
    HashMem {
        addr: u32,
        len: u32,
    },
    ModsRequest {
        args: serde_json::Map<String, serde_json::Value>,
    },
    NetplayHost {
        port: u16,
        peer_host: String,
        peer_port: u16,
        delay: u8,
        start_frame: u64,
    },
    NetplayJoin {
        port: u16,
        host: String,
        peer_port: u16,
        slot: usize,
        delay: u8,
        start_frame: u64,
    },
    NetplayStart,
    NetplayLeave,
}

pub struct PendingEmuCmd {
    pub cmd: EmuCommand,
    pub reply_tx: mpsc::Sender<Result<serde_json::Value, String>>,
}

#[derive(Default)]
pub struct HarnessSnapshots {
    pub game_crc: String,
    pub build_hash: String,
    pub boot_frame: u64,
    pub sim_frame: i32,
    pub ram_hash: u64,
    pub core_hash: u64,
    pub audio_muted: bool,
    pub rollback_active: bool,
    pub netplay_status: serde_json::Value,
    pub online_status: serde_json::Value,
    pub mods_status: serde_json::Value,
    pub rollback_timings: serde_json::Value,
}

pub struct HarnessShared {
    pub snapshots: HarnessSnapshots,
    pub paused: bool,
    pub frame_advance_remaining: u64,
    pub pad_overrides: [Option<ui::input::InputData>; 4],
    pub pad_script: Vec<ScriptStep>,
    pub pending_cmds: VecDeque<PendingEmuCmd>,
}

pub struct RollbackHarness {
    shared: Arc<Mutex<HarnessShared>>,
    frame_cv: Arc<Condvar>,
    running: Arc<AtomicBool>,
    quit_requested: Arc<AtomicBool>,
    boot_frame_atomic: Arc<AtomicU64>,
    server_thread: Option<JoinHandle<()>>,
}

impl RollbackHarness {
    pub fn start(port: u16) -> Result<Self, String> {
        let listener = TcpListener::bind(("127.0.0.1", port))
            .map_err(|e| format!("harness bind failed on 127.0.0.1:{port}: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("harness set_nonblocking failed: {e}"))?;

        eprintln!("[RollbackHarness] Listening on 127.0.0.1:{port} (BrawlOnline v1 JSON protocol)");

        let shared = Arc::new(Mutex::new(HarnessShared {
            snapshots: HarnessSnapshots::default(),
            paused: false,
            frame_advance_remaining: 0,
            pad_overrides: [None; 4],
            pad_script: Vec::new(),
            pending_cmds: VecDeque::new(),
        }));
        let frame_cv = Arc::new(Condvar::new());
        let running = Arc::new(AtomicBool::new(true));
        let quit_requested = Arc::new(AtomicBool::new(false));
        let boot_frame_atomic = Arc::new(AtomicU64::new(0));

        let sh_c = Arc::clone(&shared);
        let cv_c = Arc::clone(&frame_cv);
        let run_c = Arc::clone(&running);
        let quit_c = Arc::clone(&quit_requested);
        let bf_c = Arc::clone(&boot_frame_atomic);

        let server_thread = thread::Builder::new()
            .name("greedent64-harness".to_string())
            .spawn(move || server_loop(listener, sh_c, cv_c, run_c, quit_c, bf_c))
            .map_err(|e| format!("failed to spawn harness thread: {e}"))?;

        Ok(Self {
            shared,
            frame_cv,
            running,
            quit_requested,
            boot_frame_atomic,
            server_thread: Some(server_thread),
        })
    }

    pub fn update_snapshots(&self, snap: HarnessSnapshots) {
        self.boot_frame_atomic
            .store(snap.boot_frame, Ordering::Release);
        {
            let mut g = self.shared.lock().unwrap();
            g.snapshots = snap;
        }
        self.frame_cv.notify_all();
    }

    pub fn drain_commands(&self) -> Vec<PendingEmuCmd> {
        let mut g = self.shared.lock().unwrap();
        g.pending_cmds.drain(..).collect()
    }

    pub fn should_wait_paused(&self) -> bool {
        let mut g = self.shared.lock().unwrap();
        if !g.paused {
            return false;
        }
        if g.frame_advance_remaining > 0 {
            g.frame_advance_remaining -= 1;
            return false;
        }
        true
    }

    pub fn take_quit_request(&self) -> bool {
        self.quit_requested.swap(false, Ordering::AcqRel)
    }

    /// Evaluate injected pad override or `pad_script` for `port` at `(frame_index + subframe_phase)`.
    pub fn try_get_injected_input(
        &self,
        port: usize,
        frame_index: u64,
        subframe_phase: f64,
    ) -> Option<ui::input::InputData> {
        if port >= 4 {
            return None;
        }
        let g = self.shared.lock().unwrap();
        let t = frame_index as f64 + subframe_phase;
        let mut combined_mask = 0u32;
        let mut stick_x: Option<i8> = None;
        let mut stick_y: Option<i8> = None;
        let mut hit_script = false;
        for st in &g.pad_script {
            if st.port == port && t >= st.start_frame && t <= st.end_frame {
                hit_script = true;
                combined_mask |= st.input.data & 0xFFFF;
                let sx = ((st.input.data >> 16) & 0xFF) as i8;
                let sy = ((st.input.data >> 24) & 0xFF) as i8;
                if sx != 0 {
                    stick_x = Some(sx);
                }
                if sy != 0 {
                    stick_y = Some(sy);
                }
            }
        }
        if hit_script {
            let sx = stick_x.unwrap_or(0) as u8 as u32;
            let sy = stick_y.unwrap_or(0) as u8 as u32;
            return Some(ui::input::InputData {
                data: combined_mask | (sx << 16) | (sy << 24),
                pak_change_pressed: false,
            });
        }
        g.pad_overrides[port]
    }

    pub fn shutdown(&mut self) {
        self.running.store(false, Ordering::Release);
        self.frame_cv.notify_all();
        if let Some(t) = self.server_thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for RollbackHarness {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Parse N64 button names/array/mask into `ui::input::InputData::data` lower 16 bits.
fn parse_button_spec(v: Option<&serde_json::Value>) -> u32 {
    let Some(v) = v else {
        return 0;
    };
    if let Some(n) = v.as_u64() {
        return (n as u32) & 0x3FFF;
    }
    let map_name = |tok: &str| -> u32 {
        match tok.trim().to_ascii_uppercase().as_str() {
            "RIGHT" | "DPAD_RIGHT" | "D_RIGHT" => 1 << ui::input_profile::R_DPAD,
            "LEFT" | "DPAD_LEFT" | "D_LEFT" => 1 << ui::input_profile::L_DPAD,
            "DOWN" | "DPAD_DOWN" | "D_DOWN" => 1 << ui::input_profile::D_DPAD,
            "UP" | "DPAD_UP" | "D_UP" => 1 << ui::input_profile::U_DPAD,
            "START" | "PLUS" => 1 << ui::input_profile::START_BUTTON,
            "Z" | "ZL" => 1 << ui::input_profile::Z_TRIG,
            "B" => 1 << ui::input_profile::B_BUTTON,
            "A" => 1 << ui::input_profile::A_BUTTON,
            "C_RIGHT" | "CRIGHT" => 1 << ui::input_profile::R_CBUTTON,
            "C_LEFT" | "CLEFT" => 1 << ui::input_profile::L_CBUTTON,
            "C_DOWN" | "CDOWN" | "Y" => 1 << ui::input_profile::D_CBUTTON,
            "C_UP" | "CUP" | "X" => 1 << ui::input_profile::U_CBUTTON,
            "R" | "ZR" => 1 << ui::input_profile::R_TRIG,
            "L" => 1 << ui::input_profile::L_TRIG,
            _ => 0,
        }
    };
    let mut mask = 0u32;
    if let Some(s) = v.as_str() {
        for tok in s.split(',') {
            mask |= map_name(tok);
        }
    } else if let Some(arr) = v.as_array() {
        for item in arr {
            if let Some(s) = item.as_str() {
                mask |= map_name(s);
            }
        }
    }
    mask
}

fn parse_pad_object(o: &serde_json::Map<String, serde_json::Value>) -> ui::input::InputData {
    let btns = parse_button_spec(o.get("buttons"));
    let sx_f = o
        .get("stick_x")
        .and_then(|x| x.as_f64())
        .unwrap_or(0.0)
        .clamp(-1.0, 1.0);
    let sy_f = o
        .get("stick_y")
        .and_then(|x| x.as_f64())
        .unwrap_or(0.0)
        .clamp(-1.0, 1.0);
    let sx = (sx_f * 85.0).round().clamp(-85.0, 85.0) as i8;
    let sy = (sy_f * 85.0).round().clamp(-85.0, 85.0) as i8;
    ui::input::InputData {
        data: btns | ((sx as u8 as u32) << 16) | ((sy as u8 as u32) << 24),
        pak_change_pressed: false,
    }
}

fn parse_u64_arg(v: Option<&serde_json::Value>) -> Option<u64> {
    let v = v?;
    if let Some(n) = v.as_u64() {
        return Some(n);
    }
    if let Some(s) = v.as_str() {
        let s = s.trim();
        if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            return u64::from_str_radix(hex, 16).ok();
        }
        return s.parse::<u64>().ok();
    }
    None
}

fn server_loop(
    listener: TcpListener,
    shared: Arc<Mutex<HarnessShared>>,
    frame_cv: Arc<Condvar>,
    running: Arc<AtomicBool>,
    quit_requested: Arc<AtomicBool>,
    boot_frame_atomic: Arc<AtomicU64>,
) {
    while running.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((stream, _addr)) => {
                let _ = stream.set_nodelay(true);
                let _ = stream.set_nonblocking(false);
                handle_client(
                    stream,
                    &shared,
                    &frame_cv,
                    &running,
                    &quit_requested,
                    &boot_frame_atomic,
                );
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(20));
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(50));
            }
        }
    }
}

fn handle_client(
    mut stream: TcpStream,
    shared: &Arc<Mutex<HarnessShared>>,
    frame_cv: &Arc<Condvar>,
    running: &Arc<AtomicBool>,
    quit_requested: &Arc<AtomicBool>,
    boot_frame_atomic: &Arc<AtomicU64>,
) {
    let Ok(read_clone) = stream.try_clone() else {
        return;
    };
    let _ = read_clone.set_read_timeout(Some(Duration::from_millis(200)));
    let mut reader = BufReader::new(read_clone);
    let mut line = String::new();

    while running.load(Ordering::Acquire) {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let mut should_quit = false;
                let reply = match serde_json::from_str::<serde_json::Value>(trimmed) {
                    Ok(serde_json::Value::Object(req)) => {
                        let id = req.get("id").cloned().unwrap_or(serde_json::Value::Null);
                        let cmd = req.get("cmd").and_then(|x| x.as_str()).unwrap_or("");
                        let args = req
                            .get("args")
                            .and_then(|x| x.as_object())
                            .cloned()
                            .unwrap_or_default();
                        match dispatch_command(
                            cmd,
                            args,
                            shared,
                            frame_cv,
                            quit_requested,
                            boot_frame_atomic,
                            &mut should_quit,
                        ) {
                            Ok(result) => serde_json::json!({
                                "id": id,
                                "ok": true,
                                "result": result,
                            }),
                            Err(err) => serde_json::json!({
                                "id": id,
                                "ok": false,
                                "error": err,
                            }),
                        }
                    }
                    Ok(_) => serde_json::json!({
                        "id": null,
                        "ok": false,
                        "error": "request must be a JSON object",
                    }),
                    Err(e) => serde_json::json!({
                        "id": null,
                        "ok": false,
                        "error": format!("invalid JSON request: {e}"),
                    }),
                };
                let mut out = reply.to_string();
                out.push('\n');
                if stream.write_all(out.as_bytes()).is_err() || stream.flush().is_err() {
                    break;
                }
                if should_quit {
                    break;
                }
            }
            Err(ref e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(_) => break,
        }
    }
}

fn send_emu_cmd(
    shared: &Arc<Mutex<HarnessShared>>,
    cmd: EmuCommand,
    timeout_ms: u64,
) -> Result<serde_json::Value, String> {
    let (tx, rx) = mpsc::channel();
    {
        let mut g = shared.lock().unwrap();
        g.pending_cmds
            .push_back(PendingEmuCmd { cmd, reply_tx: tx });
    }
    rx.recv_timeout(Duration::from_millis(timeout_ms))
        .map_err(|_| "timed out waiting for emulator thread".to_string())?
}

fn wait_for_boot_frame(
    shared: &Arc<Mutex<HarnessShared>>,
    frame_cv: &Arc<Condvar>,
    boot_frame_atomic: &Arc<AtomicU64>,
    target: u64,
    timeout_ms: u64,
) -> bool {
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let mut g = shared.lock().unwrap();
    while boot_frame_atomic.load(Ordering::Acquire) < target {
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        let rem = (deadline - now).min(Duration::from_millis(50));
        let (guard, _) = frame_cv.wait_timeout(g, rem).unwrap();
        g = guard;
    }
    true
}

fn dispatch_command(
    cmd: &str,
    args: serde_json::Map<String, serde_json::Value>,
    shared: &Arc<Mutex<HarnessShared>>,
    frame_cv: &Arc<Condvar>,
    quit_requested: &Arc<AtomicBool>,
    boot_frame_atomic: &Arc<AtomicU64>,
    should_quit: &mut bool,
) -> Result<serde_json::Value, String> {
    match cmd {
        "ping" => Ok(serde_json::json!({
            "pong": true,
            "protocol_version": 1,
            "emulator": "greedent64",
        })),
        "status" => {
            let g = shared.lock().unwrap();
            let s = &g.snapshots;
            let state = if g.paused {
                "paused"
            } else if s.boot_frame > 0 {
                "running"
            } else {
                "booting"
            };
            Ok(serde_json::json!({
                "state": state,
                "game_id": s.game_crc,
                "build_hash": s.build_hash,
                "frame": s.boot_frame,
                "sim_frame": s.sim_frame,
                "ram_hash": format!("{:#018x}", s.ram_hash),
                "core_hash": format!("{:#018x}", s.core_hash),
                "paused": g.paused,
                "audio_muted": s.audio_muted,
                "rollback_active": s.rollback_active,
                "netplay": s.netplay_status,
                "mods_room": s.mods_status,
            }))
        }
        "wait_frame" => {
            let target = parse_u64_arg(args.get("frame"))
                .ok_or_else(|| "wait_frame requires integer 'frame'".to_string())?;
            let timeout_ms = args
                .get("timeout_ms")
                .and_then(|x| x.as_u64())
                .unwrap_or(30_000)
                .max(100);
            let reached =
                wait_for_boot_frame(shared, frame_cv, boot_frame_atomic, target, timeout_ms);
            let cur = boot_frame_atomic.load(Ordering::Acquire);
            if !reached {
                return Err(format!("timed out waiting for frame {target} (at {cur})"));
            }
            Ok(serde_json::json!({"frame": cur, "reached": true}))
        }
        "pause" => {
            let mut g = shared.lock().unwrap();
            g.paused = true;
            Ok(serde_json::json!({"paused": true, "frame": g.snapshots.boot_frame}))
        }
        "resume" => {
            let mut g = shared.lock().unwrap();
            g.paused = false;
            Ok(serde_json::json!({"paused": false, "frame": g.snapshots.boot_frame}))
        }
        "frame_advance" => {
            let n = args
                .get("frames")
                .and_then(|x| x.as_u64())
                .unwrap_or(1)
                .max(1);
            let target = boot_frame_atomic.load(Ordering::Acquire) + n;
            {
                let mut g = shared.lock().unwrap();
                g.paused = true;
                g.frame_advance_remaining += n;
            }
            wait_for_boot_frame(shared, frame_cv, boot_frame_atomic, target, 15_000);
            Ok(serde_json::json!({"frame": boot_frame_atomic.load(Ordering::Acquire)}))
        }
        "pad_set" => {
            let port = args
                .get("port")
                .and_then(|x| x.as_u64())
                .unwrap_or(0)
                .min(3) as usize;
            let input = parse_pad_object(&args);
            shared.lock().unwrap().pad_overrides[port] = Some(input);
            Ok(serde_json::json!({"port": port, "data": input.data}))
        }
        "pad_clear" => {
            let mut g = shared.lock().unwrap();
            if let Some(p) = args.get("port").and_then(|x| x.as_u64()) {
                g.pad_overrides[p.min(3) as usize] = None;
            } else {
                g.pad_overrides = [None; 4];
                g.pad_script.clear();
            }
            Ok(serde_json::json!({"cleared": true}))
        }
        "pad_script" => {
            let default_port = args
                .get("port")
                .and_then(|x| x.as_u64())
                .unwrap_or(0)
                .min(3) as usize;
            let steps_val = args
                .get("steps")
                .and_then(|x| x.as_array())
                .ok_or_else(|| "pad_script requires 'steps' array".to_string())?;
            let mut parsed = Vec::with_capacity(steps_val.len());
            for sv in steps_val {
                let Some(so) = sv.as_object() else {
                    continue;
                };
                let port = so
                    .get("port")
                    .and_then(|x| x.as_u64())
                    .unwrap_or(default_port as u64)
                    .min(3) as usize;
                let start_frame = so
                    .get("start")
                    .or_else(|| so.get("frame"))
                    .and_then(|x| x.as_f64())
                    .unwrap_or(0.0)
                    .max(0.0);
                let end_frame = if let Some(e) = so.get("end").and_then(|x| x.as_f64()) {
                    e.max(start_frame)
                } else {
                    let dur = so
                        .get("duration")
                        .and_then(|x| x.as_f64())
                        .unwrap_or(1.0)
                        .max(0.1);
                    start_frame + dur - 1.0
                };
                parsed.push(ScriptStep {
                    port,
                    start_frame,
                    end_frame,
                    input: parse_pad_object(so),
                });
            }
            let count = parsed.len();
            shared.lock().unwrap().pad_script = parsed;
            Ok(serde_json::json!({"steps": count}))
        }
        "pad_script_status" => {
            let g = shared.lock().unwrap();
            let cur = boot_frame_atomic.load(Ordering::Acquire) as f64;
            let active = g.pad_script.iter().any(|s| cur <= s.end_frame);
            Ok(serde_json::json!({
                "active": active,
                "steps": g.pad_script.len(),
                "frame": cur as u64,
            }))
        }
        "read_u32" => {
            let addr = parse_u64_arg(args.get("addr"))
                .ok_or_else(|| "read_u32 requires 'addr'".to_string())?;
            send_emu_cmd(shared, EmuCommand::ReadU32 { addr: addr as u32 }, 5_000)
        }
        "hash_mem" => {
            let addr = parse_u64_arg(args.get("addr"))
                .ok_or_else(|| "hash_mem requires 'addr'".to_string())?;
            let len = parse_u64_arg(args.get("len"))
                .ok_or_else(|| "hash_mem requires 'len'".to_string())?;
            send_emu_cmd(
                shared,
                EmuCommand::HashMem {
                    addr: addr as u32,
                    len: len as u32,
                },
                5_000,
            )
        }
        "online_status" => Ok(shared.lock().unwrap().snapshots.online_status.clone()),
        "mods_status" => Ok(shared.lock().unwrap().snapshots.mods_status.clone()),
        "mods_request" => send_emu_cmd(shared, EmuCommand::ModsRequest { args }, 5_000),
        "netplay_host" => {
            let port = args.get("port").and_then(|x| x.as_u64()).unwrap_or(7000) as u16;
            let peer_host = args
                .get("peer_host")
                .and_then(|x| x.as_str())
                .unwrap_or("127.0.0.1")
                .to_string();
            let peer_port = args
                .get("peer_port")
                .and_then(|x| x.as_u64())
                .unwrap_or(7001) as u16;
            let delay = args
                .get("delay")
                .and_then(|x| x.as_u64())
                .unwrap_or(2)
                .min(9) as u8;
            let start_frame = args
                .get("start_frame")
                .and_then(|x| x.as_u64())
                .unwrap_or(0);
            send_emu_cmd(
                shared,
                EmuCommand::NetplayHost {
                    port,
                    peer_host,
                    peer_port,
                    delay,
                    start_frame,
                },
                5_000,
            )
        }
        "netplay_join" => {
            let port = args.get("port").and_then(|x| x.as_u64()).unwrap_or(7001) as u16;
            let host = args
                .get("host")
                .and_then(|x| x.as_str())
                .unwrap_or("127.0.0.1")
                .to_string();
            let peer_port = args
                .get("peer_port")
                .and_then(|x| x.as_u64())
                .unwrap_or(7000) as u16;
            let slot = args.get("slot").and_then(|x| x.as_u64()).unwrap_or(1) as usize;
            let delay = args
                .get("delay")
                .and_then(|x| x.as_u64())
                .unwrap_or(2)
                .min(9) as u8;
            let start_frame = args
                .get("start_frame")
                .and_then(|x| x.as_u64())
                .unwrap_or(0);
            send_emu_cmd(
                shared,
                EmuCommand::NetplayJoin {
                    port,
                    host,
                    peer_port,
                    slot,
                    delay,
                    start_frame,
                },
                5_000,
            )
        }
        "netplay_start" => send_emu_cmd(shared, EmuCommand::NetplayStart, 5_000),
        "netplay_status" | "machine_status" => {
            Ok(shared.lock().unwrap().snapshots.netplay_status.clone())
        }
        "netplay_leave" => send_emu_cmd(shared, EmuCommand::NetplayLeave, 5_000),
        "rollback_timings" => Ok(shared.lock().unwrap().snapshots.rollback_timings.clone()),
        "log_mark" => {
            let label = args
                .get("label")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            eprintln!("[HarnessMark] {label}");
            Ok(serde_json::json!({"marked": label}))
        }
        "stop_game" | "quit" => {
            quit_requested.store(true, Ordering::Release);
            *should_quit = true;
            Ok(serde_json::json!({"quitting": true}))
        }
        _ => Err(format!("unknown command '{cmd}'")),
    }
}
