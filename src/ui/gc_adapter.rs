//! Native cross-platform Wii U / Switch GameCube Controller Adapter (WUP-028, VID 0x057E, PID 0x0337)
//! driver in pure Rust via `nusb` (Linux usbfs, Windows WinUSB, macOS IOKit).
//!
//! Wire protocol and origin-calibration logic match Dolphin's `GCAdapter.cpp` and Cemu's
//! `GameCubeControllerProvider.cpp` / `GCPadStatus.h` (including BrawlOnline bug #292
//! held-stick origin clamping).

pub const ADAPTER_VID: u16 = 0x057E;
pub const ADAPTER_PID: u16 = 0x0337;
pub const MAX_ADAPTERS: usize = 2;
pub const PORTS_PER_ADAPTER: usize = 4;

pub const ADAPTER_INPUT_PAYLOAD_SIZE: usize = 37;
pub const ADAPTER_RUMBLE_PAYLOAD_SIZE: usize = 5;
pub const ADAPTER_REPORT_ID: u8 = 0x21;
pub const ADAPTER_CMD_START_POLLING: u8 = 0x13;
pub const ADAPTER_CMD_RUMBLE: u8 = 0x11;

pub const MAIN_STICK_CENTER: u8 = 128;
pub const C_STICK_CENTER: u8 = 128;
pub const TRIGGER_REST: u8 = 0;

/// BrawlOnline bug #292: a stick held past this distance from 128 at connect/reconnect time
/// is clamped back to center (128) for its origin, while slight natural rest offsets stay intact.
/// Triggers keep their connect-time value so springless-trigger mods still calibrate properly.
pub const HELD_STICK_OFF_CENTER: i32 = 32;

/// GameCube stick physical travel around center (~100 counts out of 128) so pushing to the
/// octagonal gate cleanly reaches full ±1.0 (±85 N64 cardinal / ±70 diagonal range).
const STICK_SCALE: f64 = 100.0;
const TRIGGER_SCALE: f64 = 200.0;

pub const PATH_PREFIX: &str = "gcadapter:";

// WUP-028 raw 12-bit button bitmask (little-endian b1 | (b2 << 8))
pub const BTN_A: u16 = 1 << 0;
pub const BTN_B: u16 = 1 << 1;
pub const BTN_X: u16 = 1 << 2;
pub const BTN_Y: u16 = 1 << 3;
pub const BTN_LEFT: u16 = 1 << 4;
pub const BTN_RIGHT: u16 = 1 << 5;
pub const BTN_DOWN: u16 = 1 << 6;
pub const BTN_UP: u16 = 1 << 7;
pub const BTN_START: u16 = 1 << 8;
pub const BTN_Z: u16 = 1 << 9;
pub const BTN_R: u16 = 1 << 10;
pub const BTN_L: u16 = 1 << 11;
pub const BTN_MASK: u16 = 0x0FFF;

pub const RAW_BUTTON_COUNT: usize = 12;
pub const RAW_AXIS_COUNT: usize = 6;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ControllerType {
    #[default]
    None,
    /// WUP-028 status bit 4 (`0x10`)
    Wired,
    /// WUP-028 status bit 5 (`0x20`, WaveBird)
    Wireless,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PadStatus {
    pub controller_type: ControllerType,
    pub rumble_power: bool,
    pub buttons: u16,
    pub stick_x: u8,
    pub stick_y: u8,
    pub c_stick_x: u8,
    pub c_stick_y: u8,
    pub trigger_l: u8,
    pub trigger_r: u8,
}

impl Default for PadStatus {
    fn default() -> Self {
        Self {
            controller_type: ControllerType::None,
            rumble_power: false,
            buttons: 0,
            stick_x: MAIN_STICK_CENTER,
            stick_y: MAIN_STICK_CENTER,
            c_stick_x: C_STICK_CENTER,
            c_stick_y: C_STICK_CENTER,
            trigger_l: TRIGGER_REST,
            trigger_r: TRIGGER_REST,
        }
    }
}

impl PadStatus {
    #[inline]
    pub fn is_connected(&self) -> bool {
        self.controller_type != ControllerType::None
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct GcPortSnapshot {
    pub status: PadStatus,
    pub origin: PadStatus,
}

impl GcPortSnapshot {
    #[inline]
    pub fn is_connected(&self) -> bool {
        self.status.is_connected()
    }

    /// Normalize a stick axis relative to calibrated origin into `[-1.0, 1.0]`.
    #[inline]
    fn norm_stick(raw: u8, origin: u8) -> f64 {
        ((raw as i32 - origin as i32) as f64 / STICK_SCALE).clamp(-1.0, 1.0)
    }

    /// Normalize an analog trigger relative to calibrated origin into `[0.0, 1.0]`.
    #[inline]
    fn norm_trigger(raw: u8, origin: u8) -> f64 {
        (((raw as i32 - origin as i32).max(0)) as f64 / TRIGGER_SCALE).clamp(0.0, 1.0)
    }

    #[inline]
    fn f64_to_i16(v: f64) -> i16 {
        (v.clamp(-1.0, 1.0) * i16::MAX as f64).round() as i16
    }

    /// Read canonical SDL Gamepad button ID (`SDL_GamepadButton`) from this GameCube port.
    ///
    /// Mapping:
    /// - A -> South, B -> West, X -> East, Y -> North
    /// - Start -> Start, D-Pad -> D-Pad
    /// - Z -> Right Shoulder, L (digital click) -> Left Shoulder, R (digital click) -> Right Stick
    pub fn gamepad_button(&self, sdl_button: i32) -> bool {
        if !self.is_connected() {
            return false;
        }
        let b = self.status.buttons;
        match sdl3_sys::gamepad::SDL_GamepadButton(sdl_button) {
            sdl3_sys::gamepad::SDL_GAMEPAD_BUTTON_SOUTH => (b & BTN_A) != 0,
            sdl3_sys::gamepad::SDL_GAMEPAD_BUTTON_EAST => (b & BTN_X) != 0,
            sdl3_sys::gamepad::SDL_GAMEPAD_BUTTON_WEST => (b & BTN_B) != 0,
            sdl3_sys::gamepad::SDL_GAMEPAD_BUTTON_NORTH => (b & BTN_Y) != 0,
            sdl3_sys::gamepad::SDL_GAMEPAD_BUTTON_START => (b & BTN_START) != 0,
            sdl3_sys::gamepad::SDL_GAMEPAD_BUTTON_RIGHT_STICK => (b & BTN_R) != 0,
            sdl3_sys::gamepad::SDL_GAMEPAD_BUTTON_LEFT_SHOULDER => (b & BTN_L) != 0,
            sdl3_sys::gamepad::SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER => (b & BTN_Z) != 0,
            sdl3_sys::gamepad::SDL_GAMEPAD_BUTTON_DPAD_UP => (b & BTN_UP) != 0,
            sdl3_sys::gamepad::SDL_GAMEPAD_BUTTON_DPAD_DOWN => (b & BTN_DOWN) != 0,
            sdl3_sys::gamepad::SDL_GAMEPAD_BUTTON_DPAD_LEFT => (b & BTN_LEFT) != 0,
            sdl3_sys::gamepad::SDL_GAMEPAD_BUTTON_DPAD_RIGHT => (b & BTN_RIGHT) != 0,
            _ => false,
        }
    }

    /// Read canonical SDL Gamepad axis ID (`SDL_GamepadAxis`) from this GameCube port.
    ///
    /// Y axes are negated so Up is negative and Down is positive (matching SDL3 convention).
    /// Trigger axes also assert full deflection when the corresponding digital click (`BTN_L`/`BTN_R`)
    /// is pressed, so springless/trigger-plug GameCube controllers work cleanly.
    pub fn gamepad_axis(&self, sdl_axis: i32) -> i16 {
        if !self.is_connected() {
            return 0;
        }
        match sdl3_sys::gamepad::SDL_GamepadAxis(sdl_axis) {
            sdl3_sys::gamepad::SDL_GAMEPAD_AXIS_LEFTX => {
                Self::f64_to_i16(Self::norm_stick(self.status.stick_x, self.origin.stick_x))
            }
            sdl3_sys::gamepad::SDL_GAMEPAD_AXIS_LEFTY => {
                Self::f64_to_i16(-Self::norm_stick(self.status.stick_y, self.origin.stick_y))
            }
            sdl3_sys::gamepad::SDL_GAMEPAD_AXIS_RIGHTX => Self::f64_to_i16(Self::norm_stick(
                self.status.c_stick_x,
                self.origin.c_stick_x,
            )),
            sdl3_sys::gamepad::SDL_GAMEPAD_AXIS_RIGHTY => Self::f64_to_i16(-Self::norm_stick(
                self.status.c_stick_y,
                self.origin.c_stick_y,
            )),
            sdl3_sys::gamepad::SDL_GAMEPAD_AXIS_LEFT_TRIGGER => {
                let mut v = Self::norm_trigger(self.status.trigger_l, self.origin.trigger_l);
                if (self.status.buttons & BTN_L) != 0 {
                    v = 1.0;
                }
                Self::f64_to_i16(v)
            }
            sdl3_sys::gamepad::SDL_GAMEPAD_AXIS_RIGHT_TRIGGER => {
                let mut v = Self::norm_trigger(self.status.trigger_r, self.origin.trigger_r);
                if (self.status.buttons & BTN_R) != 0 {
                    v = 1.0;
                }
                Self::f64_to_i16(v)
            }
            _ => 0,
        }
    }

    /// Raw button readout (`0..12`, WUP-028 bit order) for `dinput` profiles.
    pub fn raw_button(&self, btn_id: i32) -> bool {
        if !self.is_connected() || !(0..RAW_BUTTON_COUNT as i32).contains(&btn_id) {
            return false;
        }
        (self.status.buttons & (1u16 << btn_id)) != 0
    }

    /// Raw axis readout (`0..6`: MainX, MainY, CStickX, CStickY, TriggerL, TriggerR) for `dinput` profiles.
    pub fn raw_axis(&self, axis_id: i32) -> i16 {
        if !self.is_connected() {
            return 0;
        }
        match axis_id {
            0 => Self::f64_to_i16(Self::norm_stick(self.status.stick_x, self.origin.stick_x)),
            1 => Self::f64_to_i16(-Self::norm_stick(self.status.stick_y, self.origin.stick_y)),
            2 => Self::f64_to_i16(Self::norm_stick(
                self.status.c_stick_x,
                self.origin.c_stick_x,
            )),
            3 => Self::f64_to_i16(-Self::norm_stick(
                self.status.c_stick_y,
                self.origin.c_stick_y,
            )),
            4 => Self::f64_to_i16(Self::norm_trigger(
                self.status.trigger_l,
                self.origin.trigger_l,
            )),
            5 => Self::f64_to_i16(Self::norm_trigger(
                self.status.trigger_r,
                self.origin.trigger_r,
            )),
            _ => 0,
        }
    }
}

#[inline]
pub fn format_port_path(adapter: usize, port: usize) -> String {
    format!("{PATH_PREFIX}{adapter}:{port}")
}

pub fn parse_port_path(path: &str) -> Option<(usize, usize)> {
    let rest = path.strip_prefix(PATH_PREFIX)?;
    let (a, p) = rest.split_once(':')?;
    let adapter = a.parse::<usize>().ok()?;
    let port = p.parse::<usize>().ok()?;
    if adapter < MAX_ADAPTERS && port < PORTS_PER_ADAPTER {
        Some((adapter, port))
    } else {
        None
    }
}

pub fn format_port_name(adapter: usize, port: usize, controller_type: ControllerType) -> String {
    let base = if adapter == 0 {
        format!("GameCube Adapter Port {}", port + 1)
    } else {
        format!("GameCube Adapter #{} Port {}", adapter + 1, port + 1)
    };
    match controller_type {
        ControllerType::None => base,
        ControllerType::Wired => format!("{base} (Connected)"),
        ControllerType::Wireless => format!("{base} (WaveBird)"),
    }
}

pub fn identify_controller_type(status_byte: u8) -> ControllerType {
    if (status_byte & 0x10) != 0 {
        ControllerType::Wired
    } else if (status_byte & 0x20) != 0 {
        ControllerType::Wireless
    } else {
        ControllerType::None
    }
}

pub fn decode_port_payload(port_bytes: &[u8; 9]) -> PadStatus {
    let controller_type = identify_controller_type(port_bytes[0]);
    let rumble_power = (port_bytes[0] & 0x04) != 0;
    if controller_type == ControllerType::None {
        return PadStatus {
            controller_type,
            rumble_power,
            ..Default::default()
        };
    }
    let buttons = (u16::from(port_bytes[1]) | (u16::from(port_bytes[2]) << 8)) & BTN_MASK;
    PadStatus {
        controller_type,
        rumble_power,
        buttons,
        stick_x: port_bytes[3],
        stick_y: port_bytes[4],
        c_stick_x: port_bytes[5],
        c_stick_y: port_bytes[6],
        trigger_l: port_bytes[7],
        trigger_r: port_bytes[8],
    }
}

/// Clamp sticks held far off-center (> `HELD_STICK_OFF_CENTER`) at connect time back to `128`.
pub fn held_sticks_to_rest(pad: &mut PadStatus) -> bool {
    let mut changed = false;
    let mut clamp_axis = |v: &mut u8, center: u8| {
        if (*v as i32 - center as i32).abs() > HELD_STICK_OFF_CENTER {
            *v = center;
            changed = true;
        }
    };
    clamp_axis(&mut pad.stick_x, MAIN_STICK_CENTER);
    clamp_axis(&mut pad.stick_y, MAIN_STICK_CENTER);
    clamp_axis(&mut pad.c_stick_x, C_STICK_CENTER);
    clamp_axis(&mut pad.c_stick_y, C_STICK_CENTER);
    changed
}

pub fn encode_rumble_payload(states: [u8; PORTS_PER_ADAPTER]) -> [u8; ADAPTER_RUMBLE_PAYLOAD_SIZE] {
    [
        ADAPTER_CMD_RUMBLE,
        states[0] & 1,
        states[1] & 1,
        states[2] & 1,
        states[3] & 1,
    ]
}

// ============================================================================
// Desktop USB backend (`nusb`)
// ============================================================================

#[cfg(not(target_os = "android"))]
mod backend {
    use super::*;
    use nusb::MaybeFuture;
    use nusb::transfer::{
        Buffer, ControlOut, ControlType, Direction, In, Interrupt, Out, Recipient,
    };
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    const USB_TIMEOUT: Duration = Duration::from_millis(100);
    const DEFAULT_EP_IN: u8 = 0x81;
    const DEFAULT_EP_OUT: u8 = 0x02;

    #[derive(Default)]
    struct PortState {
        status: PadStatus,
        origin: PadStatus,
    }

    struct RumbleChannel {
        states: [u8; PORTS_PER_ADAPTER],
        last_sent: [u8; PORTS_PER_ADAPTER],
        changed: bool,
    }

    struct AdapterSlot {
        connected: AtomicBool,
        reader_running: AtomicBool,
        device_id: Mutex<Option<nusb::DeviceId>>,
        ports: Mutex<[PortState; PORTS_PER_ADAPTER]>,
        rumble: Mutex<RumbleChannel>,
        rumble_cv: Condvar,
    }

    impl AdapterSlot {
        fn new() -> Self {
            Self {
                connected: AtomicBool::new(false),
                reader_running: AtomicBool::new(false),
                device_id: Mutex::new(None),
                ports: Mutex::new(std::array::from_fn(|_| PortState::default())),
                rumble: Mutex::new(RumbleChannel {
                    states: [0; PORTS_PER_ADAPTER],
                    last_sent: [0; PORTS_PER_ADAPTER],
                    changed: false,
                }),
                rumble_cv: Condvar::new(),
            }
        }

        fn process_report(&self, data: &[u8]) {
            if data.len() != ADAPTER_INPUT_PAYLOAD_SIZE || data[0] != ADAPTER_REPORT_ID {
                return;
            }
            let mut ports = self.ports.lock().unwrap();
            for (port_idx, ps) in ports.iter_mut().enumerate() {
                let off = 1 + port_idx * 9;
                let port_bytes: &[u8; 9] = data[off..off + 9].try_into().unwrap();
                let pad = decode_port_payload(port_bytes);

                if pad.is_connected() && !ps.status.is_connected() {
                    let mut origin = pad;
                    held_sticks_to_rest(&mut origin);
                    ps.origin = origin;
                }
                ps.status = pad;
            }
        }

        fn clear_ports(&self) {
            let mut ports = self.ports.lock().unwrap();
            for ps in ports.iter_mut() {
                *ps = PortState::default();
            }
            let mut rumble = self.rumble.lock().unwrap();
            rumble.states = [0; PORTS_PER_ADAPTER];
            rumble.last_sent = [0; PORTS_PER_ADAPTER];
            rumble.changed = false;
        }
    }

    struct Manager {
        slots: [Arc<AdapterSlot>; MAX_ADAPTERS],
        scan_lock: Mutex<()>,
    }

    static MANAGER: OnceLock<Arc<Manager>> = OnceLock::new();

    fn get_manager() -> &'static Arc<Manager> {
        MANAGER.get_or_init(|| {
            let mgr = Arc::new(Manager {
                slots: std::array::from_fn(|_| Arc::new(AdapterSlot::new())),
                scan_lock: Mutex::new(()),
            });
            // Run one synchronous scan immediately so `--list-controllers` and GUI startup
            // see already-connected adapters on the very first call.
            scan_once(&mgr);

            let bg = Arc::clone(&mgr);
            let _ = std::thread::Builder::new()
                .name("gc-adapter-scan".into())
                .spawn(move || {
                    loop {
                        std::thread::sleep(Duration::from_secs(1));
                        scan_once(&bg);
                    }
                });

            mgr
        })
    }

    fn discover_endpoints(interface: &nusb::Interface) -> (u8, u8) {
        let mut ep_in = DEFAULT_EP_IN;
        let mut ep_out = DEFAULT_EP_OUT;
        if let Some(desc) = interface.descriptor() {
            for ep in desc.endpoints() {
                match ep.direction() {
                    Direction::In => ep_in = ep.address(),
                    Direction::Out => ep_out = ep.address(),
                }
            }
        }
        (ep_in, ep_out)
    }

    fn try_open_adapter(slot_idx: usize, slot: &Arc<AdapterSlot>, info: nusb::DeviceInfo) -> bool {
        let dev_id = info.id();
        let device = match info.open().wait() {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[GCAdapter] Failed to open adapter #{slot_idx}: {e}");
                return false;
            }
        };

        #[cfg(target_os = "macos")]
        {
            if device.active_configuration().is_err() {
                let _ = device.set_configuration(1).wait();
            }
        }

        // On Linux detach kernel hid/usbhid driver before claiming interface 0.
        // On macOS avoid detaching so GCAdapterDriver keeps working without root/entitlements.
        #[cfg(target_os = "linux")]
        let interface_res = device.detach_and_claim_interface(0).wait();
        #[cfg(not(target_os = "linux"))]
        let interface_res = device.claim_interface(0).wait();

        let interface = match interface_res {
            Ok(i) => i,
            Err(e) => {
                eprintln!("[GCAdapter] Failed to claim interface 0 on adapter #{slot_idx}: {e}");
                return false;
            }
        };

        // Nyko-brand (and some third-party) adapter compatibility; harmlessly ignored on Official/Mayflash.
        let _ = interface
            .control_out(
                ControlOut {
                    control_type: ControlType::Class,
                    recipient: Recipient::Interface,
                    request: 11,
                    value: 0x0001,
                    index: 0,
                    data: &[],
                },
                USB_TIMEOUT,
            )
            .wait();

        let (ep_in_addr, ep_out_addr) = discover_endpoints(&interface);
        let mut ep_in = match interface.endpoint::<Interrupt, In>(ep_in_addr) {
            Ok(ep) => ep,
            Err(e) => {
                eprintln!("[GCAdapter] Failed to open IN endpoint {ep_in_addr:#x}: {e}");
                return false;
            }
        };
        let mut ep_out = match interface.endpoint::<Interrupt, Out>(ep_out_addr) {
            Ok(ep) => ep,
            Err(e) => {
                eprintln!("[GCAdapter] Failed to open OUT endpoint {ep_out_addr:#x}: {e}");
                return false;
            }
        };

        // Send WUP-028 polling start command (0x13) and initial rumble-off command.
        let init_c =
            ep_out.transfer_blocking(Buffer::from(vec![ADAPTER_CMD_START_POLLING]), USB_TIMEOUT);
        if let Err(e) = init_c.status {
            eprintln!("[GCAdapter] Warning: start-polling 0x13 failed on adapter #{slot_idx}: {e}");
        }
        let rumble_reset = encode_rumble_payload([0; PORTS_PER_ADAPTER]);
        let _ = ep_out.transfer_blocking(Buffer::from(rumble_reset.to_vec()), USB_TIMEOUT);

        // Read one initial report synchronously (up to 100ms) so port state is warm immediately.
        let mut init_buf = ep_in.allocate(ADAPTER_INPUT_PAYLOAD_SIZE);
        init_buf.set_requested_len(ADAPTER_INPUT_PAYLOAD_SIZE);
        let first = ep_in.transfer_blocking(init_buf, USB_TIMEOUT);
        let mut read_buf = first.buffer;
        if first.status.is_ok() {
            slot.process_report(&read_buf[..first.actual_len]);
        }

        {
            let mut id_guard = slot.device_id.lock().unwrap();
            *id_guard = Some(dev_id);
        }
        slot.reader_running.store(true, Ordering::Release);
        slot.connected.store(true, Ordering::Release);

        // Writer thread owns `ep_out` and keeps `interface` alive alongside reader thread.
        let writer_slot = Arc::clone(slot);
        let _ = std::thread::Builder::new()
            .name(format!("gc-adapter-wr-{slot_idx}"))
            .spawn(move || {
                while writer_slot.reader_running.load(Ordering::Acquire) {
                    let payload_opt = {
                        let mut r = writer_slot.rumble.lock().unwrap();
                        if !r.changed && r.states == r.last_sent {
                            let (guard, _) = writer_slot
                                .rumble_cv
                                .wait_timeout(r, Duration::from_millis(250))
                                .unwrap();
                            r = guard;
                        }
                        if !writer_slot.reader_running.load(Ordering::Acquire) {
                            break;
                        }
                        r.changed = false;
                        if r.states != r.last_sent {
                            r.last_sent = r.states;
                            Some(encode_rumble_payload(r.states))
                        } else {
                            None
                        }
                    };
                    if let Some(payload) = payload_opt {
                        let _ =
                            ep_out.transfer_blocking(Buffer::from(payload.to_vec()), USB_TIMEOUT);
                    }
                }
                // Best-effort rumble off on exit.
                let off = encode_rumble_payload([0; PORTS_PER_ADAPTER]);
                let _ =
                    ep_out.transfer_blocking(Buffer::from(off.to_vec()), Duration::from_millis(25));
            });

        // Reader thread owns `ep_in` and `interface`, polling at full USB interrupt rate (up to 1000 Hz).
        let reader_slot = Arc::clone(slot);
        let _ = std::thread::Builder::new()
            .name(format!("gc-adapter-rd-{slot_idx}"))
            .spawn(move || {
                let _keep_interface_alive = interface;
                let mut last_ok = Instant::now();
                let mut last_failed = false;

                while reader_slot.reader_running.load(Ordering::Acquire) {
                    read_buf.clear();
                    read_buf.set_requested_len(ADAPTER_INPUT_PAYLOAD_SIZE);
                    let comp = ep_in.transfer_blocking(read_buf, USB_TIMEOUT);
                    read_buf = comp.buffer;

                    match comp.status {
                        Ok(()) => {
                            reader_slot.process_report(&read_buf[..comp.actual_len]);
                            last_ok = Instant::now();
                            last_failed = false;
                        }
                        Err(nusb::transfer::TransferError::Disconnected) => {
                            break;
                        }
                        Err(nusb::transfer::TransferError::Cancelled) => {
                            if last_ok.elapsed() > Duration::from_millis(500) {
                                break;
                            }
                        }
                        Err(e) => {
                            if last_failed {
                                std::thread::sleep(Duration::from_millis(1));
                            } else {
                                eprintln!("[GCAdapter] Read error on adapter #{slot_idx}: {e}");
                            }
                            last_failed = true;
                            if last_ok.elapsed() > Duration::from_millis(500) {
                                break;
                            }
                        }
                    }
                }

                reader_slot.reader_running.store(false, Ordering::Release);
                reader_slot.connected.store(false, Ordering::Release);
                reader_slot.rumble_cv.notify_all();
                reader_slot.clear_ports();
                let mut id_guard = reader_slot.device_id.lock().unwrap();
                *id_guard = None;
            });

        true
    }

    fn scan_once(mgr: &Manager) {
        let _guard = match mgr.scan_lock.try_lock() {
            Ok(g) => g,
            Err(_) => return,
        };

        let Ok(devices) = nusb::list_devices().wait() else {
            return;
        };

        for info in devices {
            if info.vendor_id() != ADAPTER_VID || info.product_id() != ADAPTER_PID {
                continue;
            }
            let dev_id = info.id();
            let already_open = mgr.slots.iter().any(|s| {
                s.connected.load(Ordering::Acquire)
                    && s.device_id.lock().unwrap().as_ref() == Some(&dev_id)
            });
            if already_open {
                continue;
            }

            for (slot_idx, slot) in mgr.slots.iter().enumerate() {
                if !slot.connected.load(Ordering::Acquire)
                    && !slot.reader_running.load(Ordering::Acquire)
                {
                    if try_open_adapter(slot_idx, slot, info) {
                        break;
                    }
                    break;
                }
            }
        }
    }

    pub fn ensure_started() {
        let _ = get_manager();
    }

    /// Ephemerally probe a single adapter for port connection status and immediately release
    /// USB interface 0 so the Slint GUI parent process never holds the device open across
    /// child game / input-profile-editor spawns.
    fn probe_port_types(info: nusb::DeviceInfo) -> [ControllerType; PORTS_PER_ADAPTER] {
        let mut types = [ControllerType::None; PORTS_PER_ADAPTER];
        let Ok(device) = info.open().wait() else {
            return types;
        };
        #[cfg(target_os = "macos")]
        {
            if device.active_configuration().is_err() {
                let _ = device.set_configuration(1).wait();
            }
        }
        #[cfg(target_os = "linux")]
        let iface_res = device.detach_and_claim_interface(0).wait();
        #[cfg(not(target_os = "linux"))]
        let iface_res = device.claim_interface(0).wait();
        let Ok(interface) = iface_res else {
            return types;
        };
        let (ep_in_addr, ep_out_addr) = discover_endpoints(&interface);
        if let (Ok(mut ep_in), Ok(mut ep_out)) = (
            interface.endpoint::<Interrupt, In>(ep_in_addr),
            interface.endpoint::<Interrupt, Out>(ep_out_addr),
        ) {
            let _ = ep_out.transfer_blocking(
                Buffer::from(vec![ADAPTER_CMD_START_POLLING]),
                Duration::from_millis(50),
            );
            let mut buf = ep_in.allocate(ADAPTER_INPUT_PAYLOAD_SIZE);
            buf.set_requested_len(ADAPTER_INPUT_PAYLOAD_SIZE);
            let comp = ep_in.transfer_blocking(buf, Duration::from_millis(50));
            if comp.status.is_ok()
                && comp.actual_len == ADAPTER_INPUT_PAYLOAD_SIZE
                && comp.buffer[0] == ADAPTER_REPORT_ID
            {
                for (port, slot_ty) in types.iter_mut().enumerate() {
                    let off = 1 + port * 9;
                    *slot_ty = identify_controller_type(comp.buffer[off]);
                }
            }
        }
        types
    }

    pub fn enumerate_ports() -> Vec<(String, String)> {
        // If this process already owns the persistent reader (e.g. in-process emulation),
        // read from its live slots directly.
        if let Some(mgr) = MANAGER.get() {
            scan_once(mgr);
            let mut out = Vec::new();
            for (adapter_idx, slot) in mgr.slots.iter().enumerate() {
                if slot.connected.load(Ordering::Acquire) {
                    let ports = slot.ports.lock().unwrap();
                    for (port, ps) in ports.iter().enumerate() {
                        out.push((
                            format_port_name(adapter_idx, port, ps.status.controller_type),
                            format_port_path(adapter_idx, port),
                        ));
                    }
                }
            }
            return out;
        }

        // Otherwise (GUI parent process / `--list-controllers`), probe ephemerally and release
        // USB interface 0 immediately so child processes can claim it exclusively.
        let Ok(devices) = nusb::list_devices().wait() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let mut adapter_idx = 0usize;
        for info in devices {
            if info.vendor_id() != ADAPTER_VID || info.product_id() != ADAPTER_PID {
                continue;
            }
            if adapter_idx >= MAX_ADAPTERS {
                break;
            }
            let types = probe_port_types(info);
            for (port, ty) in types.into_iter().enumerate() {
                out.push((
                    format_port_name(adapter_idx, port, ty),
                    format_port_path(adapter_idx, port),
                ));
            }
            adapter_idx += 1;
        }
        out
    }

    pub fn get_port_state(adapter: usize, port: usize) -> Option<GcPortSnapshot> {
        if adapter >= MAX_ADAPTERS || port >= PORTS_PER_ADAPTER {
            return None;
        }
        let mgr = get_manager();
        let slot = &mgr.slots[adapter];
        if !slot.connected.load(Ordering::Acquire) {
            return None;
        }
        let ports = slot.ports.lock().unwrap();
        let ps = &ports[port];
        Some(GcPortSnapshot {
            status: ps.status,
            origin: ps.origin,
        })
    }

    pub fn set_rumble(adapter: usize, port: usize, on: bool) {
        if adapter >= MAX_ADAPTERS || port >= PORTS_PER_ADAPTER {
            return;
        }
        let mgr = get_manager();
        let slot = &mgr.slots[adapter];
        if !slot.connected.load(Ordering::Acquire) {
            return;
        }

        // Never rumble WaveBirds (wireless).
        let effective = if on {
            let ports = slot.ports.lock().unwrap();
            ports[port].status.controller_type == ControllerType::Wired
        } else {
            false
        };

        let val = u8::from(effective);
        let mut r = slot.rumble.lock().unwrap();
        if r.states[port] != val {
            r.states[port] = val;
            r.changed = true;
            slot.rumble_cv.notify_all();
        }
    }
}

#[cfg(target_os = "android")]
mod backend {
    use super::*;

    pub fn ensure_started() {}
    pub fn enumerate_ports() -> Vec<(String, String)> {
        Vec::new()
    }
    pub fn get_port_state(_adapter: usize, _port: usize) -> Option<GcPortSnapshot> {
        None
    }
    pub fn set_rumble(_adapter: usize, _port: usize, _on: bool) {}
}

pub use backend::{ensure_started, enumerate_ports, get_port_state, set_rumble};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_wup028_port_and_origin_clamping() {
        let bytes: [u8; 9] = [
            0x14, // Wired (0x10) | rumble power (0x04)
            0x05, // A (bit 0) | X (bit 2)
            0x0A, // Z (bit 1 -> BTN_Z) | L (bit 3 -> BTN_L)
            228,  // stick X pushed right (+100)
            28,   // stick Y pushed down (-100)
            126,  // c-stick X slight rest offset (-2)
            131,  // c-stick Y slight rest offset (+3)
            40,   // trigger L rest (springless/offset)
            0,    // trigger R rest
        ];
        let mut pad = decode_port_payload(&bytes);
        assert_eq!(pad.controller_type, ControllerType::Wired);
        assert!(pad.rumble_power);
        assert_eq!(pad.buttons, BTN_A | BTN_X | BTN_Z | BTN_L);
        assert_eq!(pad.stick_x, 228);
        assert_eq!(pad.stick_y, 28);

        // Held sticks (> 32 from 128) clamp back to 128; natural c-stick rest & trigger offsets stay.
        assert!(held_sticks_to_rest(&mut pad));
        assert_eq!(pad.stick_x, 128);
        assert_eq!(pad.stick_y, 128);
        assert_eq!(pad.c_stick_x, 126);
        assert_eq!(pad.c_stick_y, 131);
        assert_eq!(pad.trigger_l, 40);
    }

    #[test]
    fn canonical_axis_signs_and_scaling() {
        let origin = PadStatus {
            controller_type: ControllerType::Wired,
            stick_x: 128,
            stick_y: 128,
            c_stick_x: 128,
            c_stick_y: 128,
            trigger_l: 20,
            trigger_r: 20,
            ..Default::default()
        };
        let status = PadStatus {
            controller_type: ControllerType::Wired,
            buttons: BTN_A | BTN_Z | BTN_R,
            stick_x: 228,   // full right (+100 -> +1.0 -> +i16::MAX)
            stick_y: 228,   // full UP on GC (+100 -> SDL negative Y -> -i16::MAX)
            c_stick_x: 28,  // full left (-100 -> -i16::MAX)
            c_stick_y: 28,  // full DOWN on GC (-100 -> SDL positive Y -> +i16::MAX)
            trigger_l: 120, // +100 / 200 = +0.5
            trigger_r: 20,  // analog at rest, but BTN_R digital click pressed -> +1.0
            ..Default::default()
        };
        let snap = GcPortSnapshot { status, origin };

        assert!(snap.gamepad_button(i32::from(sdl3_sys::gamepad::SDL_GAMEPAD_BUTTON_SOUTH)));
        assert!(snap.gamepad_button(i32::from(
            sdl3_sys::gamepad::SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER
        )));
        assert!(snap.gamepad_button(i32::from(sdl3_sys::gamepad::SDL_GAMEPAD_BUTTON_RIGHT_STICK)));
        assert!(!snap.gamepad_button(i32::from(sdl3_sys::gamepad::SDL_GAMEPAD_BUTTON_WEST)));

        assert_eq!(
            snap.gamepad_axis(i32::from(sdl3_sys::gamepad::SDL_GAMEPAD_AXIS_LEFTX)),
            i16::MAX
        );
        assert_eq!(
            snap.gamepad_axis(i32::from(sdl3_sys::gamepad::SDL_GAMEPAD_AXIS_LEFTY)),
            -i16::MAX
        );
        assert_eq!(
            snap.gamepad_axis(i32::from(sdl3_sys::gamepad::SDL_GAMEPAD_AXIS_RIGHTX)),
            -i16::MAX
        );
        assert_eq!(
            snap.gamepad_axis(i32::from(sdl3_sys::gamepad::SDL_GAMEPAD_AXIS_RIGHTY)),
            i16::MAX
        );
        assert!(
            (snap.gamepad_axis(i32::from(sdl3_sys::gamepad::SDL_GAMEPAD_AXIS_LEFT_TRIGGER))
                - i16::MAX / 2)
                .abs()
                <= 2
        );
        assert_eq!(
            snap.gamepad_axis(i32::from(sdl3_sys::gamepad::SDL_GAMEPAD_AXIS_RIGHT_TRIGGER)),
            i16::MAX
        );
    }

    #[test]
    fn path_roundtrip_and_rumble_payload() {
        let path = format_port_path(0, 2);
        assert_eq!(path, "gcadapter:0:2");
        assert_eq!(parse_port_path(&path), Some((0, 2)));
        assert_eq!(parse_port_path("gcadapter:9:0"), None);
        assert_eq!(parse_port_path("/dev/input/event24"), None);
        assert_eq!(encode_rumble_payload([1, 0, 1, 0]), [0x11, 1, 0, 1, 0]);
    }
}
