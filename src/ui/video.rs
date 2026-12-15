#![allow(non_snake_case)]
#![allow(non_camel_case_types)]
include!(concat!(env!("OUT_DIR"), "/parallel_bindings.rs"));
use crate::{device, netplay, retroachievements, ui};

const PAL_WIDESCREEN_WIDTH: i32 = 512;
const PAL_STANDARD_WIDTH: i32 = 384;
const PAL_HEIGHT: i32 = 288;
const NTSC_WIDESCREEN_WIDTH: i32 = 426;
const NTSC_STANDARD_WIDTH: i32 = 320;
const NTSC_HEIGHT: i32 = 240;

const PIPELINE_CACHE_MAGIC: &[u8; 4] = b"G64P";
const PIPELINE_CACHE_VERSION: u32 = 1;
const PIPELINE_CACHE_HEADER_LEN: usize = 4 + 4 + 8 + 32;
const MAX_PIPELINE_CACHE_BYTES: usize = 64 * 1024 * 1024;

static LOADED_PIPELINE_CACHE_SHA: std::sync::Mutex<Option<[u8; 32]>> = std::sync::Mutex::new(None);

fn pipeline_cache_disabled() -> bool {
    std::env::var_os("GREEDENT64_NO_PIPELINE_CACHE").is_some()
        || std::env::var_os("GOPHER64_NO_PIPELINE_CACHE").is_some()
}

fn encode_pipeline_cache(payload: &[u8]) -> Option<(Vec<u8>, [u8; 32])> {
    if payload.is_empty() || payload.len() > MAX_PIPELINE_CACHE_BYTES {
        return None;
    }
    use sha2::Digest;
    let digest: [u8; 32] = sha2::Sha256::digest(payload).into();
    let mut out = Vec::with_capacity(PIPELINE_CACHE_HEADER_LEN + payload.len());
    out.extend_from_slice(PIPELINE_CACHE_MAGIC);
    out.extend_from_slice(&PIPELINE_CACHE_VERSION.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&digest);
    out.extend_from_slice(payload);
    Some((out, digest))
}

fn decode_pipeline_cache(raw: &[u8]) -> Option<(&[u8], [u8; 32])> {
    if raw.len() < PIPELINE_CACHE_HEADER_LEN
        || raw.len() > PIPELINE_CACHE_HEADER_LEN + MAX_PIPELINE_CACHE_BYTES
    {
        return None;
    }
    if &raw[0..4] != PIPELINE_CACHE_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(raw[4..8].try_into().ok()?);
    if version != PIPELINE_CACHE_VERSION {
        return None;
    }
    let payload_len = u64::from_le_bytes(raw[8..16].try_into().ok()?) as usize;
    if payload_len == 0
        || payload_len > MAX_PIPELINE_CACHE_BYTES
        || raw.len() != PIPELINE_CACHE_HEADER_LEN + payload_len
    {
        return None;
    }
    let expected_sha: [u8; 32] = raw[16..48].try_into().ok()?;
    let payload = &raw[48..];
    use sha2::Digest;
    let actual_sha: [u8; 32] = sha2::Sha256::digest(payload).into();
    if actual_sha != expected_sha {
        return None;
    }
    Some((payload, actual_sha))
}

fn load_pipeline_cache_file(cache_dir: &std::path::Path) -> Option<(Vec<u8>, [u8; 32])> {
    let cache_path = cache_dir.join("pipeline_cache.bin");
    let meta = std::fs::metadata(&cache_path).ok()?;
    if meta.len() as usize > PIPELINE_CACHE_HEADER_LEN + MAX_PIPELINE_CACHE_BYTES {
        eprintln!(
            "[Video] Ignoring oversized pipeline cache ({} bytes)",
            meta.len()
        );
        return None;
    }
    let raw = std::fs::read(&cache_path).ok()?;
    match decode_pipeline_cache(&raw) {
        Some((payload, digest)) => Some((payload.to_vec(), digest)),
        None => {
            eprintln!("[Video] Pipeline cache failed integrity check; starting fresh");
            None
        }
    }
}

fn save_pipeline_cache_file(cache_dir: &std::path::Path, payload: &[u8]) -> bool {
    let Some((encoded, digest)) = encode_pipeline_cache(payload) else {
        return false;
    };
    if let Ok(guard) = LOADED_PIPELINE_CACHE_SHA.lock()
        && *guard == Some(digest)
    {
        return true;
    }
    if std::fs::create_dir_all(cache_dir).is_err() {
        return false;
    }
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_path = cache_dir.join(format!("pipeline_cache.{}.{seq}.tmp", std::process::id()));
    let final_path = cache_dir.join("pipeline_cache.bin");
    if std::fs::write(&tmp_path, &encoded).is_err() {
        let _ = std::fs::remove_file(&tmp_path);
        return false;
    }
    if std::fs::rename(&tmp_path, &final_path).is_err() {
        // On Windows, rename fails if destination already exists; remove and retry once.
        #[cfg(target_os = "windows")]
        let retried = {
            let _ = std::fs::remove_file(&final_path);
            std::fs::rename(&tmp_path, &final_path).is_ok()
        };
        #[cfg(not(target_os = "windows"))]
        let retried = false;
        if !retried {
            let _ = std::fs::remove_file(&tmp_path);
            return false;
        }
    }
    if let Ok(mut guard) = LOADED_PIPELINE_CACHE_SHA.lock() {
        *guard = Some(digest);
    }
    true
}

fn build_gfx_info(device: &mut device::Device, netplay: bool) -> GFX_INFO {
    GFX_INFO {
        RDRAM: device.rdram.mem.as_mut_ptr(),
        DMEM: device.rsp.mem.as_mut_ptr(),
        RDRAM_SIZE: device.rdram.size,
        DPC_CURRENT_REG: &mut device.rdp.regs_dpc[device::rdp::DPC_CURRENT_REG],
        DPC_START_REG: &mut device.rdp.regs_dpc[device::rdp::DPC_START_REG],
        DPC_END_REG: &mut device.rdp.regs_dpc[device::rdp::DPC_END_REG],
        DPC_STATUS_REG: &mut device.rdp.regs_dpc[device::rdp::DPC_STATUS_REG],
        PAL: device.cart.pal,
        fullscreen: device.ui.video.fullscreen,
        widescreen: device.ui.video.widescreen,
        vsync: if !netplay {
            device.ui.config.video.vsync
        } else {
            false
        },
        integer_scaling: device.ui.config.video.integer_scaling,
        upscale: device.ui.config.video.upscale,
        ssaa: device.ui.config.video.ssaa,
        crt: device.ui.config.video.crt,
    }
}

pub fn init(device: &mut device::Device, netplay: bool) {
    ui::sdl_init(sdl3_sys::init::SDL_INIT_VIDEO);
    ui::ttf_init();

    unsafe {
        std::env::set_var("PARALLEL_RDP_SINGLE_THREADED_COMMAND", "1");
    }

    #[cfg(all(target_os = "android", target_arch = "aarch64"))]
    {
        if ui::android::is_adreno_gpu() {
            println!("Adreno GPU detected");
            unsafe {
                let path = sdl3_sys::system::SDL_GetAndroidInternalStoragePath();
                if !path.is_null() {
                    std::env::set_var(
                        "GOPHER64_INTERNAL_DATA_PATH",
                        std::ffi::CStr::from_ptr(path).to_str().unwrap(),
                    );
                }

                let adrenotools = c"libadrenotools.so";
                sdl3_sys::vulkan::SDL_Vulkan_LoadLibrary(adrenotools.as_ptr());
            }
        }
    }

    let window_title = std::ffi::CString::new("Greedent64").unwrap();

    let mut flags = sdl3_sys::video::SDL_WINDOW_VULKAN
        | sdl3_sys::video::SDL_WINDOW_RESIZABLE
        | sdl3_sys::video::SDL_WINDOW_INPUT_FOCUS;

    if device.ui.video.fullscreen {
        flags |= sdl3_sys::video::SDL_WINDOW_FULLSCREEN;
    }

    let scale = if device.ui.config.video.upscale > 1 && !device.ui.config.video.ssaa {
        device.ui.config.video.upscale as i32
    } else {
        2
    };

    let (window_width, window_height) = if device.cart.pal {
        (
            if device.ui.video.widescreen {
                PAL_WIDESCREEN_WIDTH * scale
            } else {
                PAL_STANDARD_WIDTH * scale
            },
            PAL_HEIGHT * scale,
        )
    } else {
        (
            if device.ui.video.widescreen {
                NTSC_WIDESCREEN_WIDTH * scale
            } else {
                NTSC_STANDARD_WIDTH * scale
            },
            NTSC_HEIGHT * scale,
        )
    };

    device.ui.video.window = unsafe {
        sdl3_sys::video::SDL_CreateWindow(window_title.as_ptr(), window_width, window_height, flags)
    };
    if device.ui.video.window.is_null() {
        let err = sdl3_sys::error::SDL_GetError();
        panic!(
            "Could not create window: {}",
            if err.is_null() {
                "Unknown error"
            } else {
                unsafe { std::ffi::CStr::from_ptr(err).to_str().unwrap() }
            }
        );
    }
    if !unsafe { sdl3_sys::video::SDL_ShowWindow(device.ui.video.window) } {
        let err = sdl3_sys::error::SDL_GetError();
        panic!(
            "Could not show window: {}",
            if err.is_null() {
                "Unknown error"
            } else {
                unsafe { std::ffi::CStr::from_ptr(err).to_str().unwrap() }
            }
        );
    }
    unsafe {
        sdl3_sys::everything::SDL_HideCursor();
    }

    let gfx_info = build_gfx_info(device, netplay);

    if let Ok(mut guard) = LOADED_PIPELINE_CACHE_SHA.lock() {
        *guard = None;
    }
    if !pipeline_cache_disabled()
        && let Some((cache_bytes, digest)) = load_pipeline_cache_file(&device.ui.dirs.cache_dir)
    {
        if let Ok(mut guard) = LOADED_PIPELINE_CACHE_SHA.lock() {
            *guard = Some(digest);
        }
        unsafe { rdp_set_initial_pipeline_cache(cache_bytes.as_ptr(), cache_bytes.len()) };
    } else {
        unsafe { rdp_set_initial_pipeline_cache(std::ptr::null(), 0) };
    }

    unsafe {
        let font_bytes = include_bytes!("../../data/ui/RobotoMono-Regular.ttf");
        if !rdp_init(
            device.ui.video.window as *mut std::ffi::c_void,
            gfx_info,
            font_bytes.as_ptr() as *const std::ffi::c_void,
            font_bytes.len(),
            device.ui.storage.save_state_slot,
            device.ui.speed_limiter.enabled,
        ) {
            panic!("Failed to init parallel-rdp.");
        }
    }

    fps_counter(&mut device.ui);
}

fn fps_counter(ui: &mut ui::Ui) {
    let mut fps_rx = ui.video.fps_rx.take().unwrap();
    let mut vis_rx = ui.video.vis_rx.take().unwrap();
    tokio::spawn(async move {
        loop {
            let mut fps: u32 = 0;
            let mut vis: u32 = 0;
            loop {
                match fps_rx.try_recv() {
                    Ok(_fps_update) => fps += 1,
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty) => break,
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => return,
                }
            }
            loop {
                match vis_rx.try_recv() {
                    Ok(_vis_update) => vis += 1,
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty) => break,
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => return,
                }
            }
            unsafe { rdp_set_fps(fps, vis) };
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
        }
    });
}

pub fn close(ui: &ui::Ui) {
    if !pipeline_cache_disabled() {
        let cache_size = unsafe { rdp_get_pipeline_cache_size() };
        if cache_size > 0 && cache_size <= MAX_PIPELINE_CACHE_BYTES {
            let mut cache_bytes = vec![0u8; cache_size];
            if unsafe { rdp_get_pipeline_cache_data(cache_bytes.as_mut_ptr(), cache_bytes.len()) } {
                let _ = save_pipeline_cache_file(&ui.dirs.cache_dir, &cache_bytes);
            }
        }
    }
    unsafe {
        rdp_close();
        sdl3_sys::video::SDL_DestroyWindow(ui.video.window);
    }
}

pub fn update_screen() {
    unsafe { rdp_update_screen() }
}

pub fn render_frame() {
    unsafe { rdp_render_frame() }
}

pub fn state_size() -> usize {
    unsafe { rdp_state_size() }
}

pub fn save_state(rdp_state: *mut u8) {
    unsafe { rdp_save_state(rdp_state) }
}

pub fn idle() {
    unsafe { rdp_idle() }
}

pub fn load_state(device: &mut device::Device, rdp_state: *const u8, rdp_state_len: usize) {
    let gfx_info = build_gfx_info(device, device.netplay.is_some());
    unsafe {
        rdp_load_state(gfx_info, rdp_state, rdp_state_len);
        for (reg, item) in device.vi.regs.iter().enumerate() {
            rdp_set_vi_register(reg as u32, *item)
        }
    }
}

pub fn pause_loop(ui: &mut ui::Ui, frame_time: f64) {
    let mut paused = true;
    let mut frame_advance = false;
    while paused && !frame_advance {
        std::thread::sleep(std::time::Duration::from_secs_f64(frame_time));
        unsafe { sdl3_sys::events::SDL_PumpEvents() };
        ui::input::get(ui, 0); // to gather hotkey input
        retroachievements::do_idle();
        let callback = unsafe { rdp_check_callback() };
        paused = callback.paused;
        frame_advance = callback.frame_advance;
    }
}

pub fn check_callback(device: &mut device::Device) -> (bool, bool) {
    let mut speed_limiter_toggled = false;
    let callback = unsafe { rdp_check_callback() };
    device.cpu.running = callback.emu_running;
    if device.netplay.is_none() && device.bk2_playback.is_none() {
        if callback.save_state {
            device.ui.savestate.save_state = true;
        } else if callback.load_state {
            device.ui.savestate.load_state = true;
        }
        if callback.load_rewind && device.ui.config.emulation.rewind {
            device.ui.savestate.load_rewind = true;
        }
        if callback.reset_game {
            device.cpu.cop0.regs[device::cop0::COP0_CAUSE_REG] |= device::cop0::COP0_CAUSE_IP4;
            device.cpu.cop0.regs[device::cop0::COP0_CAUSE_REG] &=
                !device::cop0::COP0_CAUSE_EXCCODE_MASK;

            device::events::create_event(
                device,
                device::events::EVENT_TYPE_NMI,
                device.cpu.clock_rate, // 1 second
            );
        }
    }
    if device.netplay.is_none() && device.ui.speed_limiter.enabled != callback.enable_speedlimiter {
        speed_limiter_toggled = true;
        device.ui.speed_limiter.enabled = callback.enable_speedlimiter;
    }

    if device.ui.storage.save_state_slot != callback.save_state_slot {
        onscreen_message(
            &format!("Switching savestate slot to {}", callback.save_state_slot),
            ui::video::MESSAGE_LENGTH_MESSAGE_VERY_SHORT,
        );
        device.ui.storage.save_state_slot = callback.save_state_slot;
        device
            .ui
            .storage
            .paths
            .savestate_file_path
            .set_extension(format!("state{}", callback.save_state_slot));
    }
    if callback.lower_volume {
        ui::audio::lower_audio_volume(&mut device.ui);
    } else if callback.raise_volume {
        ui::audio::raise_audio_volume(&mut device.ui);
    }

    if let Some(netplay) = &mut device.netplay {
        if callback.decrease_input_delay {
            netplay::change_input_delay(netplay, netplay.input_delay.saturating_sub(1));
        } else if callback.increase_input_delay {
            netplay::change_input_delay(netplay, netplay.input_delay + 1);
        }
    } else if let Some(rb) = &mut device.rollback {
        if callback.decrease_input_delay {
            let next = rb.net.input_delay().saturating_sub(1);
            rb.net.set_input_delay(next);
            onscreen_message(
                &format!("Rollback input delay: {next}f"),
                ui::video::MESSAGE_LENGTH_MESSAGE_VERY_SHORT,
            );
        } else if callback.increase_input_delay {
            let next = (rb.net.input_delay() + 1).min(9);
            rb.net.set_input_delay(next);
            onscreen_message(
                &format!("Rollback input delay: {next}f"),
                ui::video::MESSAGE_LENGTH_MESSAGE_VERY_SHORT,
            );
        }
    }
    (speed_limiter_toggled, callback.paused)
}

pub fn set_register(reg: u32, value: u32) {
    unsafe {
        rdp_set_vi_register(reg, value);
    }
}

pub fn process_rdp_list(now: u64) -> u64 {
    unsafe { rdp_process_commands(now) }
}

pub fn translate_rdp_busy_until(old_count: u64, new_count: u64) {
    unsafe { rdp_translate_busy_until(old_count, new_count) }
}

// emulated read: wait if the RDP has queued writes to this range
pub fn check_rdram_read(address: u32, length: u32) {
    unsafe { rdp_check_rdram(address, length, false) }
}

// emulated write: wait if the RDP has queued reads or writes to this range
pub fn check_rdram_write(address: u32, length: u32) {
    unsafe { rdp_check_rdram(address, length, true) }
}

pub fn set_resimulating(resim: bool) {
    unsafe { rdp_set_resimulating(resim) }
}

pub fn save_timing_state() -> RdpTimingState {
    let mut out = unsafe { std::mem::zeroed::<RdpTimingState>() };
    unsafe { rdp_save_timing_state(&mut out) };
    out
}

pub fn load_timing_state(state: &RdpTimingState) {
    unsafe { rdp_load_timing_state(state) };
}

pub fn onscreen_message(message: &str, milliseconds: MESSAGE_LENGTH) {
    unsafe {
        let c_message = std::ffi::CString::new(message).unwrap();
        rdp_onscreen_message(c_message.as_ptr(), milliseconds)
    };
}

pub fn set_rollback_hud(message: Option<&str>) {
    match message {
        Some(msg) if !msg.is_empty() => {
            if let Ok(c_msg) = std::ffi::CString::new(msg) {
                unsafe { rdp_set_rollback_hud(c_msg.as_ptr()) };
            }
        }
        _ => unsafe { rdp_set_rollback_hud(std::ptr::null()) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_cache_envelope_roundtrip_and_corruption() {
        let payload: Vec<u8> = (0..4096u32)
            .map(|i| (i.wrapping_mul(31) & 0xFF) as u8)
            .collect();
        let (encoded, digest) = encode_pipeline_cache(&payload).expect("encode valid");
        assert_eq!(encoded.len(), PIPELINE_CACHE_HEADER_LEN + payload.len());

        let (decoded, decoded_sha) = decode_pipeline_cache(&encoded).expect("decode valid");
        assert_eq!(decoded, payload.as_slice());
        assert_eq!(decoded_sha, digest);

        // Empty payload rejected
        assert!(encode_pipeline_cache(&[]).is_none());

        // Truncated header & truncated payload rejected
        for cut in [0, 1, 4, 15, 47, 48, encoded.len() - 1] {
            assert!(
                decode_pipeline_cache(&encoded[..cut]).is_none(),
                "expected rejection at truncation len={cut}"
            );
        }

        // Trailing garbage rejected
        let mut with_trailing = encoded.clone();
        with_trailing.push(0xAA);
        assert!(decode_pipeline_cache(&with_trailing).is_none());

        // Single-bit flip in magic, version, length, sha256, and payload all rejected
        for pos in [0, 4, 8, 16, 47, 48, encoded.len() / 2, encoded.len() - 1] {
            let mut flipped = encoded.clone();
            flipped[pos] ^= 0x01;
            assert!(
                decode_pipeline_cache(&flipped).is_none(),
                "expected rejection for bit flip at offset {pos}"
            );
        }
    }

    #[test]
    fn pipeline_cache_file_atomic_save_and_corrupt_recovery() {
        let dir =
            std::env::temp_dir().join(format!("greedent64-pcache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        if let Ok(mut g) = LOADED_PIPELINE_CACHE_SHA.lock() {
            *g = None;
        }
        let p1 = b"vulkan-pipeline-cache-payload-v1";
        assert!(save_pipeline_cache_file(&dir, p1));
        let (loaded, _) = load_pipeline_cache_file(&dir).expect("load p1");
        assert_eq!(loaded, p1);

        // Overwrite with updated payload
        let p2 = b"vulkan-pipeline-cache-payload-v2-extended";
        assert!(save_pipeline_cache_file(&dir, p2));
        let (loaded2, _) = load_pipeline_cache_file(&dir).expect("load p2");
        assert_eq!(loaded2, p2);

        // Corrupt on disk -> load cleanly returns None
        let cache_file = dir.join("pipeline_cache.bin");
        let mut raw = std::fs::read(&cache_file).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x80;
        std::fs::write(&cache_file, &raw).unwrap();
        assert!(load_pipeline_cache_file(&dir).is_none());

        // Verify zero leftover .tmp files
        let tmps: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(tmps.is_empty(), "leftover tmp files: {tmps:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
