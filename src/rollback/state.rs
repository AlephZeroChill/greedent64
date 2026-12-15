//! Lightweight non-RDRAM guest state snapshot (~25 KiB) for sub-50µs rollback save/restore.
//!
//! Captures all deterministic CPU, COP0/COP1, RSP (DMEM/IMEM + regs + pre-decoded IMEM),
//! RDP timing state, MI/VI/AI/PI/SI/RI/PIF/Cart/RNG registers, and cartridge saves without
//! cloning 4–8 MiB of RDRAM (handled by [`super::mem::RdramDeltaTracker`]), without cloning
//! 260 KiB of static memory-map/cache tables, and without draining Vulkan (`ui::video::idle`).

use crate::{device, ui};
use rand::rngs::Xoshiro256PlusPlus;

pub struct CoreSnapshot {
    pub snap_id: u64,
    pub frame: i32,
    pub core_hash: u64,
    rng: Xoshiro256PlusPlus,
    cpu: device::cpu::Cpu,
    pif_ram: [u8; device::pif::PIF_RAM_SIZE],
    pif_channels: [device::pif::PifChannel; 5],
    icache: [device::cache::ICache; 512],
    dcache: [device::cache::DCache; 512],
    cart: device::cart::Cart,
    rsp: device::rsp_interface::Rsp,
    rdp: device::rdp::Rdp,
    rdp_timing: ui::video::RdpTimingState,
    rdram_regs: [[u32; device::rdram::RDRAM_REGS_COUNT]; 4],
    mi: device::mi::Mi,
    pi: device::pi::Pi,
    vi: device::vi::Vi,
    ai: device::ai::Ai,
    si: device::si::Si,
    ri: device::ri::Ri,
    saves: ui::storage::Saves,
    fcr31_flush_mode: u32,
}

impl CoreSnapshot {
    pub fn from_device(device: &device::Device, snap_id: u64, frame: i32) -> Self {
        let cart = device::cart::Cart {
            rom: Vec::new(),
            is_viewer_buffer: device.cart.is_viewer_buffer.clone(),
            pal: device.cart.pal,
            latch: device.cart.latch,
            cic_seed: device.cart.cic_seed,
            rtc: device.cart.rtc.clone(),
            sc64: device.cart.sc64.clone(),
            flashram: device.cart.flashram.clone(),
            rtc_timestamp: device.cart.rtc_timestamp,
        };
        let mut saves = ui::storage::Saves::default();
        saves.copy_from(&device.ui.storage.saves);
        let rdp_timing = ui::video::save_timing_state();
        let core_hash = compute_core_hash(device, &rdp_timing);
        Self {
            snap_id,
            frame,
            core_hash,
            rng: device.rng.clone(),
            cpu: device.cpu.clone(),
            pif_ram: device.pif.ram,
            pif_channels: device.pif.channels,
            icache: device.memory.icache,
            dcache: device.memory.dcache,
            cart,
            rsp: device.rsp.clone(),
            rdp: device.rdp.clone(),
            rdp_timing,
            rdram_regs: device.rdram.regs,
            mi: device.mi.clone(),
            pi: device.pi.clone(),
            vi: device.vi.clone(),
            ai: device.ai.clone(),
            si: device.si.clone(),
            ri: device.ri.clone(),
            saves,
            fcr31_flush_mode: device.cpu.cop1.fcr31 & (1 << 24),
        }
    }

    pub fn capture_from(&mut self, device: &device::Device, snap_id: u64, frame: i32) {
        self.snap_id = snap_id;
        self.frame = frame;
        self.rng.clone_from(&device.rng);
        self.cpu.clone_from(&device.cpu);
        self.pif_ram = device.pif.ram;
        self.pif_channels = device.pif.channels;
        self.icache = device.memory.icache;
        self.dcache = device.memory.dcache;
        self.cart.clone_state_from(&device.cart);
        self.rsp.clone_from(&device.rsp);
        self.rdp.clone_from(&device.rdp);
        self.rdp_timing = ui::video::save_timing_state();
        self.rdram_regs = device.rdram.regs;
        self.mi.clone_from(&device.mi);
        self.pi.clone_from(&device.pi);
        self.vi.clone_from(&device.vi);
        self.ai.clone_from(&device.ai);
        self.si.clone_from(&device.si);
        self.ri.clone_from(&device.ri);
        self.saves.copy_from(&device.ui.storage.saves);
        self.fcr31_flush_mode = device.cpu.cop1.fcr31 & (1 << 24);
        self.core_hash = compute_core_hash(device, &self.rdp_timing);
    }

    pub fn restore_into(&self, device: &mut device::Device) {
        let prev_init_mode =
            device.mi.regs[device::mi::MI_INIT_MODE_REG] & device::mi::MI_INIT_MODE;
        let prev_flush = device.cpu.cop1.fcr31 & (1 << 24);
        let imem_changed = device.rsp.mem[0x1000..0x2000] != self.rsp.mem[0x1000..0x2000];

        device.rng.clone_from(&self.rng);
        device.cpu.clone_from(&self.cpu);
        device.pif.ram = self.pif_ram;
        device.pif.channels = self.pif_channels;
        device.memory.icache = self.icache;
        device.memory.dcache = self.dcache;
        device.cart.clone_state_from(&self.cart);
        device.rsp.clone_from(&self.rsp);
        device.rdp.clone_from(&self.rdp);
        device.rdram.regs = self.rdram_regs;
        device.mi.clone_from(&self.mi);
        device.pi.clone_from(&self.pi);
        device.vi.clone_from(&self.vi);
        device.ai.clone_from(&self.ai);
        device.si.clone_from(&self.si);
        device.ri.clone_from(&self.ri);
        device.ui.storage.saves.copy_from(&self.saves);

        // Only update the RDRAM write handler if MI_INIT_MODE actually toggled.
        let new_init_mode = device.mi.regs[device::mi::MI_INIT_MODE_REG] & device::mi::MI_INIT_MODE;
        if new_init_mode != prev_init_mode {
            if new_init_mode != 0 {
                device::rdram::set_write_handler(device, device::rdram::write_mem_repeat);
            } else {
                device::rdram::set_write_handler(device, device::rdram::write_mem);
            }
        }
        if self.fcr31_flush_mode != prev_flush {
            device::cop1::set_host_flush_mode(device);
        }

        ui::video::load_timing_state(&self.rdp_timing);

        // Only invalidate RSP JIT if IMEM bytes actually differed; CPU JIT code pages are
        // invalidated on-demand by `RdramDeltaTracker::restore` ONLY if a restored granule
        // overlaps compiled code words (zero overhead on same-stage rollbacks!).
        if imem_changed {
            device.jit.invalidate_rsp();
        }
    }
}

#[inline(always)]
fn mix64(acc: &mut u64, v: u64) {
    *acc ^= v.wrapping_mul(0x94d0_49bb_1331_11eb);
    *acc = acc.rotate_left(27).wrapping_mul(0x2545_f491_4f6c_dd1d);
}

/// Fast deterministic 64-bit hash of all architectural non-RDRAM guest registers.
pub fn compute_core_hash(device: &device::Device, rdp_timing: &ui::video::RdpTimingState) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    mix64(&mut h, device.cpu.pc);
    mix64(&mut h, device.cpu.hi);
    mix64(&mut h, device.cpu.lo);
    mix64(&mut h, device.cpu.llbit as u64);
    mix64(&mut h, device.cpu.next_event_count);
    for &r in &device.cpu.gpr {
        mix64(&mut h, r);
    }
    for &r in &device.cpu.cop0.regs {
        mix64(&mut h, r);
    }
    for &f in &device.cpu.cop1.fgr {
        mix64(&mut h, f);
    }
    mix64(&mut h, device.cpu.cop1.fcr31 as u64);
    for &r in &device.rsp.regs {
        mix64(&mut h, r as u64);
    }
    for &r in &device.rsp.cpu.gpr {
        mix64(&mut h, r as u64);
    }
    for &r in &device.rdp.regs_dpc {
        mix64(&mut h, r as u64);
    }
    mix64(&mut h, rdp_timing.busy_until);
    for &r in &device.mi.regs {
        mix64(&mut h, r as u64);
    }
    for &r in &device.vi.regs {
        mix64(&mut h, r as u64);
    }
    for &r in &device.ai.regs {
        mix64(&mut h, r as u64);
    }
    for &r in &device.pi.regs {
        mix64(&mut h, r as u64);
    }
    for &r in &device.si.regs {
        mix64(&mut h, r as u64);
    }
    for c in device.pif.ram.as_chunks::<8>().0 {
        mix64(&mut h, u64::from_le_bytes(*c));
    }
    for c in device.rsp.mem[..0x1000].as_chunks::<8>().0 {
        mix64(&mut h, u64::from_le_bytes(*c));
    }
    h
}
