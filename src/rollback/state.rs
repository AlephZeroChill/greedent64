//! Lightweight non-RDRAM guest state snapshot (~45 KiB) for sub-40µs rollback save/restore.
//!
//! Captures all deterministic CPU, COP0/COP1/COP2, RSP (DMEM/IMEM + regs), RDP timing state,
//! compact I/D-cache state (omitting 32 KiB pre-decoded ICache fn-ptr tables and re-decoding
//! only changed valid lines), MI/VI/AI/PI/SI/RI/PIF/Cart/RNG registers, and cartridge saves
//! without cloning 4–8 MiB of RDRAM (handled by [`super::mem::RdramDeltaTracker`]), without
//! cloning static instruction/lookup tables or 24 KiB pre-decoded RSP IMEM tables (re-decoded
//! only if IMEM bytes differ), and without draining Vulkan.

use crate::{device, ui};
#[cfg(target_arch = "aarch64")]
use device::__m128i;
use rand::rngs::Xoshiro256PlusPlus;
use rustc_hash::FxHashMap;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::__m128i;

struct CpuState {
    cop0_reg_latch: u64,
    cop0_regs: [u64; device::cop0::COP0_REGS_COUNT],
    cop0_tlb_lut_r: FxHashMap<u64, device::tlb::TlbLut>,
    cop0_tlb_lut_w: FxHashMap<u64, device::tlb::TlbLut>,
    cop0_tlb_entries: [device::tlb::TlbEntry; 32],
    cop0_is_event: bool,
    cop1_fcr0: u32,
    cop1_fcr31: u32,
    cop1_fgr: [u64; 32],
    cop2_reg_latch: u64,
    branch_state: device::cpu::BranchState,
    gpr: [u64; 32],
    pc: u64,
    pc_phys: u64,
    lo: u64,
    hi: u64,
    running: bool,
    llbit: bool,
    overclock: bool,
    clock_rate: u64,
    events: [device::events::Event; device::events::EVENT_TYPE_COUNT],
    next_event_count: u64,
    next_event: usize,
}

impl CpuState {
    fn from_cpu(cpu: &device::cpu::Cpu) -> Self {
        Self {
            cop0_reg_latch: cpu.cop0.reg_latch,
            cop0_regs: cpu.cop0.regs,
            cop0_tlb_lut_r: cpu.cop0.tlb_lut_r.clone(),
            cop0_tlb_lut_w: cpu.cop0.tlb_lut_w.clone(),
            cop0_tlb_entries: cpu.cop0.tlb_entries,
            cop0_is_event: cpu.cop0.is_event,
            cop1_fcr0: cpu.cop1.fcr0,
            cop1_fcr31: cpu.cop1.fcr31,
            cop1_fgr: cpu.cop1.fgr,
            cop2_reg_latch: cpu.cop2.reg_latch,
            branch_state: cpu.branch_state.clone(),
            gpr: cpu.gpr,
            pc: cpu.pc,
            pc_phys: cpu.pc_phys,
            lo: cpu.lo,
            hi: cpu.hi,
            running: cpu.running,
            llbit: cpu.llbit,
            overclock: cpu.overclock,
            clock_rate: cpu.clock_rate,
            events: cpu.events,
            next_event_count: cpu.next_event_count,
            next_event: cpu.next_event,
        }
    }

    fn capture_from(&mut self, cpu: &device::cpu::Cpu) {
        self.cop0_reg_latch = cpu.cop0.reg_latch;
        self.cop0_regs = cpu.cop0.regs;
        if !cpu.cop0.tlb_lut_r.is_empty() || !self.cop0_tlb_lut_r.is_empty() {
            self.cop0_tlb_lut_r.clone_from(&cpu.cop0.tlb_lut_r);
        }
        if !cpu.cop0.tlb_lut_w.is_empty() || !self.cop0_tlb_lut_w.is_empty() {
            self.cop0_tlb_lut_w.clone_from(&cpu.cop0.tlb_lut_w);
        }
        self.cop0_tlb_entries = cpu.cop0.tlb_entries;
        self.cop0_is_event = cpu.cop0.is_event;
        self.cop1_fcr0 = cpu.cop1.fcr0;
        self.cop1_fcr31 = cpu.cop1.fcr31;
        self.cop1_fgr = cpu.cop1.fgr;
        self.cop2_reg_latch = cpu.cop2.reg_latch;
        self.branch_state.clone_from(&cpu.branch_state);
        self.gpr = cpu.gpr;
        self.pc = cpu.pc;
        self.pc_phys = cpu.pc_phys;
        self.lo = cpu.lo;
        self.hi = cpu.hi;
        self.running = cpu.running;
        self.llbit = cpu.llbit;
        self.overclock = cpu.overclock;
        self.clock_rate = cpu.clock_rate;
        self.events = cpu.events;
        self.next_event_count = cpu.next_event_count;
        self.next_event = cpu.next_event;
    }

    fn restore_into(&self, cpu: &mut device::cpu::Cpu) {
        cpu.cop0.reg_latch = self.cop0_reg_latch;
        cpu.cop0.regs = self.cop0_regs;
        if !self.cop0_tlb_lut_r.is_empty() || !cpu.cop0.tlb_lut_r.is_empty() {
            cpu.cop0.tlb_lut_r.clone_from(&self.cop0_tlb_lut_r);
            cpu.cop0.tlb_cache_r = Default::default();
        }
        if !self.cop0_tlb_lut_w.is_empty() || !cpu.cop0.tlb_lut_w.is_empty() {
            cpu.cop0.tlb_lut_w.clone_from(&self.cop0_tlb_lut_w);
            cpu.cop0.tlb_cache_w = Default::default();
        }
        cpu.cop0.tlb_entries = self.cop0_tlb_entries;
        cpu.cop0.is_event = self.cop0_is_event;
        cpu.cop1.fcr0 = self.cop1_fcr0;
        cpu.cop1.fcr31 = self.cop1_fcr31;
        cpu.cop1.fgr = self.cop1_fgr;
        cpu.cop2.reg_latch = self.cop2_reg_latch;
        cpu.branch_state.clone_from(&self.branch_state);
        cpu.gpr = self.gpr;
        cpu.pc = self.pc;
        cpu.pc_phys = self.pc_phys;
        cpu.lo = self.lo;
        cpu.hi = self.hi;
        cpu.running = self.running;
        cpu.llbit = self.llbit;
        cpu.overclock = self.overclock;
        cpu.clock_rate = self.clock_rate;
        cpu.events = self.events;
        cpu.next_event_count = self.next_event_count;
        cpu.next_event = self.next_event;
    }
}

pub(crate) struct RspMutableState {
    last_instruction_type: device::rsp_cpu::InstructionType,
    instruction_type: device::rsp_cpu::InstructionType,
    pipeline_full: bool,
    branch_state: device::rsp_cpu::BranchState,
    broken: bool,
    running: bool,
    sync_point: bool,
    cycle_counter: u64,
    gpr: [u32; 32],
    vpr: [__m128i; 32],
    vcol: __m128i,
    vcoh: __m128i,
    vccl: __m128i,
    vcch: __m128i,
    vce: __m128i,
    accl: __m128i,
    accm: __m128i,
    acch: __m128i,
    divdp: bool,
    divin: i16,
    divout: i16,
    regs: [u32; device::rsp_interface::SP_REGS_COUNT],
    regs2: [u32; device::rsp_interface::SP_REGS2_COUNT],
    mem: [u8; 0x2000],
    fifo: [device::rsp_interface::RspDma; 2],
    last_status_value: Option<u32>,
    run_after_dma: bool,
    pending_status: u32,
}

impl RspMutableState {
    pub(crate) fn from_rsp(rsp: &device::rsp_interface::Rsp) -> Self {
        Self {
            last_instruction_type: rsp.cpu.last_instruction_type,
            instruction_type: rsp.cpu.instruction_type,
            pipeline_full: rsp.cpu.pipeline_full,
            branch_state: rsp.cpu.branch_state.clone(),
            broken: rsp.cpu.broken,
            running: rsp.cpu.running,
            sync_point: rsp.cpu.sync_point,
            cycle_counter: rsp.cpu.cycle_counter,
            gpr: rsp.cpu.gpr,
            vpr: rsp.cpu.vpr,
            vcol: rsp.cpu.vcol,
            vcoh: rsp.cpu.vcoh,
            vccl: rsp.cpu.vccl,
            vcch: rsp.cpu.vcch,
            vce: rsp.cpu.vce,
            accl: rsp.cpu.accl,
            accm: rsp.cpu.accm,
            acch: rsp.cpu.acch,
            divdp: rsp.cpu.divdp,
            divin: rsp.cpu.divin,
            divout: rsp.cpu.divout,
            regs: rsp.regs,
            regs2: rsp.regs2,
            mem: rsp.mem,
            fifo: rsp.fifo,
            last_status_value: rsp.last_status_value,
            run_after_dma: rsp.run_after_dma,
            pending_status: rsp.pending_status,
        }
    }

    fn capture_from(&mut self, rsp: &device::rsp_interface::Rsp) {
        self.last_instruction_type = rsp.cpu.last_instruction_type;
        self.instruction_type = rsp.cpu.instruction_type;
        self.pipeline_full = rsp.cpu.pipeline_full;
        self.branch_state.clone_from(&rsp.cpu.branch_state);
        self.broken = rsp.cpu.broken;
        self.running = rsp.cpu.running;
        self.sync_point = rsp.cpu.sync_point;
        self.cycle_counter = rsp.cpu.cycle_counter;
        self.gpr = rsp.cpu.gpr;
        self.vpr = rsp.cpu.vpr;
        self.vcol = rsp.cpu.vcol;
        self.vcoh = rsp.cpu.vcoh;
        self.vccl = rsp.cpu.vccl;
        self.vcch = rsp.cpu.vcch;
        self.vce = rsp.cpu.vce;
        self.accl = rsp.cpu.accl;
        self.accm = rsp.cpu.accm;
        self.acch = rsp.cpu.acch;
        self.divdp = rsp.cpu.divdp;
        self.divin = rsp.cpu.divin;
        self.divout = rsp.cpu.divout;
        self.regs = rsp.regs;
        self.regs2 = rsp.regs2;
        self.mem = rsp.mem;
        self.fifo = rsp.fifo;
        self.last_status_value = rsp.last_status_value;
        self.run_after_dma = rsp.run_after_dma;
        self.pending_status = rsp.pending_status;
    }

    /// Restores RSP mutable state and returns `true` if IMEM bytes differed (caller should
    /// re-decode `rsp.cpu.instructions` and invalidate RSP JIT).
    pub(crate) fn restore_into(&self, device: &mut device::Device) -> bool {
        let imem_changed = device.rsp.mem[0x1000..0x2000] != self.mem[0x1000..0x2000];
        let rsp = &mut device.rsp;
        rsp.cpu.last_instruction_type = self.last_instruction_type;
        rsp.cpu.instruction_type = self.instruction_type;
        rsp.cpu.pipeline_full = self.pipeline_full;
        rsp.cpu.branch_state.clone_from(&self.branch_state);
        rsp.cpu.broken = self.broken;
        rsp.cpu.running = self.running;
        rsp.cpu.sync_point = self.sync_point;
        rsp.cpu.cycle_counter = self.cycle_counter;
        rsp.cpu.gpr = self.gpr;
        rsp.cpu.vpr = self.vpr;
        rsp.cpu.vcol = self.vcol;
        rsp.cpu.vcoh = self.vcoh;
        rsp.cpu.vccl = self.vccl;
        rsp.cpu.vcch = self.vcch;
        rsp.cpu.vce = self.vce;
        rsp.cpu.accl = self.accl;
        rsp.cpu.accm = self.accm;
        rsp.cpu.acch = self.acch;
        rsp.cpu.divdp = self.divdp;
        rsp.cpu.divin = self.divin;
        rsp.cpu.divout = self.divout;
        rsp.regs = self.regs;
        rsp.regs2 = self.regs2;
        rsp.mem = self.mem;
        rsp.fifo = self.fifo;
        rsp.last_status_value = self.last_status_value;
        rsp.run_after_dma = self.run_after_dma;
        rsp.pending_status = self.pending_status;
        if imem_changed {
            for i in 0..0x1000 / 4 {
                let off = 0x1000 + i * 4;
                let data = u32::from_be_bytes(device.rsp.mem[off..off + 4].try_into().unwrap());
                device.rsp.cpu.instructions[i] = device::rsp_cpu::decode_opcode(device, data);
            }
            device.jit.invalidate_rsp();
        }
        imem_changed
    }
}

#[derive(Copy, Clone)]
struct ICacheLineData {
    valid: bool,
    tag: u32,
    index: u16,
    words: [u32; 8],
}

impl ICacheLineData {
    #[inline(always)]
    fn from_line(line: &device::cache::ICache) -> Self {
        Self {
            valid: line.valid,
            tag: line.tag,
            index: line.index,
            words: line.words,
        }
    }
}

struct CacheState {
    icache: [ICacheLineData; 512],
    dcache: [device::cache::DCache; 512],
}

impl CacheState {
    fn from_memory(mem: &device::memory::Memory) -> Box<Self> {
        let icache = std::array::from_fn(|i| ICacheLineData::from_line(&mem.icache[i]));
        Box::new(Self {
            icache,
            dcache: mem.dcache,
        })
    }

    fn capture_from(&mut self, mem: &device::memory::Memory) {
        for (dst, src) in self.icache.iter_mut().zip(mem.icache.iter()) {
            *dst = ICacheLineData::from_line(src);
        }
        self.dcache = mem.dcache;
    }

    fn restore_into(&self, device: &mut device::Device) {
        for (i, src) in self.icache.iter().enumerate() {
            let dst = &mut device.memory.icache[i];
            let needs_decode = src.valid && (!dst.valid || dst.words != src.words);
            dst.valid = src.valid;
            dst.tag = src.tag;
            dst.index = src.index;
            dst.words = src.words;
            if needs_decode {
                for j in 0..8 {
                    let word = src.words[j];
                    device.memory.icache[i].instruction[j] =
                        device::cpu::decode_opcode(device, word);
                }
            }
        }
        device.memory.dcache = self.dcache;
    }
}

pub struct CoreSnapshot {
    pub snap_id: u64,
    pub frame: i32,
    pub core_hash: u64,
    rng: Xoshiro256PlusPlus,
    cpu: CpuState,
    pif_ram: [u8; device::pif::PIF_RAM_SIZE],
    pif_channels: [device::pif::PifChannel; 5],
    caches: Box<CacheState>,
    cart: device::cart::Cart,
    rsp: RspMutableState,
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
        let caches = CacheState::from_memory(&device.memory);
        Self {
            snap_id,
            frame,
            core_hash,
            rng: device.rng.clone(),
            cpu: CpuState::from_cpu(&device.cpu),
            pif_ram: device.pif.ram,
            pif_channels: device.pif.channels,
            caches,
            cart,
            rsp: RspMutableState::from_rsp(&device.rsp),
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
        self.cpu.capture_from(&device.cpu);
        self.pif_ram = device.pif.ram;
        self.pif_channels = device.pif.channels;
        self.caches.capture_from(&device.memory);
        self.cart.clone_state_from(&device.cart);
        self.rsp.capture_from(&device.rsp);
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

        device.rng.clone_from(&self.rng);
        self.cpu.restore_into(&mut device.cpu);
        device.pif.ram = self.pif_ram;
        device.pif.channels = self.pif_channels;
        self.caches.restore_into(device);
        device.cart.clone_state_from(&self.cart);
        self.rsp.restore_into(device);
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
    for &b in &device.pif.ram {
        mix64(&mut h, b as u64);
    }
    h
}
