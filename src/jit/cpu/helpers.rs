//! Runtime C-ABI fallback helpers, DCache coherence utilities, and MIPS block discovery.

use super::{
    BYTE_XOR, CpuJitCtx, DS_NOT_TAKEN, DS_TAKEN, EXIT_CONTINUE, EXIT_EVENT, EXIT_EXCEPTION,
    HALF_XOR, MAX_BLOCK_INSNS, MAX_LOOP_BLOCKS, MEM_LB, MEM_LBU, MEM_LD, MEM_LDC1, MEM_LH, MEM_LHU,
    MEM_LW, MEM_LWC1, MEM_LWU, MEM_SB, MEM_SD, MEM_SDC1, MEM_SH, MEM_SW, MEM_SWC1,
};
use crate::device;
use rustc_hash::FxHashSet;

// ============================================================================
// DCache coherence helpers (keep device.rdram.mem as single source of truth)
// ============================================================================

/// Flush all dirty DCache lines back to RDRAM and invalidate DCache so direct-RDRAM
/// JIT accesses and interpreter/savestate boundaries always observe identical memory.
pub(super) fn flush_and_invalidate_dcache(device: &mut device::Device) {
    let saved_count = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
    for i in 0..512 {
        if device.memory.dcache[i].valid {
            if device.memory.dcache[i].dirty {
                device::cache::dcache_writeback(device, i);
                device.memory.dcache[i].dirty = false;
            }
            device.memory.dcache[i].valid = false;
        }
    }
    device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = saved_count;
}

/// Flush & invalidate a single DCache line (e.g. after an interpreter helper runs LWL/SWL/TLB).
#[inline]
pub(super) fn flush_dcache_line_at(device: &mut device::Device, virt: u64) {
    let idx = device::cache::dcache_line(virt);
    if device.memory.dcache[idx].valid {
        if device.memory.dcache[idx].dirty {
            let saved_count = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
            device::cache::dcache_writeback(device, idx);
            device.memory.dcache[idx].dirty = false;
            device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = saved_count;
        }
        device.memory.dcache[idx].valid = false;
    }
}

#[inline]
pub(super) fn is_memory_opcode(op: u32) -> bool {
    matches!(
        op >> 26,
        26 | 27 | 32..=39 | 40..=47 | 48 | 49 | 52 | 53 | 55 | 56 | 57 | 60 | 61 | 63
    )
}

// ============================================================================
// Runtime helpers called from Cranelift-generated CPU code
// ============================================================================

/// Slow memory fallback: handles KSEG0 stores into compiled code pages, KSEG1/MMIO/TLB
/// loads & stores, and unaligned/OOB accesses. Returns `1` iff the JIT block must exit.
pub(super) extern "C" fn cpu_helper_mem_slow(
    device: *mut device::Device,
    ctx: *mut CpuJitCtx,
    opcode: u32,
    meta: u32,
    instr_pc: u64,
    ds_target: u64,
    after_pc: u64,
) -> u8 {
    let device = unsafe { &mut *device };
    let ctx = unsafe { &mut *ctx };
    let kind = (meta & 0xFF) as u8;
    let ds_tag = ((meta >> 8) & 0xFF) as u8;
    device.cpu.gpr[0] = 0;
    device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;

    let rs = ((opcode >> 21) & 0x1F) as usize;
    let rt = ((opcode >> 16) & 0x1F) as usize;
    let imm = opcode as u16 as i16 as i64 as u64;
    let virt = device.cpu.gpr[rs].wrapping_add(imm);

    let rdram_len = device.rdram.mem.len() as u64;
    let range_mask = !(rdram_len - 1);
    let align_mask: u64 = match kind {
        MEM_LB | MEM_LBU | MEM_SB => 0,
        MEM_LH | MEM_LHU | MEM_SH => 1,
        MEM_LD | MEM_SD | MEM_LDC1 | MEM_SDC1 => 7,
        _ => 3,
    };
    let kseg0_mask = range_mask | align_mask;

    // Fast sub-path: aligned KSEG0 store to a page containing compiled code (possible SMC)
    if (virt & kseg0_mask) == 0xFFFF_FFFF_8000_0000
        && matches!(
            kind,
            MEM_SB | MEM_SH | MEM_SW | MEM_SD | MEM_SWC1 | MEM_SDC1
        )
    {
        let phys = (virt & (rdram_len - 1)) as usize;
        match kind {
            MEM_SB => {
                let off = phys ^ (BYTE_XOR as usize);
                let b = device.cpu.gpr[rt] as u8;
                if device.rdram.mem[off] != b {
                    device.rdram.mem[off] = b;
                    device.jit.invalidate_cpu_word((phys & !3) as u64);
                }
            }
            MEM_SH => {
                let off = phys ^ (HALF_XOR as usize);
                let h = (device.cpu.gpr[rt] as u16).to_ne_bytes();
                if device.rdram.mem[off..off + 2] != h {
                    device.rdram.mem[off..off + 2].copy_from_slice(&h);
                    device.jit.invalidate_cpu_word((phys & !3) as u64);
                }
            }
            MEM_SW | MEM_SWC1 => {
                let w = if kind == MEM_SWC1 {
                    device::cop1::get_fpr_word(device, rt as u32)
                } else {
                    device.cpu.gpr[rt] as u32
                };
                let nb = w.to_ne_bytes();
                if device.rdram.mem[phys..phys + 4] != nb {
                    device.rdram.mem[phys..phys + 4].copy_from_slice(&nb);
                    device.jit.invalidate_cpu_word(phys as u64);
                }
            }
            MEM_SD | MEM_SDC1 => {
                let v = if kind == MEM_SDC1 {
                    device::cop1::get_fpr_dword(device, rt as u32)
                } else {
                    device.cpu.gpr[rt]
                };
                let hi = ((v >> 32) as u32).to_ne_bytes();
                let lo = (v as u32).to_ne_bytes();
                let mut changed = false;
                if device.rdram.mem[phys..phys + 4] != hi {
                    device.rdram.mem[phys..phys + 4].copy_from_slice(&hi);
                    changed = true;
                }
                if device.rdram.mem[phys + 4..phys + 8] != lo {
                    device.rdram.mem[phys + 4..phys + 8].copy_from_slice(&lo);
                    changed = true;
                }
                if changed {
                    device.jit.invalidate_cpu_range(phys as u32, 8);
                }
            }
            _ => unreachable!(),
        }
        if device.jit.cpu_tracking.any_dirty {
            ctx.cycles = ctx.cycles.wrapping_add(1);
            ctx.pc = if after_pc != 0 { after_pc } else { ds_target };
            ctx.exit_reason = if ctx.cycles > ctx.next_event {
                EXIT_EVENT
            } else {
                EXIT_CONTINUE
            };
            return 1;
        }
        return 0;
    }

    // Non-KSEG0 (KSEG1 / MMIO / TLB) or unaligned/OOB KSEG0
    ctx.had_external_io = 1;
    device.cpu.pc = instr_pc;
    device.cpu.pc_phys = instr_pc & 0x1FFF_FFFF;
    device.cpu.branch_state.state = match ds_tag {
        DS_TAKEN => {
            device.cpu.branch_state.pc = ds_target;
            device::cpu::State::DelaySlotTaken
        }
        DS_NOT_TAKEN => device::cpu::State::DelaySlotNotTaken,
        _ => device::cpu::State::Step,
    };

    let prev_next_event = device.cpu.next_event_count;
    match kind {
        MEM_LB => device::cpu_instructions::lb(device, opcode),
        MEM_LBU => device::cpu_instructions::lbu(device, opcode),
        MEM_LH => device::cpu_instructions::lh(device, opcode),
        MEM_LHU => device::cpu_instructions::lhu(device, opcode),
        MEM_LW => device::cpu_instructions::lw(device, opcode),
        MEM_LWU => device::cpu_instructions::lwu(device, opcode),
        MEM_LD => device::cpu_instructions::ld(device, opcode),
        MEM_SB => device::cpu_instructions::sb(device, opcode),
        MEM_SH => device::cpu_instructions::sh(device, opcode),
        MEM_SW => device::cpu_instructions::sw(device, opcode),
        MEM_SD => device::cpu_instructions::sd(device, opcode),
        MEM_LWC1 => device::cop1::lwc1(device, opcode),
        MEM_SWC1 => device::cop1::swc1(device, opcode),
        MEM_LDC1 => device::cop1::ldc1(device, opcode),
        MEM_SDC1 => device::cop1::sdc1(device, opcode),
        _ => unreachable!(),
    }
    device.cpu.gpr[0] = 0;

    // Keep DCache clean if a cached TLB access populated or dirtied a line
    flush_dcache_line_at(device, virt);
    if matches!(kind, MEM_LD | MEM_SD | MEM_LDC1 | MEM_SDC1) {
        flush_dcache_line_at(device, virt.wrapping_add(4));
    }

    if device.cpu.branch_state.state == device::cpu::State::Exception {
        device.cpu.branch_state.state = device::cpu::State::Step;
        ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG].wrapping_add(1);
        ctx.pc = device.cpu.pc;
        ctx.next_event = device.cpu.next_event_count;
        ctx.exit_reason = EXIT_EXCEPTION;
        return 1;
    }

    device.cpu.branch_state.state = device::cpu::State::Step;
    let base_cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
    ctx.cycles = base_cycles;
    ctx.next_event = device.cpu.next_event_count;

    if device.jit.cpu_tracking.any_dirty
        || base_cycles.wrapping_add(1) > ctx.next_event
        || device.cpu.next_event_count != prev_next_event
    {
        ctx.cycles = base_cycles.wrapping_add(1);
        ctx.pc = if after_pc != 0 { after_pc } else { ds_target };
        ctx.exit_reason = if ctx.cycles > ctx.next_event {
            EXIT_EVENT
        } else {
            EXIT_CONTINUE
        };
        return 1;
    }
    0
}

pub(super) extern "C" fn cpu_helper_mtc0(
    device: *mut device::Device,
    ctx: *mut CpuJitCtx,
    opcode: u32,
    instr_pc: u64,
    after_pc: u64,
) -> u8 {
    let device = unsafe { &mut *device };
    let ctx = unsafe { &mut *ctx };
    ctx.had_external_io = 1;
    device.cpu.gpr[0] = 0;
    device.cpu.pc = instr_pc;
    device.cpu.pc_phys = instr_pc & 0x1FFF_FFFF;
    device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
    device.cpu.branch_state.state = device::cpu::State::Step;

    let prev_status = device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG];
    let prev_next_event = device.cpu.next_event_count;
    device.cpu.cop0.instrs[((opcode >> 21) & 0x1F) as usize](device, opcode);

    let base_cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
    ctx.cycles = base_cycles;
    ctx.next_event = device.cpu.next_event_count;
    let new_status = device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG];
    if (prev_status ^ new_status) & (device::cop0::COP0_STATUS_CU1 | device::cop0::COP0_STATUS_FR)
        != 0
        || device.cpu.next_event_count != prev_next_event
        || base_cycles.wrapping_add(1) > ctx.next_event
    {
        ctx.cycles = base_cycles.wrapping_add(1);
        ctx.pc = after_pc;
        ctx.exit_reason = if ctx.cycles > ctx.next_event {
            EXIT_EVENT
        } else {
            EXIT_CONTINUE
        };
        return 1;
    }
    0
}

pub(super) extern "C" fn cpu_helper_exec_op(
    device: *mut device::Device,
    ctx: *mut CpuJitCtx,
    opcode: u32,
    instr_pc: u64,
    ds_tag: u8,
    ds_target: u64,
) -> u8 {
    let device = unsafe { &mut *device };
    let ctx = unsafe { &mut *ctx };
    ctx.had_external_io = 1;
    device.cpu.gpr[0] = 0;
    device.cpu.pc = instr_pc;
    device.cpu.pc_phys = instr_pc & 0x1FFF_FFFF;
    device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
    device.cpu.branch_state.state = match ds_tag {
        DS_TAKEN => {
            device.cpu.branch_state.pc = ds_target;
            device::cpu::State::DelaySlotTaken
        }
        DS_NOT_TAKEN => device::cpu::State::DelaySlotNotTaken,
        _ => device::cpu::State::Step,
    };

    let prev_next_event = device.cpu.next_event_count;
    device::cpu::decode_opcode(device, opcode)(device, opcode);
    device.cpu.gpr[0] = 0;

    if is_memory_opcode(opcode) {
        let rs = ((opcode >> 21) & 0x1F) as usize;
        let imm = opcode as u16 as i16 as i64 as u64;
        let virt = device.cpu.gpr[rs].wrapping_add(imm);
        flush_dcache_line_at(device, virt);
        flush_dcache_line_at(device, virt.wrapping_add(4));
    }

    if device.cpu.branch_state.state == device::cpu::State::Exception {
        device.cpu.branch_state.state = device::cpu::State::Step;
        ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG].wrapping_add(1);
        ctx.pc = device.cpu.pc;
        ctx.next_event = device.cpu.next_event_count;
        ctx.exit_reason = EXIT_EXCEPTION;
        return 1;
    }

    device.cpu.branch_state.state = device::cpu::State::Step;
    ctx.cycles = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
    ctx.next_event = device.cpu.next_event_count;
    if device.jit.cpu_tracking.any_dirty
        || ctx.cycles > ctx.next_event
        || device.cpu.next_event_count != prev_next_event
    {
        return 2;
    }
    0
}

pub(super) extern "C" fn cpu_helper_div(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    let dividend = rs_val as i32 as i64;
    let divisor = rt_val as i32 as i64;
    if divisor == 0 {
        device.cpu.lo = if dividend >= 0 { u64::MAX } else { 1 };
        device.cpu.hi = dividend as u64;
    } else if dividend == i32::MIN as i64 && divisor == -1 {
        device.cpu.lo = i32::MIN as i64 as u64;
        device.cpu.hi = 0;
    } else {
        device.cpu.lo = (dividend / divisor) as i32 as i64 as u64;
        device.cpu.hi = (dividend % divisor) as i32 as i64 as u64;
    }
}

pub(super) extern "C" fn cpu_helper_divu(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    let dividend = rs_val as u32 as u64;
    let divisor = rt_val as u32 as u64;
    if let Some(q) = dividend.checked_div(divisor) {
        device.cpu.lo = q as i32 as i64 as u64;
        device.cpu.hi = (dividend % divisor) as i32 as i64 as u64;
    } else {
        device.cpu.lo = u64::MAX;
        device.cpu.hi = dividend as i32 as i64 as u64;
    }
}

pub(super) extern "C" fn cpu_helper_dmult(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    let prod = (rs_val as i64 as i128).wrapping_mul(rt_val as i64 as i128);
    device.cpu.lo = prod as u64;
    device.cpu.hi = (prod >> 64) as u64;
}

pub(super) extern "C" fn cpu_helper_dmultu(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    let prod = (rs_val as u128).wrapping_mul(rt_val as u128);
    device.cpu.lo = prod as u64;
    device.cpu.hi = (prod >> 64) as u64;
}

pub(super) extern "C" fn cpu_helper_ddiv(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    let dividend = rs_val as i64;
    let divisor = rt_val as i64;
    if divisor == 0 {
        device.cpu.lo = if dividend >= 0 { u64::MAX } else { 1 };
        device.cpu.hi = dividend as u64;
    } else if dividend == i64::MIN && divisor == -1 {
        device.cpu.lo = i64::MIN as u64;
        device.cpu.hi = 0;
    } else {
        device.cpu.lo = dividend.wrapping_div(divisor) as u64;
        device.cpu.hi = dividend.wrapping_rem(divisor) as u64;
    }
}

pub(super) extern "C" fn cpu_helper_ddivu(device: *mut device::Device, rs_val: u64, rt_val: u64) {
    let device = unsafe { &mut *device };
    if let Some(q) = rs_val.checked_div(rt_val) {
        device.cpu.lo = q;
        device.cpu.hi = rs_val % rt_val;
    } else {
        device.cpu.lo = u64::MAX;
        device.cpu.hi = rs_val;
    }
}

// ============================================================================
// MIPS instruction classification & compact block/loop discovery
// ============================================================================

#[inline]
pub(super) fn read_rdram_word(rdram: &[u8], phys: u64) -> u32 {
    let off = (phys as usize) & device::rdram::RDRAM_MASK;
    if off + 4 <= rdram.len() {
        u32::from_ne_bytes(rdram[off..off + 4].try_into().unwrap())
    } else {
        0
    }
}

pub(super) fn is_branch_or_jump(op: u32) -> bool {
    match op >> 26 {
        0 => matches!(op & 0x3F, 8 | 9),
        1 => matches!((op >> 16) & 0x1F, 0 | 1 | 2 | 3 | 16 | 17 | 18 | 19),
        2..=7 | 20..=23 => true,
        17 => ((op >> 21) & 0x1F) == 8,
        _ => false,
    }
}

pub(super) fn is_branch_likely(op: u32) -> bool {
    match op >> 26 {
        1 => matches!((op >> 16) & 0x1F, 2 | 3 | 18 | 19),
        20..=23 => true,
        17 => ((op >> 21) & 0x1F) == 8 && ((op >> 16) & 3) >= 2,
        _ => false,
    }
}

fn is_unconditional_branch(op: u32) -> bool {
    match op >> 26 {
        0 => matches!(op & 0x3F, 8 | 9),
        2 | 3 => true,
        4 => ((op >> 21) & 0x1F) == ((op >> 16) & 0x1F),
        _ => false,
    }
}

pub(super) fn is_block_exit_to_interp(op: u32) -> bool {
    match op >> 26 {
        0 => matches!(op & 0x3F, 12 | 13 | 48..=54),
        1 => matches!((op >> 16) & 0x1F, 8..=14),
        16 => {
            let rs = (op >> 21) & 0x1F;
            rs != 0 && rs != 4
        }
        18 | 19 => true,
        47 => !matches!((op >> 16) & 0x1F, 0x01 | 0x11 | 0x15 | 0x19),
        _ => false,
    }
}

fn is_cop1_op(op: u32) -> bool {
    matches!(op >> 26, 17 | 49 | 53 | 57 | 61)
}

pub(super) fn is_unsafe_delay_slot(op: u32) -> bool {
    if is_branch_or_jump(op) || is_block_exit_to_interp(op) || matches!(op >> 26, 16 | 47) {
        return true;
    }
    match op >> 26 {
        8 | 24 => true,
        0 => matches!(op & 0x3F, 32 | 34 | 44 | 46),
        _ => false,
    }
}

pub(super) fn branch_target_u64(pc: u64, op: u32) -> Option<u64> {
    match op >> 26 {
        2 | 3 => {
            let next = pc.wrapping_add(4);
            Some((next & 0xFFFF_FFFF_F000_0000) | (((op & 0x03FF_FFFF) as u64) << 2))
        }
        1 | 4..=7 | 20..=23 | 17 => {
            let imm = (op as u16 as i16 as i64) << 2;
            Some(pc.wrapping_add(4).wrapping_add(imm as u64))
        }
        _ => None,
    }
}

/// True iff `op` is emitted purely inline with zero possibility of early block exit or exception.
pub(super) fn op_is_pure_inline(op: u32) -> bool {
    if op == 0 {
        return true;
    }
    match op >> 26 {
        0 => matches!(
            op & 0x3F,
            0 | 2 | 3 | 4 | 6 | 7 | 15..=20 | 22..=31 | 33 | 35..=39 | 42 | 43 | 45 | 47 | 56 | 58 | 59 | 60 | 62 | 63
        ),
        9..=15 | 25 => true,
        17 => {
            let fmt = (op >> 21) & 0x1F;
            let funct = op & 0x3F;
            match fmt {
                0 | 1 | 4 | 5 => true,
                16 => matches!(funct, 0..=15 | 33 | 48..=63),
                17 => matches!(funct, 0..=15 | 32 | 48..=63),
                20 | 21 => matches!(funct, 32 | 33),
                _ => false,
            }
        }
        _ => false,
    }
}

/// Discover a compact single basic block (or tight intra-page loop <= 4 blocks, <= 128 bytes span).
/// Never overlaps neighboring already-compiled blocks unless forming a tight self-contained loop.
pub(super) fn discover_block_or_loop(rdram: &[u8], entry_pc: u64) -> (Vec<u64>, bool) {
    let page_base = entry_pc & !0xFFF;
    let mut leaders = FxHashSet::default();
    let mut order = Vec::new();
    let mut queue = std::collections::VecDeque::new();
    leaders.insert(entry_pc);
    queue.push_back(entry_pc);

    let mut uses_cop1 = false;

    while let Some(start_pc) = queue.pop_front() {
        order.push(start_pc);
        let mut pc = start_pc;
        let mut count = 0;
        while count < MAX_BLOCK_INSNS {
            if (pc & !0xFFF) != page_base {
                break;
            }
            let op = read_rdram_word(rdram, pc & 0x1FFF_FFFF);
            if is_block_exit_to_interp(op) {
                break;
            }
            if is_cop1_op(op) {
                uses_cop1 = true;
            }
            if is_branch_or_jump(op) {
                let ds_pc = pc.wrapping_add(4);
                if (ds_pc & !0xFFF) == page_base {
                    let ds_op = read_rdram_word(rdram, ds_pc & 0x1FFF_FFFF);
                    if !is_unsafe_delay_slot(ds_op) {
                        if is_cop1_op(ds_op) {
                            uses_cop1 = true;
                        }
                        // Expand tight intra-page loops and short diamonds (<= 256 bytes)
                        // so hot inner loops and small conditionals stay inside 1 Cranelift fn.
                        if let Some(target) = branch_target_u64(pc, op)
                            && target >= entry_pc
                            && target <= pc
                            && pc.wrapping_sub(target) <= 256
                            && (target & !0xFFF) == page_base
                            && leaders.len() < MAX_LOOP_BLOCKS
                            && leaders.insert(target)
                        {
                            queue.push_back(target);
                        }
                        if !is_unconditional_branch(op) {
                            let fall = pc.wrapping_add(8);
                            if fall < entry_pc.wrapping_add(256)
                                && (fall & !0xFFF) == page_base
                                && leaders.len() < MAX_LOOP_BLOCKS
                                && let Some(target) = branch_target_u64(pc, op)
                                && target > fall
                                && target.wrapping_sub(entry_pc) <= 192
                                && (target & !0xFFF) == page_base
                                && leaders.len() + 2 <= MAX_LOOP_BLOCKS
                            {
                                if leaders.insert(fall) {
                                    queue.push_back(fall);
                                }
                                if leaders.insert(target) {
                                    queue.push_back(target);
                                }
                            }
                        }
                    }
                }
                break;
            }
            count += 1;
            let next_pc = pc.wrapping_add(4);
            if leaders.contains(&next_pc) {
                break;
            }
            pc = next_pc;
        }
    }
    order.sort_unstable();
    (order, uses_cop1)
}
