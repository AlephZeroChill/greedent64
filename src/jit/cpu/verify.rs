//! Architectural lockstep differential verifier (`GOPHER64_VERIFY_CPU_JIT=1`).

use super::helpers::{
    discover_block_or_loop, flush_and_invalidate_dcache, is_branch_or_jump, read_rdram_word,
};
use super::{
    CpuJit, CpuJitCtx, EXIT_COLD_BLOCK, EXIT_CONTINUE, EXIT_EVENT, EXIT_EXCEPTION,
    EXIT_INTERP_STEP, MAX_BLOCK_INSNS, step_cpu_interpreter_one,
};
use crate::device;

pub(super) fn run_verified(device: &mut device::Device) {
    flush_and_invalidate_dcache(device);

    let mut jit = device
        .jit
        .cpu
        .take()
        .unwrap_or_else(|| Box::new(CpuJit::new(true)));

    device.cpu.running = true;
    let rdram_limit = device.rdram.mem.len() as u64;
    let rdram_ptr = device.rdram.mem.as_mut_ptr();
    let trampoline = jit.trampoline;
    let mut verified_blocks: u64 = 0;
    let mut total_blocks: u64 = 0;

    while device.cpu.running {
        if device.jit.cpu_tracking.any_dirty {
            let was_verify_all = device.jit.cpu_tracking.verify_all;
            jit.flush_dirty(&device.rdram.mem, &mut device.jit.cpu_tracking);
            device.jit.cpu_tracking.any_dirty = false;
            if was_verify_all {
                flush_and_invalidate_dcache(device);
            }
        }

        let pc = device.cpu.pc;
        let phys = pc & 0x1FFF_FFFF;
        if (pc & 0xFFFF_FFFF_FF00_0000) != 0xFFFF_FFFF_8000_0000
            || (pc & 3) != 0
            || phys >= rdram_limit
            || device.cpu.branch_state.state != device::cpu::State::Step
        {
            step_cpu_interpreter_one(device);
            continue;
        }

        let fr_mode = (device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG]
            & device::cop0::COP0_STATUS_FR)
            != 0;
        let func = jit.lookup_or_compile(
            &device.rdram.mem,
            &mut device.jit.cpu_tracking,
            pc,
            fr_mode,
            true,
            true,
            false,
        );

        let pre_gpr = device.cpu.gpr;
        let pre_hi = device.cpu.hi;
        let pre_lo = device.cpu.lo;
        let pre_pc = device.cpu.pc;
        let pre_count = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
        let pre_status = device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG];
        let pre_fgr = device.cpu.cop1.fgr;
        let pre_fcr31 = device.cpu.cop1.fcr31;

        let mut ctx = CpuJitCtx {
            cycles: pre_count,
            next_event: device.cpu.next_event_count,
            pc: pre_pc,
            exit_reason: EXIT_CONTINUE,
            had_external_io: 0,
            _pad: [0; 6],
        };

        // Scan all discovered blocks in this function for stores/CACHE so we only re-run
        // pure-compute / read-only blocks through the interpreter against the same RDRAM.
        let mut has_store = false;
        {
            let (leaders, _) = discover_block_or_loop(&device.rdram.mem, pre_pc);
            'scan_all: for &start in &leaders {
                let mut scan = start;
                for _ in 0..MAX_BLOCK_INSNS {
                    if (scan & !0xFFF) != (pre_pc & !0xFFF) {
                        break;
                    }
                    let w = read_rdram_word(&device.rdram.mem, scan & 0x1FFF_FFFF);
                    if matches!(w >> 26, 40..=47 | 56 | 57 | 60 | 61 | 63) {
                        has_store = true;
                        break 'scan_all;
                    }
                    if is_branch_or_jump(w) {
                        let ds =
                            read_rdram_word(&device.rdram.mem, scan.wrapping_add(4) & 0x1FFF_FFFF);
                        if matches!(ds >> 26, 40..=47 | 56 | 57 | 60 | 61 | 63) {
                            has_store = true;
                            break 'scan_all;
                        }
                        break;
                    }
                    scan = scan.wrapping_add(4);
                }
            }
        }

        unsafe {
            trampoline(
                device as *mut device::Device,
                &mut ctx as *mut CpuJitCtx,
                rdram_ptr,
                ctx.cycles,
                ctx.next_event,
                jit.l1.as_ptr(),
                func,
            );
        }
        total_blocks += 1;

        let advanced = ctx.cycles > pre_count || ctx.pc != pre_pc;
        if !has_store
            && ctx.had_external_io == 0
            && advanced
            && ctx.exit_reason == EXIT_CONTINUE
            && ctx.cycles <= device.cpu.next_event_count
            && ctx.pc != pre_pc
        {
            let jit_gpr = device.cpu.gpr;
            let jit_hi = device.cpu.hi;
            let jit_lo = device.cpu.lo;
            let jit_pc = ctx.pc;
            let jit_status = device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG];
            let jit_fgr = device.cpu.cop1.fgr;
            let jit_fcr31 = device.cpu.cop1.fcr31;

            device.cpu.gpr = pre_gpr;
            device.cpu.hi = pre_hi;
            device.cpu.lo = pre_lo;
            device.cpu.pc = pre_pc;
            device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = pre_count;
            device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG] = pre_status;
            device.cpu.cop1.fgr = pre_fgr;
            device.cpu.cop1.fcr31 = pre_fcr31;

            let pre_next_event = device.cpu.next_event_count;
            let jit_insns = ctx.cycles.saturating_sub(pre_count) as u32;
            device.cpu.next_event_count = u64::MAX; // Shadow verify must never fire hardware events!
            let mut guard = 0u32;
            let mut aborted_shadow = false;
            while (guard < jit_insns
                || device.cpu.pc != jit_pc
                || device.cpu.branch_state.state != device::cpu::State::Step)
                && guard < jit_insns.saturating_add(64).min(50_000)
            {
                // Safety guard: never let shadow verification mutate RDRAM/MMIO/CACHE!
                let cur_pc = device.cpu.pc;
                if (cur_pc & 0xFFFF_FFFF_FF00_0000) == 0xFFFF_FFFF_8000_0000 && (cur_pc & 3) == 0 {
                    let cur_op = read_rdram_word(&device.rdram.mem, cur_pc & 0x1FFF_FFFF);
                    if matches!(cur_op >> 26, 40..=47 | 56 | 57 | 60 | 61 | 63) {
                        aborted_shadow = true;
                        break;
                    }
                } else {
                    aborted_shadow = true;
                    break;
                }
                step_cpu_interpreter_one(device);
                guard += 1;
            }
            device.cpu.next_event_count = pre_next_event;
            if !aborted_shadow
                && guard == jit_insns
                && device.cpu.pc == jit_pc
                && device.cpu.branch_state.state == device::cpu::State::Step
            {
                for r in 0..32 {
                    assert_eq!(
                        jit_gpr[r], device.cpu.gpr[r],
                        "KISS CPU JIT GPR[{}] mismatch! start_pc={:#x} end_pc={:#x} jit={:#x} interp={:#x}",
                        r, pre_pc, jit_pc, jit_gpr[r], device.cpu.gpr[r]
                    );
                }
                assert_eq!(
                    jit_hi, device.cpu.hi,
                    "CPU JIT HI mismatch at {:#x}",
                    pre_pc
                );
                assert_eq!(
                    jit_lo, device.cpu.lo,
                    "CPU JIT LO mismatch at {:#x}",
                    pre_pc
                );
                assert_eq!(
                    jit_status,
                    device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG]
                );
                assert_eq!(
                    jit_fcr31, device.cpu.cop1.fcr31,
                    "CPU JIT FCR31 mismatch at {:#x}",
                    pre_pc
                );
                for f in 0..32 {
                    assert_eq!(
                        jit_fgr[f], device.cpu.cop1.fgr[f],
                        "CPU JIT FGR[{}] mismatch! start_pc={:#x} end_pc={:#x} jit={:#018x} interp={:#018x}",
                        f, pre_pc, jit_pc, jit_fgr[f], device.cpu.cop1.fgr[f]
                    );
                }
                verified_blocks += 1;
                if verified_blocks.is_multiple_of(25_000) {
                    eprintln!(
                        "[CPU-VERIFY] passed {} verified blocks ({} total)",
                        verified_blocks, total_blocks
                    );
                }
            }
            // Restore JIT's exact post-block state so execution continues deterministically
            device.cpu.gpr = jit_gpr;
            device.cpu.hi = jit_hi;
            device.cpu.lo = jit_lo;
            device.cpu.pc = jit_pc;
            device.cpu.branch_state.state = device::cpu::State::Step;
            device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
            device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG] = jit_status;
            device.cpu.cop1.fgr = jit_fgr;
            device.cpu.cop1.fcr31 = jit_fcr31;
        } else {
            device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = ctx.cycles;
            device.cpu.pc = ctx.pc;
        }

        match ctx.exit_reason {
            EXIT_CONTINUE => {
                if device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] > device.cpu.next_event_count
                {
                    device::events::trigger_event(device);
                }
            }
            EXIT_EVENT | EXIT_EXCEPTION => {
                if device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] > device.cpu.next_event_count
                {
                    device::events::trigger_event(device);
                }
            }
            EXIT_INTERP_STEP | EXIT_COLD_BLOCK => {
                step_cpu_interpreter_one(device);
                while device.cpu.running
                    && device.cpu.branch_state.state != device::cpu::State::Step
                {
                    step_cpu_interpreter_one(device);
                }
            }
            _ => unreachable!(),
        }
    }

    device.jit.cpu = Some(jit);
}
