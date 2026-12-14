use crate::device;
use crate::device::rsp_cpu::InstructionType;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, Type, Value, types};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Linkage, Module};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use std::mem::offset_of;

const IMEM_SIZE: usize = 0x1000;
const IMEM_WORDS: usize = IMEM_SIZE / 4;

const EXIT_CONTINUE: u8 = 0;
const EXIT_BROKEN: u8 = 1;
const EXIT_SYNC_POINT: u8 = 2;
const EXIT_INTERP_STEP: u8 = 3;

const TY_SU: u8 = 0;
const TY_VU: u8 = 1;

#[repr(C)]
struct RspJitCtx {
    cycles: u64,
    pc: u32,
    last_ty: u8,
    pipe_full: u8,
    exit_reason: u8,
    _pad: u8,
}

type RspEntryFn = unsafe extern "C" fn(*mut device::Device, *mut RspJitCtx);

struct CachedImem {
    imem: [u8; IMEM_SIZE],
    entries: Box<[Option<RspEntryFn>; IMEM_WORDS]>,
}

pub struct RspJit {
    module: JITModule,
    ctx: Context,
    fb_ctx: FunctionBuilderContext,
    programs: FxHashMap<u64, Vec<CachedImem>>,
    dirty: bool,
    active_hash: u64,
    active_idx: usize,
    active_entries: *mut [Option<RspEntryFn>; IMEM_WORDS],
    next_fn_id: u64,
    // Imported runtime helper FuncIds
    fn_call_vu: FuncId,
    fn_call_su: FuncId,
    fn_mfc0: FuncId,
    fn_mtc0: FuncId,
    fn_lh_slow: FuncId,
    fn_lhu_slow: FuncId,
    fn_lw_slow: FuncId,
    fn_sh_slow: FuncId,
    fn_sw_slow: FuncId,
    // Direct hot VU/LWC2/SWC2 helpers to avoid indirect call overhead
    hot_helpers: FxHashMap<usize, FuncId>,
}

// SAFETY: RspJit is exclusively owned by a single Device (never shared concurrently),
// and `active_entries` points into heap-boxed memory owned by `self.programs`.
unsafe impl Send for RspJit {}

// ============================================================================
// Runtime helpers called from Cranelift-generated RSP code
// ============================================================================

extern "C" fn rsp_helper_call_vu(device: *mut device::Device, func_ptr: usize, opcode: u32) {
    let device = unsafe { &mut *device };
    let func: fn(&mut device::Device, u32) = unsafe { std::mem::transmute(func_ptr) };
    func(device, opcode);
}

extern "C" fn rsp_helper_call_su(device: *mut device::Device, func_ptr: usize, opcode: u32) {
    let device = unsafe { &mut *device };
    device.rsp.cpu.gpr[0] = 0;
    let func: fn(&mut device::Device, u32) = unsafe { std::mem::transmute(func_ptr) };
    func(device, opcode);
    device.rsp.cpu.gpr[0] = 0;
}

extern "C" fn rsp_helper_mfc0(
    device: *mut device::Device,
    ctx: *mut RspJitCtx,
    opcode: u32,
) -> u8 {
    let device = unsafe { &mut *device };
    let ctx = unsafe { &mut *ctx };
    device.rsp.cpu.gpr[0] = 0;
    device.rsp.cpu.cycle_counter = ctx.cycles;
    device.rsp.regs2[device::rsp_interface::SP_PC_REG] = ctx.pc;
    device.rsp.cpu.branch_state.state = device::cpu::State::Step;

    device::rsp_su_instructions::mfc0(device, opcode);
    device.rsp.cpu.gpr[0] = 0;

    // Mirror rsp_cpu::run post-step: advance PC by 4 & mask 0xFFC
    ctx.pc = device.rsp.regs2[device::rsp_interface::SP_PC_REG].wrapping_add(4) & 0xFFC;
    ctx.cycles = device.rsp.cpu.cycle_counter;
    device.rsp.cpu.sync_point as u8
}

extern "C" fn rsp_helper_mtc0(
    device: *mut device::Device,
    ctx: *mut RspJitCtx,
    opcode: u32,
) -> u8 {
    let device = unsafe { &mut *device };
    let ctx = unsafe { &mut *ctx };
    device.rsp.cpu.gpr[0] = 0;
    device.rsp.cpu.cycle_counter = ctx.cycles;
    device.rsp.regs2[device::rsp_interface::SP_PC_REG] = ctx.pc;
    device.rsp.cpu.branch_state.state = device::cpu::State::Step;

    device::rsp_su_instructions::mtc0(device, opcode);

    ctx.pc = ctx.pc.wrapping_add(4) & 0xFFC;
    ctx.cycles = device.rsp.cpu.cycle_counter;
    device.rsp.cpu.sync_point as u8
}

extern "C" fn rsp_helper_lh_slow(device: *mut device::Device, addr_masked: u32) -> u32 {
    let device = unsafe { &*device };
    let a = addr_masked as usize & 0xFFF;
    let w0 = device.rsp.mem[a];
    let w1 = device.rsp.mem[(a + 1) & 0xFFF];
    (((w0 as u16) << 8) | w1 as u16) as i16 as i32 as u32
}

extern "C" fn rsp_helper_lhu_slow(device: *mut device::Device, addr_masked: u32) -> u32 {
    let device = unsafe { &*device };
    let a = addr_masked as usize & 0xFFF;
    let w0 = device.rsp.mem[a];
    let w1 = device.rsp.mem[(a + 1) & 0xFFF];
    (((w0 as u16) << 8) | w1 as u16) as u32
}

extern "C" fn rsp_helper_lw_slow(device: *mut device::Device, addr_masked: u32) -> u32 {
    let device = unsafe { &*device };
    let a = addr_masked as usize & 0xFFF;
    let mut val = 0u32;
    for i in 0..4 {
        val |= (device.rsp.mem[(a + i) & 0xFFF] as u32) << (8 * (3 - i));
    }
    val
}

extern "C" fn rsp_helper_sh_slow(device: *mut device::Device, addr_masked: u32, value: u32) {
    let device = unsafe { &mut *device };
    let a = addr_masked as usize & 0xFFF;
    device.rsp.mem[a] = (value >> 8) as u8;
    device.rsp.mem[(a + 1) & 0xFFF] = value as u8;
}

extern "C" fn rsp_helper_sw_slow(device: *mut device::Device, addr_masked: u32, value: u32) {
    let device = unsafe { &mut *device };
    let a = addr_masked as usize & 0xFFF;
    for i in 0..4 {
        device.rsp.mem[(a + i) & 0xFFF] = (value >> ((3 - i) * 8)) as u8;
    }
}

macro_rules! def_direct_helpers {
    ($($name:ident => $path:path),* $(,)?) => {
        $(
            extern "C" fn $name(device: *mut device::Device, opcode: u32) {
                let d = unsafe { &mut *device };
                $path(d, opcode);
                d.rsp.cpu.gpr[0] = 0;
            }
        )*

        fn direct_helper_table() -> Vec<(&'static str, *const u8, usize)> {
            vec![
                $(
                    (stringify!($name), $name as *const u8, $path as fn(&mut device::Device, u32) as usize),
                )*
            ]
        }
    };
}

def_direct_helpers! {
    rsp_d_vmadh => device::rsp_vu_instructions::vmadh,
    rsp_d_vmadn => device::rsp_vu_instructions::vmadn,
    rsp_d_vmadl => device::rsp_vu_instructions::vmadl,
    rsp_d_vmadm => device::rsp_vu_instructions::vmadm,
    rsp_d_vmacf => device::rsp_vu_instructions::vmacf,
    rsp_d_vmacu => device::rsp_vu_instructions::vmacu,
    rsp_d_vmulf => device::rsp_vu_instructions::vmulf,
    rsp_d_vmulu => device::rsp_vu_instructions::vmulu,
    rsp_d_vmudl => device::rsp_vu_instructions::vmudl,
    rsp_d_vmudm => device::rsp_vu_instructions::vmudm,
    rsp_d_vmudn => device::rsp_vu_instructions::vmudn,
    rsp_d_vmudh => device::rsp_vu_instructions::vmudh,
    rsp_d_vadd  => device::rsp_vu_instructions::vadd,
    rsp_d_vsub  => device::rsp_vu_instructions::vsub,
    rsp_d_vaddc => device::rsp_vu_instructions::vaddc,
    rsp_d_vsubc => device::rsp_vu_instructions::vsubc,
    rsp_d_vand  => device::rsp_vu_instructions::vand,
    rsp_d_vor   => device::rsp_vu_instructions::vor,
    rsp_d_vxor  => device::rsp_vu_instructions::vxor,
    rsp_d_vmov  => device::rsp_vu_instructions::vmov,
    rsp_d_vlt   => device::rsp_vu_instructions::vlt,
    rsp_d_veq   => device::rsp_vu_instructions::veq,
    rsp_d_vge   => device::rsp_vu_instructions::vge,
    rsp_d_vmrg  => device::rsp_vu_instructions::vmrg,
    rsp_d_vsar  => device::rsp_vu_instructions::vsar,
    rsp_d_vrcp  => device::rsp_vu_instructions::vrcp,
    rsp_d_vrcpl => device::rsp_vu_instructions::vrcpl,
    rsp_d_vrcph => device::rsp_vu_instructions::vrcph,
    rsp_d_ldv   => device::rsp_su_instructions::ldv,
    rsp_d_sdv   => device::rsp_su_instructions::sdv,
    rsp_d_lqv   => device::rsp_su_instructions::lqv,
    rsp_d_sqv   => device::rsp_su_instructions::sqv,
    rsp_d_lpv   => device::rsp_su_instructions::lpv,
    rsp_d_spv   => device::rsp_su_instructions::spv,
    rsp_d_luv   => device::rsp_su_instructions::luv,
    rsp_d_suv   => device::rsp_su_instructions::suv,
    rsp_d_lsv   => device::rsp_su_instructions::lsv,
    rsp_d_ssv   => device::rsp_su_instructions::ssv,
    rsp_d_llv   => device::rsp_su_instructions::llv,
    rsp_d_slv   => device::rsp_su_instructions::slv,
    rsp_d_lbv   => device::rsp_su_instructions::lbv,
    rsp_d_sbv   => device::rsp_su_instructions::sbv,
    rsp_d_mfc2  => device::rsp_su_instructions::mfc2,
    rsp_d_mtc2  => device::rsp_su_instructions::mtc2,
}

fn hash_imem(imem: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for chunk in imem.chunks_exact(8) {
        let w = u64::from_ne_bytes(chunk.try_into().unwrap());
        h ^= w;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn is_branch_or_jump(opcode: u32) -> bool {
    if opcode >> 25 == 37 {
        return false; // VU vector op
    }
    match opcode >> 26 {
        0 => matches!(opcode & 0x3F, 8 | 9), // JR, JALR
        1 => matches!((opcode >> 16) & 0x1F, 0 | 1 | 16 | 17), // BLTZ, BGEZ, BLTZAL, BGEZAL
        2 | 3 | 4 | 5 | 6 | 7 => true, // J, JAL, BEQ, BNE, BLEZ, BGTZ
        _ => false,
    }
}

fn is_break(opcode: u32) -> bool {
    (opcode >> 26) == 0 && (opcode & 0x3F) == 13
}

fn is_cop0_op(opcode: u32) -> bool {
    (opcode >> 26) == 16 && matches!((opcode >> 21) & 0x1F, 0 | 4)
}

fn is_vu_op(opcode: u32) -> bool {
    opcode >> 25 == 37
}

fn branch_target(pc: u32, opcode: u32) -> Option<u32> {
    match opcode >> 26 {
        2 | 3 => Some(((opcode & 0x3FFFFFF) << 2) & 0xFFC),
        1 | 4 | 5 | 6 | 7 => {
            let imm = opcode as u16 as i16 as i32 as u32;
            Some(pc.wrapping_add(imm << 2).wrapping_add(4) & 0xFFC)
        }
        _ => None, // JR / JALR indirect
    }
}

/// Discover all basic-block start PCs reachable from `entry_pc` via static control flow.
fn discover_reachable_blocks(
    instrs: &[device::rsp_cpu::Instructions; IMEM_WORDS],
    entry_pc: u32,
) -> FxHashSet<u32> {
    let mut leaders = FxHashSet::default();
    let mut queue = VecDeque::new();
    let mut visited = [false; IMEM_WORDS];

    leaders.insert(entry_pc & 0xFFC);
    queue.push_back(entry_pc & 0xFFC);

    while let Some(start_pc) = queue.pop_front() {
        let mut pc = start_pc;
        let mut steps = 0;
        while steps < IMEM_WORDS {
            let idx = (pc >> 2) as usize;
            if visited[idx] {
                break;
            }
            visited[idx] = true;
            steps += 1;

            let op = instrs[idx].opcode;
            if is_break(op) {
                break;
            }
            if is_branch_or_jump(op) {
                let ds_pc = pc.wrapping_add(4) & 0xFFC;
                let ds_op = instrs[(ds_pc >> 2) as usize].opcode;
                if is_branch_or_jump(ds_op) || is_cop0_op(ds_op) {
                    // Edge case: exit to interpreter before branch
                    break;
                }
                if is_break(ds_op) {
                    break;
                }
                if let Some(target) = branch_target(pc, op) {
                    if leaders.insert(target) {
                        queue.push_back(target);
                    }
                }
                // Conditional branches also fall through to pc + 8
                let unconditional = matches!(op >> 26, 2 | 3)
                    || ((op >> 26) == 0 && matches!(op & 0x3F, 8 | 9));
                if !unconditional {
                    let fall = pc.wrapping_add(8) & 0xFFC;
                    if leaders.insert(fall) {
                        queue.push_back(fall);
                    }
                }
                break;
            }
            pc = pc.wrapping_add(4) & 0xFFC;
        }
    }

    leaders
}

impl RspJit {
    #[cold]
    #[inline(never)]
    pub fn new() -> Self {
        let direct_table = direct_helper_table();
        let mut symbols: Vec<(&str, *const u8)> = vec![
            ("rsp_helper_call_vu", rsp_helper_call_vu as *const u8),
            ("rsp_helper_call_su", rsp_helper_call_su as *const u8),
            ("rsp_helper_mfc0", rsp_helper_mfc0 as *const u8),
            ("rsp_helper_mtc0", rsp_helper_mtc0 as *const u8),
            ("rsp_helper_lh_slow", rsp_helper_lh_slow as *const u8),
            ("rsp_helper_lhu_slow", rsp_helper_lhu_slow as *const u8),
            ("rsp_helper_lw_slow", rsp_helper_lw_slow as *const u8),
            ("rsp_helper_sh_slow", rsp_helper_sh_slow as *const u8),
            ("rsp_helper_sw_slow", rsp_helper_sw_slow as *const u8),
        ];
        for &(name, ptr, _) in &direct_table {
            symbols.push((name, ptr));
        }

        let mut module = super::create_jit_module(&symbols, "speed", false);
        let ptr_ty = module.target_config().pointer_type();

        let decl = |m: &mut JITModule, name: &str, params: &[Type], rets: &[Type]| -> FuncId {
            let mut sig = m.make_signature();
            for &p in params {
                sig.params.push(AbiParam::new(p));
            }
            for &r in rets {
                sig.returns.push(AbiParam::new(r));
            }
            m.declare_function(name, Linkage::Import, &sig)
                .expect("declare RSP helper")
        };

        let fn_call_vu = decl(&mut module, "rsp_helper_call_vu", &[ptr_ty, ptr_ty, types::I32], &[]);
        let fn_call_su = decl(&mut module, "rsp_helper_call_su", &[ptr_ty, ptr_ty, types::I32], &[]);
        let fn_mfc0 = decl(&mut module, "rsp_helper_mfc0", &[ptr_ty, ptr_ty, types::I32], &[types::I8]);
        let fn_mtc0 = decl(&mut module, "rsp_helper_mtc0", &[ptr_ty, ptr_ty, types::I32], &[types::I8]);
        let fn_lh_slow = decl(&mut module, "rsp_helper_lh_slow", &[ptr_ty, types::I32], &[types::I32]);
        let fn_lhu_slow = decl(&mut module, "rsp_helper_lhu_slow", &[ptr_ty, types::I32], &[types::I32]);
        let fn_lw_slow = decl(&mut module, "rsp_helper_lw_slow", &[ptr_ty, types::I32], &[types::I32]);
        let fn_sh_slow = decl(&mut module, "rsp_helper_sh_slow", &[ptr_ty, types::I32, types::I32], &[]);
        let fn_sw_slow = decl(&mut module, "rsp_helper_sw_slow", &[ptr_ty, types::I32, types::I32], &[]);

        let mut hot_helpers = FxHashMap::default();
        for &(name, _, rust_fn_addr) in &direct_table {
            let fid = decl(&mut module, name, &[ptr_ty, types::I32], &[]);
            hot_helpers.insert(rust_fn_addr, fid);
        }

        let ctx = module.make_context();
        Self {
            module,
            ctx,
            fb_ctx: FunctionBuilderContext::new(),
            programs: FxHashMap::default(),
            dirty: true,
            active_hash: 0,
            active_idx: 0,
            active_entries: std::ptr::null_mut(),
            next_fn_id: 0,
            fn_call_vu,
            fn_call_su,
            fn_mfc0,
            fn_mtc0,
            fn_lh_slow,
            fn_lhu_slow,
            fn_lw_slow,
            fn_sh_slow,
            fn_sw_slow,
            hot_helpers,
        }
    }

    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    #[cold]
    #[inline(never)]
    fn ensure_active_program(&mut self, imem: &[u8]) {
        if !self.dirty && !self.active_entries.is_null() {
            return;
        }
        let h = hash_imem(imem);
        let bucket = self.programs.entry(h).or_default();
        if let Some(pos) = bucket.iter().position(|p| p.imem.as_slice() == imem) {
            self.active_hash = h;
            self.active_idx = pos;
        } else {
            let mut copy = [0u8; IMEM_SIZE];
            copy.copy_from_slice(imem);
            bucket.push(CachedImem {
                imem: copy,
                entries: Box::new([None; IMEM_WORDS]),
            });
            self.active_hash = h;
            self.active_idx = bucket.len() - 1;
        }
        // `entries` is heap-boxed so its address stays stable even if `programs` or `bucket` reallocates
        self.active_entries = &mut *bucket[self.active_idx].entries as *mut _;
        self.dirty = false;
    }

    #[inline(always)]
    fn get_or_compile_entry(
        &mut self,
        instrs: &[device::rsp_cpu::Instructions; IMEM_WORDS],
        entry_pc: u32,
    ) -> RspEntryFn {
        let idx = ((entry_pc & 0xFFC) >> 2) as usize;
        if let Some(f) = unsafe { (*self.active_entries)[idx] } {
            return f;
        }
        self.compile_and_cache(instrs, entry_pc & 0xFFC, idx)
    }

    #[cold]
    #[inline(never)]
    fn compile_and_cache(
        &mut self,
        instrs: &[device::rsp_cpu::Instructions; IMEM_WORDS],
        entry_pc: u32,
        idx: usize,
    ) -> RspEntryFn {
        let f = self.compile_cfg(instrs, entry_pc);
        unsafe {
            (*self.active_entries)[idx] = Some(f);
        }
        f
    }

    #[cold]
    #[inline(never)]
    fn compile_cfg(
        &mut self,
        instrs: &[device::rsp_cpu::Instructions; IMEM_WORDS],
        entry_pc: u32,
    ) -> RspEntryFn {
        let leaders = discover_reachable_blocks(instrs, entry_pc);
        let ptr_ty = self.module.target_config().pointer_type();

        self.ctx.clear();
        self.ctx.func.signature.params.push(AbiParam::new(ptr_ty));
        self.ctx.func.signature.params.push(AbiParam::new(ptr_ty));

        let fn_name = format!("rsp_fn_{}_{:03x}", self.next_fn_id, entry_pc);
        self.next_fn_id += 1;
        let func_id = self
            .module
            .declare_function(&fn_name, Linkage::Local, &self.ctx.func.signature)
            .expect("declare RSP JIT fn");

        // Import helpers into this function
        let h_call_vu = self.module.declare_func_in_func(self.fn_call_vu, &mut self.ctx.func);
        let h_call_su = self.module.declare_func_in_func(self.fn_call_su, &mut self.ctx.func);
        let h_mfc0 = self.module.declare_func_in_func(self.fn_mfc0, &mut self.ctx.func);
        let h_mtc0 = self.module.declare_func_in_func(self.fn_mtc0, &mut self.ctx.func);
        let h_lh_slow = self.module.declare_func_in_func(self.fn_lh_slow, &mut self.ctx.func);
        let h_lhu_slow = self.module.declare_func_in_func(self.fn_lhu_slow, &mut self.ctx.func);
        let h_lw_slow = self.module.declare_func_in_func(self.fn_lw_slow, &mut self.ctx.func);
        let h_sh_slow = self.module.declare_func_in_func(self.fn_sh_slow, &mut self.ctx.func);
        let h_sw_slow = self.module.declare_func_in_func(self.fn_sw_slow, &mut self.ctx.func);

        let mut local_hot = FxHashMap::default();
        for (&rust_addr, &fid) in &self.hot_helpers {
            local_hot.insert(rust_addr, self.module.declare_func_in_func(fid, &mut self.ctx.func));
        }

        let off_gpr = offset_of!(device::Device, rsp.cpu.gpr) as i32;
        let off_dmem = offset_of!(device::Device, rsp.mem) as i32;
        let off_ctx_cycles = offset_of!(RspJitCtx, cycles) as i32;
        let off_ctx_pc = offset_of!(RspJitCtx, pc) as i32;
        let off_ctx_last_ty = offset_of!(RspJitCtx, last_ty) as i32;
        let off_ctx_pipe_full = offset_of!(RspJitCtx, pipe_full) as i32;
        let off_ctx_exit = offset_of!(RspJitCtx, exit_reason) as i32;

        let mut fb = FunctionBuilder::new(&mut self.ctx.func, &mut self.fb_ctx);
        let prologue = fb.create_block();
        fb.append_block_params_for_function_params(prologue);
        fb.switch_to_block(prologue);

        let dev_ptr = fb.block_params(prologue)[0];
        let ctx_ptr = fb.block_params(prologue)[1];

        // SSA variables for cycle/pipeline state across CFG blocks
        let v_cycles = fb.declare_var(types::I64);
        let v_last_ty = fb.declare_var(types::I8);
        let v_pipe_full = fb.declare_var(types::I8);

        let trusted = MemFlagsData::new().with_notrap();
        let init_cycles = fb.ins().load(types::I64, trusted, ctx_ptr, off_ctx_cycles);
        let init_last_ty = fb.ins().load(types::I8, trusted, ctx_ptr, off_ctx_last_ty);
        let init_pipe_full = fb.ins().load(types::I8, trusted, ctx_ptr, off_ctx_pipe_full);
        fb.def_var(v_cycles, init_cycles);
        fb.def_var(v_last_ty, init_last_ty);
        fb.def_var(v_pipe_full, init_pipe_full);

        // Create a Cranelift Block for every discovered leader PC
        let mut pc_blocks: FxHashMap<u32, cranelift_codegen::ir::Block> = FxHashMap::default();
        let mut sorted_leaders: Vec<u32> = leaders.iter().copied().collect();
        sorted_leaders.sort_unstable();
        for &lpc in &sorted_leaders {
            pc_blocks.insert(lpc, fb.create_block());
        }

        fb.ins().jump(pc_blocks[&entry_pc], &[]);

        // Helper closure-style structs for clean IR emission
        let helpers = Helpers {
            ptr_ty,
            dev_ptr,
            ctx_ptr,
            off_gpr,
            off_dmem,
            off_ctx_cycles,
            off_ctx_pc,
            off_ctx_last_ty,
            off_ctx_pipe_full,
            off_ctx_exit,
            v_cycles,
            v_last_ty,
            v_pipe_full,
            h_call_vu,
            h_call_su,
            h_lh_slow,
            h_lhu_slow,
            h_lw_slow,
            h_sh_slow,
            h_sw_slow,
            local_hot,
        };

        for &start_pc in &sorted_leaders {
            let blk = pc_blocks[&start_pc];
            fb.switch_to_block(blk);

            let mut pipe = PipeTracker::new();
            let mut reg_cache = GprCache::new();
            let mut pc = start_pc;

            loop {
                let insn = instrs[(pc >> 2) as usize];
                let op = insn.opcode;

                if is_break(op) {
                    reg_cache.flush_all(&mut fb, &helpers);
                    // rsp_cpu::run breaks before updating cycle_counter / pipeline state
                    pipe.flush(&mut fb, &helpers);
                    let next_pc = pc.wrapping_add(4) & 0xFFC;
                    helpers.emit_exit(&mut fb, next_pc, EXIT_BROKEN);
                    break;
                }

                if is_cop0_op(op) {
                    reg_cache.flush_all(&mut fb, &helpers);
                    pipe.flush(&mut fb, &helpers);
                    let pc_val = fb.ins().iconst(types::I32, pc as i64);
                    fb.ins().store(trusted, pc_val, ctx_ptr, off_ctx_pc);

                    let op_val = fb.ins().iconst(types::I32, op as i64);
                    let is_mfc0 = ((op >> 21) & 0x1F) == 0;
                    let callee = if is_mfc0 { h_mfc0 } else { h_mtc0 };
                    let call = fb.ins().call(callee, &[dev_ptr, ctx_ptr, op_val]);
                    let sync_flag = fb.inst_results(call)[0];

                    // Reload cycles (mfc0 adds +2) and advance pipeline for Su
                    let new_cycles = fb.ins().load(types::I64, trusted, ctx_ptr, off_ctx_cycles);
                    fb.def_var(v_cycles, new_cycles);
                    pipe.reset_from_vars();
                    pipe.step(&mut fb, &helpers, TY_SU);
                    pipe.flush(&mut fb, &helpers);

                    // Reload GPR rt if mfc0 modified it
                    reg_cache.invalidate_all();

                    let sync_blk = fb.create_block();
                    let cont_blk = fb.create_block();
                    fb.ins().brif(sync_flag, sync_blk, &[], cont_blk, &[]);

                    fb.switch_to_block(sync_blk);
                    // ctx.pc already set by helper (possibly rewound + 4 = pc)
                    let reason = fb.ins().iconst(types::I8, EXIT_SYNC_POINT as i64);
                    fb.ins().store(trusted, reason, ctx_ptr, off_ctx_exit);
                    fb.ins().return_(&[]);

                    fb.switch_to_block(cont_blk);
                    let next_pc = pc.wrapping_add(4) & 0xFFC;
                    if leaders.contains(&next_pc) {
                        fb.ins().jump(pc_blocks[&next_pc], &[]);
                        break;
                    }
                    pc = next_pc;
                    continue;
                }

                if is_branch_or_jump(op) {
                    let ds_pc = pc.wrapping_add(4) & 0xFFC;
                    let ds_insn = instrs[(ds_pc >> 2) as usize];
                    let ds_op = ds_insn.opcode;

                    // Rare edge case: branch/cop0 in a delay slot -> defer to interpreter
                    if is_branch_or_jump(ds_op) || is_cop0_op(ds_op) {
                        reg_cache.flush_all(&mut fb, &helpers);
                        pipe.flush(&mut fb, &helpers);
                        helpers.emit_exit(&mut fb, pc, EXIT_INTERP_STEP);
                        break;
                    }

                    // 1. Evaluate branch condition, target, and link BEFORE delay slot
                    let branch = emit_rsp_branch_eval(&mut fb, &helpers, &mut reg_cache, pc, op);
                    pipe.step(&mut fb, &helpers, TY_SU);

                    // 2. Emit delay slot instruction
                    if is_break(ds_op) {
                        reg_cache.flush_all(&mut fb, &helpers);
                        // rsp_cpu::run breaks before updating cycle_counter / pipeline for break_
                        pipe.flush(&mut fb, &helpers);
                        let fall_pc = pc.wrapping_add(8) & 0xFFC;
                        let final_pc = match branch {
                            BranchKind::Always(t) => fb.ins().iconst(types::I32, t as i64),
                            BranchKind::Indirect(v) => v,
                            BranchKind::Cond(c, t) => {
                                let tv = fb.ins().iconst(types::I32, t as i64);
                                let fv = fb.ins().iconst(types::I32, fall_pc as i64);
                                fb.ins().select(c, tv, fv)
                            }
                        };
                        fb.ins().store(trusted, final_pc, ctx_ptr, off_ctx_pc);
                        let reason = fb.ins().iconst(types::I8, EXIT_BROKEN as i64);
                        fb.ins().store(trusted, reason, ctx_ptr, off_ctx_exit);
                        fb.ins().return_(&[]);
                        break;
                    }

                    emit_rsp_normal_op(&mut fb, &helpers, &mut reg_cache, ds_insn);
                    pipe.step(
                        &mut fb,
                        &helpers,
                        if is_vu_op(ds_op) { TY_VU } else { TY_SU },
                    );

                    // 3. Flush GPR cache & cycle delta before control transfer
                    reg_cache.flush_all(&mut fb, &helpers);
                    pipe.flush_to_vars(&mut fb, &helpers);

                    let fall_pc = pc.wrapping_add(8) & 0xFFC;
                    match branch {
                        BranchKind::Always(target) => {
                            if let Some(&tb) = pc_blocks.get(&target) {
                                fb.ins().jump(tb, &[]);
                            } else {
                                pipe.store_vars_to_ctx(&mut fb, &helpers);
                                helpers.emit_exit(&mut fb, target, EXIT_CONTINUE);
                            }
                        }
                        BranchKind::Indirect(target_val) => {
                            pipe.store_vars_to_ctx(&mut fb, &helpers);
                            fb.ins().store(trusted, target_val, ctx_ptr, off_ctx_pc);
                            let reason = fb.ins().iconst(types::I8, EXIT_CONTINUE as i64);
                            fb.ins().store(trusted, reason, ctx_ptr, off_ctx_exit);
                            fb.ins().return_(&[]);
                        }
                        BranchKind::Cond(cond, target) => {
                            let tb = pc_blocks[&target];
                            let fb_blk = pc_blocks[&fall_pc];
                            fb.ins().brif(cond, tb, &[], fb_blk, &[]);
                        }
                    }
                    break;
                }

                // Normal straight-line instruction
                emit_rsp_normal_op(&mut fb, &helpers, &mut reg_cache, insn);
                pipe.step(&mut fb, &helpers, if is_vu_op(op) { TY_VU } else { TY_SU });

                let next_pc = pc.wrapping_add(4) & 0xFFC;
                if leaders.contains(&next_pc) {
                    reg_cache.flush_all(&mut fb, &helpers);
                    pipe.flush_to_vars(&mut fb, &helpers);
                    fb.ins().jump(pc_blocks[&next_pc], &[]);
                    break;
                }
                pc = next_pc;
            }
        }

        fb.seal_all_blocks();
        fb.finalize(self.module.target_config());

        self.module
            .define_function(func_id, &mut self.ctx)
            .expect("define RSP JIT fn");
        self.module
            .finalize_definitions()
            .expect("finalize RSP JIT");

        let code_ptr = self.module.get_finalized_function(func_id);
        unsafe { std::mem::transmute::<*const u8, RspEntryFn>(code_ptr) }
    }
}

struct Helpers {
    ptr_ty: Type,
    dev_ptr: Value,
    ctx_ptr: Value,
    off_gpr: i32,
    off_dmem: i32,
    off_ctx_cycles: i32,
    off_ctx_pc: i32,
    off_ctx_last_ty: i32,
    off_ctx_pipe_full: i32,
    off_ctx_exit: i32,
    v_cycles: Variable,
    v_last_ty: Variable,
    v_pipe_full: Variable,
    h_call_vu: cranelift_codegen::ir::FuncRef,
    h_call_su: cranelift_codegen::ir::FuncRef,
    h_lh_slow: cranelift_codegen::ir::FuncRef,
    h_lhu_slow: cranelift_codegen::ir::FuncRef,
    h_lw_slow: cranelift_codegen::ir::FuncRef,
    h_sh_slow: cranelift_codegen::ir::FuncRef,
    h_sw_slow: cranelift_codegen::ir::FuncRef,
    local_hot: FxHashMap<usize, cranelift_codegen::ir::FuncRef>,
}

impl Helpers {
    fn emit_exit(&self, fb: &mut FunctionBuilder, pc: u32, reason: u8) {
        let trusted = MemFlagsData::new().with_notrap();
        let pc_val = fb.ins().iconst(types::I32, pc as i64);
        let r_val = fb.ins().iconst(types::I8, reason as i64);
        fb.ins().store(trusted, pc_val, self.ctx_ptr, self.off_ctx_pc);
        fb.ins().store(trusted, r_val, self.ctx_ptr, self.off_ctx_exit);
        fb.ins().return_(&[]);
    }
}

/// Per-basic-block GPR register cache. Keeps hot RSP GPRs in SSA registers across
/// straight-line instructions and pure VU vector calls.
struct GprCache {
    vals: [Option<Value>; 32],
    dirty: u32,
}

impl GprCache {
    fn new() -> Self {
        Self {
            vals: [None; 32],
            dirty: 0,
        }
    }

    fn read(&mut self, fb: &mut FunctionBuilder, h: &Helpers, r: usize) -> Value {
        if r == 0 {
            return fb.ins().iconst(types::I32, 0);
        }
        if let Some(v) = self.vals[r] {
            return v;
        }
        let v = fb
            .ins()
            .load(types::I32, MemFlagsData::new().with_notrap(), h.dev_ptr, h.off_gpr + (r as i32) * 4);
        self.vals[r] = Some(v);
        v
    }

    fn write(&mut self, r: usize, v: Value) {
        if r == 0 {
            return;
        }
        self.vals[r] = Some(v);
        self.dirty |= 1u32 << r;
    }

    fn flush_reg(&mut self, fb: &mut FunctionBuilder, h: &Helpers, r: usize) {
        if r == 0 || (self.dirty & (1u32 << r)) == 0 {
            return;
        }
        if let Some(v) = self.vals[r] {
            fb.ins()
                .store(MemFlagsData::new().with_notrap(), v, h.dev_ptr, h.off_gpr + (r as i32) * 4);
        }
        self.dirty &= !(1u32 << r);
    }

    fn flush_all(&mut self, fb: &mut FunctionBuilder, h: &Helpers) {
        let mut mask = self.dirty;
        while mask != 0 {
            let r = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(v) = self.vals[r] {
                fb.ins()
                    .store(MemFlagsData::new().with_notrap(), v, h.dev_ptr, h.off_gpr + (r as i32) * 4);
            }
        }
        self.dirty = 0;
    }

    fn invalidate(&mut self, r: usize) {
        if r != 0 {
            self.vals[r] = None;
            self.dirty &= !(1u32 << r);
        }
    }

    fn invalidate_all(&mut self) {
        self.vals = [None; 32];
        self.dirty = 0;
    }
}

/// Tracks RSP dual-issue SU/VU cycle accounting statically inside a basic block.
/// After any same-type pair (Su+Su or Vu+Vu), pipeline state collapses to compile-time constants!
struct PipeTracker {
    last_ty: Option<u8>,
    pipe_full: Option<bool>,
    const_cycles: u64,
}

impl PipeTracker {
    fn new() -> Self {
        Self {
            last_ty: None,
            pipe_full: None,
            const_cycles: 0,
        }
    }

    fn reset_from_vars(&mut self) {
        self.last_ty = None;
        self.pipe_full = None;
        self.const_cycles = 0;
    }

    fn step(&mut self, fb: &mut FunctionBuilder, h: &Helpers, ty: u8) {
        match (self.last_ty, self.pipe_full) {
            (Some(lt), Some(pf)) => {
                let adv = (ty == lt) || pf;
                if adv {
                    self.const_cycles += 1;
                }
                self.pipe_full = Some(!adv);
                self.last_ty = Some(ty);
            }
            (Some(lt), None) if ty == lt => {
                // Same type guarantees advance=true regardless of incoming pipe_full!
                self.const_cycles += 1;
                self.pipe_full = Some(false);
                self.last_ty = Some(ty);
            }
            _ => {
                // Emit exact dynamic update against Cranelift SSA vars
                let lt_val = match self.last_ty {
                    Some(lt) => fb.ins().iconst(types::I8, lt as i64),
                    None => fb.use_var(h.v_last_ty),
                };
                let pf_val = match self.pipe_full {
                    Some(pf) => fb.ins().iconst(types::I8, pf as i64),
                    None => fb.use_var(h.v_pipe_full),
                };
                let same = fb.ins().icmp_imm_s(IntCC::Equal, lt_val, ty as i64);
                let adv = fb.ins().bor(same, pf_val);
                let adv64 = fb.ins().uextend(types::I64, adv);
                let cur = fb.use_var(h.v_cycles);
                let next_c = fb.ins().iadd(cur, adv64);
                fb.def_var(h.v_cycles, next_c);
                let one = fb.ins().iconst(types::I8, 1);
                let next_pf = fb.ins().bxor(adv, one);
                fb.def_var(h.v_pipe_full, next_pf);
                let ty_val = fb.ins().iconst(types::I8, ty as i64);
                fb.def_var(h.v_last_ty, ty_val);
                self.last_ty = Some(ty);
                self.pipe_full = None;
            }
        }
    }

    fn flush_to_vars(&mut self, fb: &mut FunctionBuilder, h: &Helpers) {
        if self.const_cycles != 0 {
            let cur = fb.use_var(h.v_cycles);
            let next_c = fb.ins().iadd_imm_s(cur, self.const_cycles as i64);
            fb.def_var(h.v_cycles, next_c);
            self.const_cycles = 0;
        }
        if let Some(lt) = self.last_ty {
            let v = fb.ins().iconst(types::I8, lt as i64);
            fb.def_var(h.v_last_ty, v);
        }
        if let Some(pf) = self.pipe_full {
            let v = fb.ins().iconst(types::I8, pf as i64);
            fb.def_var(h.v_pipe_full, v);
        }
    }

    fn store_vars_to_ctx(&self, fb: &mut FunctionBuilder, h: &Helpers) {
        let trusted = MemFlagsData::new().with_notrap();
        let c = fb.use_var(h.v_cycles);
        let lt = fb.use_var(h.v_last_ty);
        let pf = fb.use_var(h.v_pipe_full);
        fb.ins().store(trusted, c, h.ctx_ptr, h.off_ctx_cycles);
        fb.ins().store(trusted, lt, h.ctx_ptr, h.off_ctx_last_ty);
        fb.ins().store(trusted, pf, h.ctx_ptr, h.off_ctx_pipe_full);
    }

    fn flush(&mut self, fb: &mut FunctionBuilder, h: &Helpers) {
        self.flush_to_vars(fb, h);
        self.store_vars_to_ctx(fb, h);
    }
}

enum BranchKind {
    Always(u32),
    Indirect(Value),
    Cond(Value, u32),
}

fn emit_rsp_branch_eval(
    fb: &mut FunctionBuilder,
    h: &Helpers,
    regs: &mut GprCache,
    pc: u32,
    opcode: u32,
) -> BranchKind {
    let rs = ((opcode >> 21) & 0x1F) as usize;
    let rt = ((opcode >> 16) & 0x1F) as usize;
    let rd = ((opcode >> 11) & 0x1F) as usize;
    let link_pc = pc.wrapping_add(8) & 0xFFF;

    match opcode >> 26 {
        0 => match opcode & 0x3F {
            8 => {
                // JR
                let t = regs.read(fb, h, rs);
                let masked = fb.ins().band_imm_s(t, 0xFFC);
                BranchKind::Indirect(masked)
            }
            9 => {
                // JALR: read target BEFORE writing rd
                let t = regs.read(fb, h, rs);
                let masked = fb.ins().band_imm_s(t, 0xFFC);
                let lp = fb.ins().iconst(types::I32, link_pc as i64);
                regs.write(rd, lp);
                BranchKind::Indirect(masked)
            }
            _ => unreachable!(),
        },
        1 => {
            let target = branch_target(pc, opcode).unwrap();
            let v_rs = regs.read(fb, h, rs);
            let cond = match rt {
                0 => fb.ins().icmp_imm_s(IntCC::SignedLessThan, v_rs, 0), // BLTZ
                1 => fb.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, v_rs, 0), // BGEZ
                16 => {
                    let c = fb.ins().icmp_imm_s(IntCC::SignedLessThan, v_rs, 0);
                    let lp = fb.ins().iconst(types::I32, link_pc as i64);
                    regs.write(31, lp);
                    c
                }
                17 => {
                    let c = fb.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, v_rs, 0);
                    let lp = fb.ins().iconst(types::I32, link_pc as i64);
                    regs.write(31, lp);
                    c
                }
                _ => unreachable!(),
            };
            BranchKind::Cond(cond, target)
        }
        2 => BranchKind::Always(branch_target(pc, opcode).unwrap()), // J
        3 => {
            // JAL
            let lp = fb.ins().iconst(types::I32, link_pc as i64);
            regs.write(31, lp);
            BranchKind::Always(branch_target(pc, opcode).unwrap())
        }
        4 => {
            let a = regs.read(fb, h, rs);
            let b = regs.read(fb, h, rt);
            let c = fb.ins().icmp(IntCC::Equal, a, b);
            BranchKind::Cond(c, branch_target(pc, opcode).unwrap())
        }
        5 => {
            let a = regs.read(fb, h, rs);
            let b = regs.read(fb, h, rt);
            let c = fb.ins().icmp(IntCC::NotEqual, a, b);
            BranchKind::Cond(c, branch_target(pc, opcode).unwrap())
        }
        6 => {
            let a = regs.read(fb, h, rs);
            let c = fb.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, a, 0);
            BranchKind::Cond(c, branch_target(pc, opcode).unwrap())
        }
        7 => {
            let a = regs.read(fb, h, rs);
            let c = fb.ins().icmp_imm_s(IntCC::SignedGreaterThan, a, 0);
            BranchKind::Cond(c, branch_target(pc, opcode).unwrap())
        }
        _ => unreachable!(),
    }
}

fn emit_dmem_addr(
    fb: &mut FunctionBuilder,
    h: &Helpers,
    regs: &mut GprCache,
    rs: usize,
    imm: i16,
) -> Value {
    let base = regs.read(fb, h, rs);
    let addr = if imm == 0 {
        base
    } else {
        fb.ins().iadd_imm_s(base, imm as i64)
    };
    fb.ins().band_imm_s(addr, 0xFFF)
}

fn emit_rsp_normal_op(
    fb: &mut FunctionBuilder,
    h: &Helpers,
    regs: &mut GprCache,
    insn: device::rsp_cpu::Instructions,
) {
    let opcode = insn.opcode;
    let trusted = MemFlagsData::new().with_notrap();

    // Pure VU vector ALU instruction: does NOT touch GPRs at all!
    if is_vu_op(opcode) {
        let faddr = insn.func as usize;
        let op_val = fb.ins().iconst(types::I32, opcode as i64);
        if let Some(&direct) = h.local_hot.get(&faddr) {
            fb.ins().call(direct, &[h.dev_ptr, op_val]);
        } else {
            let fptr = fb.ins().iconst(h.ptr_ty, faddr as i64);
            fb.ins().call(h.h_call_vu, &[h.dev_ptr, fptr, op_val]);
        }
        return;
    }

    let op_hi = opcode >> 26;
    let rs = ((opcode >> 21) & 0x1F) as usize;
    let rt = ((opcode >> 16) & 0x1F) as usize;
    let rd = ((opcode >> 11) & 0x1F) as usize;
    let sa = ((opcode >> 6) & 0x1F) as i64;
    let imm_u16 = opcode as u16;
    let imm_i16 = imm_u16 as i16;

    match op_hi {
        0 => {
            // SPECIAL
            match opcode & 0x3F {
                0 => {
                    // SLL (and NOP when rd==0)
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let res = if sa == 0 { v } else { fb.ins().ishl_imm_s(v, sa) };
                        regs.write(rd, res);
                    }
                }
                2 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let res = if sa == 0 { v } else { fb.ins().ushr_imm_s(v, sa) };
                        regs.write(rd, res);
                    }
                }
                3 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let res = if sa == 0 { v } else { fb.ins().sshr_imm_s(v, sa) };
                        regs.write(rd, res);
                    }
                }
                4 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let s = regs.read(fb, h, rs);
                        let res = fb.ins().ishl(v, s);
                        regs.write(rd, res);
                    }
                }
                6 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let s = regs.read(fb, h, rs);
                        let res = fb.ins().ushr(v, s);
                        regs.write(rd, res);
                    }
                }
                7 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let s = regs.read(fb, h, rs);
                        let res = fb.ins().sshr(v, s);
                        regs.write(rd, res);
                    }
                }
                32 | 33 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let res = fb.ins().iadd(a, b);
                        regs.write(rd, res);
                    }
                }
                34 | 35 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let res = fb.ins().isub(a, b);
                        regs.write(rd, res);
                    }
                }
                36 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let res = fb.ins().band(a, b);
                        regs.write(rd, res);
                    }
                }
                37 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let res = fb.ins().bor(a, b);
                        regs.write(rd, res);
                    }
                }
                38 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let res = fb.ins().bxor(a, b);
                        regs.write(rd, res);
                    }
                }
                39 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let orv = fb.ins().bor(a, b);
                        let res = fb.ins().bnot(orv);
                        regs.write(rd, res);
                    }
                }
                42 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let c = fb.ins().icmp(IntCC::SignedLessThan, a, b);
                        let res = fb.ins().uextend(types::I32, c);
                        regs.write(rd, res);
                    }
                }
                43 => {
                    if rd != 0 {
                        let a = regs.read(fb, h, rs);
                        let b = regs.read(fb, h, rt);
                        let c = fb.ins().icmp(IntCC::UnsignedLessThan, a, b);
                        let res = fb.ins().uextend(types::I32, c);
                        regs.write(rd, res);
                    }
                }
                _ => {} // reserved = noop on RSP
            }
        }
        8 | 9 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let res = fb.ins().iadd_imm_s(a, imm_i16 as i64);
                regs.write(rt, res);
            }
        }
        10 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let c = fb.ins().icmp_imm_s(IntCC::SignedLessThan, a, imm_i16 as i64);
                let res = fb.ins().uextend(types::I32, c);
                regs.write(rt, res);
            }
        }
        11 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let c = fb
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThan, a, imm_i16 as i32 as u32 as i64);
                let res = fb.ins().uextend(types::I32, c);
                regs.write(rt, res);
            }
        }
        12 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let res = fb.ins().band_imm_s(a, imm_u16 as i64);
                regs.write(rt, res);
            }
        }
        13 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let res = fb.ins().bor_imm_s(a, imm_u16 as i64);
                regs.write(rt, res);
            }
        }
        14 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let res = fb.ins().bxor_imm_s(a, imm_u16 as i64);
                regs.write(rt, res);
            }
        }
        15 => {
            if rt != 0 {
                let res = fb.ins().iconst(types::I32, ((imm_u16 as u32) << 16) as i64);
                regs.write(rt, res);
            }
        }
        32 | 36 => {
            // LB / LBU
            let addr = emit_dmem_addr(fb, h, regs, rs, imm_i16);
            if rt != 0 {
                let addr_ext = fb.ins().uextend(h.ptr_ty, addr);
                let ptr = fb.ins().iadd(h.dev_ptr, addr_ext);
                let byte = fb.ins().load(types::I8, trusted, ptr, h.off_dmem);
                let res = if op_hi == 32 {
                    fb.ins().sextend(types::I32, byte)
                } else {
                    fb.ins().uextend(types::I32, byte)
                };
                regs.write(rt, res);
            }
        }
        33 | 37 => {
            // LH / LHU
            let addr = emit_dmem_addr(fb, h, regs, rs, imm_i16);
            if rt != 0 {
                let fast_blk = fb.create_block();
                let slow_blk = fb.create_block();
                let merge_blk = fb.create_block();
                fb.append_block_param(merge_blk, types::I32);

                let ok = fb.ins().icmp_imm_s(IntCC::UnsignedLessThanOrEqual, addr, 0xFFE);
                fb.ins().brif(ok, fast_blk, &[], slow_blk, &[]);

                fb.switch_to_block(fast_blk);
                let addr_ext = fb.ins().uextend(h.ptr_ty, addr);
                let ptr = fb.ins().iadd(h.dev_ptr, addr_ext);
                let raw = fb.ins().load(types::I16, trusted, ptr, h.off_dmem);
                let be = fb.ins().bswap(raw);
                let res_fast = if op_hi == 33 {
                    fb.ins().sextend(types::I32, be)
                } else {
                    fb.ins().uextend(types::I32, be)
                };
                fb.ins().jump(merge_blk, &[res_fast.into()]);

                fb.switch_to_block(slow_blk);
                let callee = if op_hi == 33 { h.h_lh_slow } else { h.h_lhu_slow };
                let call = fb.ins().call(callee, &[h.dev_ptr, addr]);
                let res_slow = fb.inst_results(call)[0];
                fb.ins().jump(merge_blk, &[res_slow.into()]);

                fb.switch_to_block(merge_blk);
                let val = fb.block_params(merge_blk)[0];
                regs.write(rt, val);
            }
        }
        35 | 39 => {
            // LW / LWU
            let addr = emit_dmem_addr(fb, h, regs, rs, imm_i16);
            if rt != 0 {
                let fast_blk = fb.create_block();
                let slow_blk = fb.create_block();
                let merge_blk = fb.create_block();
                fb.append_block_param(merge_blk, types::I32);

                let ok = fb.ins().icmp_imm_s(IntCC::UnsignedLessThanOrEqual, addr, 0xFFC);
                fb.ins().brif(ok, fast_blk, &[], slow_blk, &[]);

                fb.switch_to_block(fast_blk);
                let addr_ext = fb.ins().uextend(h.ptr_ty, addr);
                let ptr = fb.ins().iadd(h.dev_ptr, addr_ext);
                let raw = fb.ins().load(types::I32, trusted, ptr, h.off_dmem);
                let be = fb.ins().bswap(raw);
                fb.ins().jump(merge_blk, &[be.into()]);

                fb.switch_to_block(slow_blk);
                let call = fb.ins().call(h.h_lw_slow, &[h.dev_ptr, addr]);
                let res_slow = fb.inst_results(call)[0];
                fb.ins().jump(merge_blk, &[res_slow.into()]);

                fb.switch_to_block(merge_blk);
                let val = fb.block_params(merge_blk)[0];
                regs.write(rt, val);
            }
        }
        40 => {
            // SB
            let addr = emit_dmem_addr(fb, h, regs, rs, imm_i16);
            let val = regs.read(fb, h, rt);
            let byte = fb.ins().ireduce(types::I8, val);
            let addr_ext = fb.ins().uextend(h.ptr_ty, addr);
            let ptr = fb.ins().iadd(h.dev_ptr, addr_ext);
            fb.ins().store(trusted, byte, ptr, h.off_dmem);
        }
        41 => {
            // SH
            let addr = emit_dmem_addr(fb, h, regs, rs, imm_i16);
            let val = regs.read(fb, h, rt);
            let fast_blk = fb.create_block();
            let slow_blk = fb.create_block();
            let merge_blk = fb.create_block();

            let ok = fb.ins().icmp_imm_s(IntCC::UnsignedLessThanOrEqual, addr, 0xFFE);
            fb.ins().brif(ok, fast_blk, &[], slow_blk, &[]);

            fb.switch_to_block(fast_blk);
            let v16 = fb.ins().ireduce(types::I16, val);
            let be = fb.ins().bswap(v16);
            let addr_ext = fb.ins().uextend(h.ptr_ty, addr);
            let ptr = fb.ins().iadd(h.dev_ptr, addr_ext);
            fb.ins().store(trusted, be, ptr, h.off_dmem);
            fb.ins().jump(merge_blk, &[]);

            fb.switch_to_block(slow_blk);
            fb.ins().call(h.h_sh_slow, &[h.dev_ptr, addr, val]);
            fb.ins().jump(merge_blk, &[]);

            fb.switch_to_block(merge_blk);
        }
        43 => {
            // SW
            let addr = emit_dmem_addr(fb, h, regs, rs, imm_i16);
            let val = regs.read(fb, h, rt);
            let fast_blk = fb.create_block();
            let slow_blk = fb.create_block();
            let merge_blk = fb.create_block();

            let ok = fb.ins().icmp_imm_s(IntCC::UnsignedLessThanOrEqual, addr, 0xFFC);
            fb.ins().brif(ok, fast_blk, &[], slow_blk, &[]);

            fb.switch_to_block(fast_blk);
            let be = fb.ins().bswap(val);
            let addr_ext = fb.ins().uextend(h.ptr_ty, addr);
            let ptr = fb.ins().iadd(h.dev_ptr, addr_ext);
            fb.ins().store(trusted, be, ptr, h.off_dmem);
            fb.ins().jump(merge_blk, &[]);

            fb.switch_to_block(slow_blk);
            fb.ins().call(h.h_sw_slow, &[h.dev_ptr, addr, val]);
            fb.ins().jump(merge_blk, &[]);

            fb.switch_to_block(merge_blk);
        }
        50 | 58 => {
            // LWC2 / SWC2: only reads gpr[rs]
            regs.flush_reg(fb, h, rs);
            let faddr = insn.func as usize;
            let op_val = fb.ins().iconst(types::I32, opcode as i64);
            if let Some(&direct) = h.local_hot.get(&faddr) {
                fb.ins().call(direct, &[h.dev_ptr, op_val]);
            } else {
                let fptr = fb.ins().iconst(h.ptr_ty, faddr as i64);
                fb.ins().call(h.h_call_su, &[h.dev_ptr, fptr, op_val]);
            }
        }
        18 => {
            // COP2: mfc2(0), cfc2(2), mtc2(4), ctc2(6)
            let sub = (opcode >> 21) & 0xF;
            match sub {
                0 | 2 => {
                    // writes gpr[rt]
                    let faddr = insn.func as usize;
                    let op_val = fb.ins().iconst(types::I32, opcode as i64);
                    if let Some(&direct) = h.local_hot.get(&faddr) {
                        fb.ins().call(direct, &[h.dev_ptr, op_val]);
                    } else {
                        let fptr = fb.ins().iconst(h.ptr_ty, faddr as i64);
                        fb.ins().call(h.h_call_su, &[h.dev_ptr, fptr, op_val]);
                    }
                    regs.invalidate(rt);
                }
                4 | 6 => {
                    // reads gpr[rt]
                    regs.flush_reg(fb, h, rt);
                    let faddr = insn.func as usize;
                    let op_val = fb.ins().iconst(types::I32, opcode as i64);
                    if let Some(&direct) = h.local_hot.get(&faddr) {
                        fb.ins().call(direct, &[h.dev_ptr, op_val]);
                    } else {
                        let fptr = fb.ins().iconst(h.ptr_ty, faddr as i64);
                        fb.ins().call(h.h_call_su, &[h.dev_ptr, fptr, op_val]);
                    }
                }
                _ => {}
            }
        }
        _ => {
            // Reserved / no-op on RSP
        }
    }
}

/// Run one interpreter step on RSP (used for rare edge cases like single-step or branch-in-delay-slot).
fn step_rsp_interpreter_one(device: &mut device::Device) -> bool {
    device.rsp.cpu.gpr[0] = 0;
    let instruction = device.rsp.cpu.instructions
        [(device.rsp.regs2[device::rsp_interface::SP_PC_REG] / 4) as usize];
    device.rsp.cpu.instruction_type = instruction.instruction_type;
    (instruction.func)(device, instruction.opcode);

    let mut done = false;
    match device.rsp.cpu.branch_state.state {
        device::cpu::State::Step => {
            device.rsp.regs2[device::rsp_interface::SP_PC_REG] += 4;
            if device.rsp.cpu.broken {
                done = true;
            }
        }
        device::cpu::State::Take => {
            device.rsp.regs2[device::rsp_interface::SP_PC_REG] += 4;
            device.rsp.cpu.branch_state.state = device::cpu::State::DelaySlotTaken;
        }
        device::cpu::State::NotTaken => {
            device.rsp.regs2[device::rsp_interface::SP_PC_REG] += 4;
            device.rsp.cpu.branch_state.state = device::cpu::State::DelaySlotNotTaken;
        }
        device::cpu::State::DelaySlotTaken => {
            device.rsp.regs2[device::rsp_interface::SP_PC_REG] = device.rsp.cpu.branch_state.pc;
            device.rsp.cpu.branch_state.state = device::cpu::State::Step;
            if device.rsp.cpu.broken {
                done = true;
            }
        }
        device::cpu::State::DelaySlotNotTaken => {
            device.rsp.regs2[device::rsp_interface::SP_PC_REG] += 4;
            device.rsp.cpu.branch_state.state = device::cpu::State::Step;
            if device.rsp.cpu.broken {
                done = true;
            }
        }
        device::cpu::State::Discard => {
            device.rsp.regs2[device::rsp_interface::SP_PC_REG] += 8;
            device.rsp.cpu.branch_state.state = device::cpu::State::Step;
        }
        device::cpu::State::Exception => {
            device.rsp.cpu.branch_state.state = device::cpu::State::Step;
        }
        device::cpu::State::TakeAddressError | device::cpu::State::DelaySlotAddressError => {
            unreachable!()
        }
    }
    device.rsp.regs2[device::rsp_interface::SP_PC_REG] &= 0xFFC;

    let advance = (device.rsp.cpu.instruction_type == device.rsp.cpu.last_instruction_type)
        | device.rsp.cpu.pipeline_full;
    device.rsp.cpu.cycle_counter += u64::from(advance);
    device.rsp.cpu.pipeline_full = !advance;
    device.rsp.cpu.last_instruction_type = device.rsp.cpu.instruction_type;

    done || device.rsp.cpu.sync_point
}

pub fn run(device: &mut device::Device) -> u64 {
    if device.jit.verify_rsp {
        return run_verified(device);
    }
    run_jit_inner(device)
}

fn run_jit_inner(device: &mut device::Device) -> u64 {
    // Take ownership of RspJit temporarily so we can pass `&mut Device` cleanly
    let mut jit = device
        .jit
        .rsp
        .take()
        .unwrap_or_else(|| Box::new(RspJit::new()));

    device.rsp.cpu.broken = false;
    device.rsp.cpu.cycle_counter = 0;
    device.rsp.cpu.running = true;

    // Fast fallback if entering in single-step mode
    if device.rsp.cpu.sync_point {
        step_rsp_interpreter_one(device);
        device.rsp.cpu.running = false;
        device.jit.rsp = Some(jit);
        return device::rsp_cpu::elapsed_cpu_cycles(device);
    }

    if device.jit.rsp_dirty || jit.active_entries.is_null() {
        jit.mark_dirty();
        device.jit.rsp_dirty = false;
        jit.ensure_active_program(&device.rsp.mem[IMEM_SIZE..IMEM_SIZE * 2]);
    }

    // Handle any pending delay slot on entry
    while device.rsp.cpu.branch_state.state != device::cpu::State::Step {
        if step_rsp_interpreter_one(device) {
            device.rsp.cpu.running = false;
            device.jit.rsp = Some(jit);
            return device::rsp_cpu::elapsed_cpu_cycles(device);
        }
    }

    // Keep RspJitCtx live across EXIT_CONTINUE hops (jr/jalr) to avoid bouncing
    // pipeline state through Device on every indirect jump!
    let mut ctx = RspJitCtx {
        cycles: device.rsp.cpu.cycle_counter,
        pc: device.rsp.regs2[device::rsp_interface::SP_PC_REG] & 0xFFC,
        last_ty: match device.rsp.cpu.last_instruction_type {
            InstructionType::Su => TY_SU,
            InstructionType::Vu => TY_VU,
        },
        pipe_full: device.rsp.cpu.pipeline_full as u8,
        exit_reason: EXIT_CONTINUE,
        _pad: 0,
    };

    loop {
        if device.jit.rsp_dirty {
            jit.mark_dirty();
            device.jit.rsp_dirty = false;
            jit.ensure_active_program(&device.rsp.mem[IMEM_SIZE..IMEM_SIZE * 2]);
        }

        let func = jit.get_or_compile_entry(&device.rsp.cpu.instructions, ctx.pc);

        unsafe {
            func(device as *mut device::Device, &mut ctx as *mut RspJitCtx);
        }

        match ctx.exit_reason {
            EXIT_CONTINUE => {
                ctx.pc &= 0xFFC;
                continue;
            }
            EXIT_BROKEN => {
                device.rsp.cpu.broken = true;
                break;
            }
            EXIT_SYNC_POINT => {
                device.rsp.cpu.sync_point = true;
                break;
            }
            EXIT_INTERP_STEP => {
                device.rsp.cpu.gpr[0] = 0;
                device.rsp.cpu.cycle_counter = ctx.cycles;
                device.rsp.regs2[device::rsp_interface::SP_PC_REG] = ctx.pc & 0xFFC;
                device.rsp.cpu.last_instruction_type = if ctx.last_ty == TY_VU {
                    InstructionType::Vu
                } else {
                    InstructionType::Su
                };
                device.rsp.cpu.pipeline_full = ctx.pipe_full != 0;

                if step_rsp_interpreter_one(device) {
                    device.rsp.cpu.running = false;
                    device.jit.rsp = Some(jit);
                    return device::rsp_cpu::elapsed_cpu_cycles(device);
                }
                while device.rsp.cpu.branch_state.state != device::cpu::State::Step {
                    if step_rsp_interpreter_one(device) {
                        device.rsp.cpu.running = false;
                        device.jit.rsp = Some(jit);
                        return device::rsp_cpu::elapsed_cpu_cycles(device);
                    }
                }
                ctx.cycles = device.rsp.cpu.cycle_counter;
                ctx.pc = device.rsp.regs2[device::rsp_interface::SP_PC_REG] & 0xFFC;
                ctx.last_ty = match device.rsp.cpu.last_instruction_type {
                    InstructionType::Su => TY_SU,
                    InstructionType::Vu => TY_VU,
                };
                ctx.pipe_full = device.rsp.cpu.pipeline_full as u8;
            }
            _ => unreachable!(),
        }
    }

    device.rsp.cpu.gpr[0] = 0;
    device.rsp.cpu.cycle_counter = ctx.cycles;
    device.rsp.regs2[device::rsp_interface::SP_PC_REG] = ctx.pc & 0xFFC;
    device.rsp.cpu.last_instruction_type = if ctx.last_ty == TY_VU {
        InstructionType::Vu
    } else {
        InstructionType::Su
    };
    device.rsp.cpu.pipeline_full = ctx.pipe_full != 0;
    device.rsp.cpu.running = false;
    device.jit.rsp = Some(jit);
    device::rsp_cpu::elapsed_cpu_cycles(device)
}

/// Differential lockstep verifier (`GOPHER64_VERIFY_RSP_JIT=1`):
/// Snapshots RSP state before every burst, runs the reference interpreter AND the JIT
/// on identical starting state, and panics on ANY single-bit divergence!
fn run_verified(device: &mut device::Device) -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static VERIFIED_BURSTS: AtomicU64 = AtomicU64::new(0);
    static TOTAL_BURSTS: AtomicU64 = AtomicU64::new(0);

    let pre_rsp = device.rsp.clone();
    let pre_dpc = device.rdp.regs_dpc;
    let pre_rdp_last_status = device.rdp.last_status_value;
    let pre_rdp_wait_frozen = device.rdp.wait_frozen;
    let pre_events = device.cpu.events;

    let jit_cycles = run_jit_inner(device);
    let total = TOTAL_BURSTS.fetch_add(1, Ordering::Relaxed) + 1;

    // If DMA or DPC command submission changed events/rdp, skip re-running side-effecting burst
    let had_external_io = device.cpu.events != pre_events || device.rdp.regs_dpc != pre_dpc;
    if !had_external_io {
        let post_jit = device.rsp.clone();
        let post_rdp_last_status = device.rdp.last_status_value;
        let post_rdp_wait_frozen = device.rdp.wait_frozen;
        device.rsp = pre_rsp;
        device.rdp.last_status_value = pre_rdp_last_status;
        device.rdp.wait_frozen = pre_rdp_wait_frozen;
        let interp_cycles = device::rsp_cpu::run_interpreter(device);

        assert_eq!(
            jit_cycles, interp_cycles,
            "RSP JIT cycle mismatch! pc={:#x} jit={} interp={}",
            post_jit.regs2[0], jit_cycles, interp_cycles
        );
        assert_eq!(
            post_jit.regs2[0], device.rsp.regs2[0],
            "RSP JIT SP_PC mismatch!"
        );
        assert_eq!(
            post_jit.cpu.broken, device.rsp.cpu.broken,
            "RSP JIT broken flag mismatch!"
        );
        assert_eq!(
            post_jit.cpu.sync_point, device.rsp.cpu.sync_point,
            "RSP JIT sync_point mismatch!"
        );
        assert_eq!(
            post_jit.cpu.pipeline_full, device.rsp.cpu.pipeline_full,
            "RSP JIT pipeline_full mismatch!"
        );
        assert_eq!(
            post_jit.cpu.last_instruction_type == InstructionType::Vu,
            device.rsp.cpu.last_instruction_type == InstructionType::Vu,
            "RSP JIT last_instruction_type mismatch!"
        );
        for r in 0..32 {
            assert_eq!(
                post_jit.cpu.gpr[r], device.rsp.cpu.gpr[r],
                "RSP JIT GPR[{}] mismatch! jit={:#x} interp={:#x}",
                r, post_jit.cpu.gpr[r], device.rsp.cpu.gpr[r]
            );
        }
        for v in 0..32 {
            let a: u128 = unsafe { std::mem::transmute(post_jit.cpu.vpr[v]) };
            let b: u128 = unsafe { std::mem::transmute(device.rsp.cpu.vpr[v]) };
            assert_eq!(
                a, b,
                "RSP JIT VPR[{}] mismatch! jit={:#034x} interp={:#034x}",
                v, a, b
            );
        }
        assert_eq!(
            post_jit.mem[..IMEM_SIZE],
            device.rsp.mem[..IMEM_SIZE],
            "RSP JIT DMEM mismatch!"
        );
        // Restore JIT post state (identical)
        assert_eq!(post_rdp_last_status, device.rdp.last_status_value);
        assert_eq!(post_rdp_wait_frozen, device.rdp.wait_frozen);
        device.rsp = post_jit;

        let verified = VERIFIED_BURSTS.fetch_add(1, Ordering::Relaxed) + 1;
        if verified % 1000 == 0 {
            eprintln!("[RSP-VERIFY] passed {verified} verified bursts ({total} total bursts)");
        }
    }

    jit_cycles
}
