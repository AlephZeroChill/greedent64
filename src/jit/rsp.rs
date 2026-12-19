use crate::device;
use crate::device::rsp_cpu::InstructionType;
use cranelift_codegen::Context;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, ConstantData, InstBuilder, MemFlagsData, Type, Value, types,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Linkage, Module};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use std::mem::{ManuallyDrop, offset_of};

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
    module: ManuallyDrop<JITModule>,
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

impl Drop for RspJit {
    fn drop(&mut self) {
        self.programs.clear();
        self.active_entries = std::ptr::null_mut();
        unsafe {
            let m = ManuallyDrop::take(&mut self.module);
            m.free_memory();
        }
    }
}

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

extern "C" fn rsp_helper_mfc0(device: *mut device::Device, ctx: *mut RspJitCtx, opcode: u32) -> u8 {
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

extern "C" fn rsp_helper_mtc0(device: *mut device::Device, ctx: *mut RspJitCtx, opcode: u32) -> u8 {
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
    for chunk in imem.as_chunks::<8>().0 {
        let w = u64::from_ne_bytes(*chunk);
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
        2..=7 => true,                       // J, JAL, BEQ, BNE, BLEZ, BGTZ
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
                if let Some(target) = branch_target(pc, op)
                    && leaders.insert(target)
                {
                    queue.push_back(target);
                }
                // Conditional branches also fall through to pc + 8
                let unconditional =
                    matches!(op >> 26, 2 | 3) || ((op >> 26) == 0 && matches!(op & 0x3F, 8 | 9));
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

        let mut module = super::create_jit_module(&symbols, "speed");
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

        let fn_call_vu = decl(
            &mut module,
            "rsp_helper_call_vu",
            &[ptr_ty, ptr_ty, types::I32],
            &[],
        );
        let fn_call_su = decl(
            &mut module,
            "rsp_helper_call_su",
            &[ptr_ty, ptr_ty, types::I32],
            &[],
        );
        let fn_mfc0 = decl(
            &mut module,
            "rsp_helper_mfc0",
            &[ptr_ty, ptr_ty, types::I32],
            &[types::I8],
        );
        let fn_mtc0 = decl(
            &mut module,
            "rsp_helper_mtc0",
            &[ptr_ty, ptr_ty, types::I32],
            &[types::I8],
        );
        let fn_lh_slow = decl(
            &mut module,
            "rsp_helper_lh_slow",
            &[ptr_ty, types::I32],
            &[types::I32],
        );
        let fn_lhu_slow = decl(
            &mut module,
            "rsp_helper_lhu_slow",
            &[ptr_ty, types::I32],
            &[types::I32],
        );
        let fn_lw_slow = decl(
            &mut module,
            "rsp_helper_lw_slow",
            &[ptr_ty, types::I32],
            &[types::I32],
        );
        let fn_sh_slow = decl(
            &mut module,
            "rsp_helper_sh_slow",
            &[ptr_ty, types::I32, types::I32],
            &[],
        );
        let fn_sw_slow = decl(
            &mut module,
            "rsp_helper_sw_slow",
            &[ptr_ty, types::I32, types::I32],
            &[],
        );

        let mut hot_helpers = FxHashMap::default();
        for &(name, _, rust_fn_addr) in &direct_table {
            let fid = decl(&mut module, name, &[ptr_ty, types::I32], &[]);
            hot_helpers.insert(rust_fn_addr, fid);
        }

        let ctx = module.make_context();
        Self {
            module: ManuallyDrop::new(module),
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
        let h_call_vu = self
            .module
            .declare_func_in_func(self.fn_call_vu, &mut self.ctx.func);
        let h_call_su = self
            .module
            .declare_func_in_func(self.fn_call_su, &mut self.ctx.func);
        let h_mfc0 = self
            .module
            .declare_func_in_func(self.fn_mfc0, &mut self.ctx.func);
        let h_mtc0 = self
            .module
            .declare_func_in_func(self.fn_mtc0, &mut self.ctx.func);
        let h_lh_slow = self
            .module
            .declare_func_in_func(self.fn_lh_slow, &mut self.ctx.func);
        let h_lhu_slow = self
            .module
            .declare_func_in_func(self.fn_lhu_slow, &mut self.ctx.func);
        let h_lw_slow = self
            .module
            .declare_func_in_func(self.fn_lw_slow, &mut self.ctx.func);
        let h_sh_slow = self
            .module
            .declare_func_in_func(self.fn_sh_slow, &mut self.ctx.func);
        let h_sw_slow = self
            .module
            .declare_func_in_func(self.fn_sw_slow, &mut self.ctx.func);

        let mut local_hot = FxHashMap::default();
        for (&rust_addr, &fid) in &self.hot_helpers {
            local_hot.insert(
                rust_addr,
                self.module.declare_func_in_func(fid, &mut self.ctx.func),
            );
        }

        let off_gpr = offset_of!(device::Device, rsp.cpu.gpr) as i32;
        let off_vpr = offset_of!(device::Device, rsp.cpu.vpr) as i32;
        let off_acch = offset_of!(device::Device, rsp.cpu.acch) as i32;
        let off_accm = offset_of!(device::Device, rsp.cpu.accm) as i32;
        let off_accl = offset_of!(device::Device, rsp.cpu.accl) as i32;
        let off_vcol = offset_of!(device::Device, rsp.cpu.vcol) as i32;
        let off_vcoh = offset_of!(device::Device, rsp.cpu.vcoh) as i32;
        let off_vccl = offset_of!(device::Device, rsp.cpu.vccl) as i32;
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
        let init_pipe_full = fb
            .ins()
            .load(types::I8, trusted, ctx_ptr, off_ctx_pipe_full);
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
            off_vpr,
            off_acch,
            off_accm,
            off_accl,
            off_vcol,
            off_vcoh,
            off_vccl,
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
            let mut vpr_cache = VprCache::new();
            let mut pc = start_pc;

            loop {
                let insn = instrs[(pc >> 2) as usize];
                let op = insn.opcode;

                if is_break(op) {
                    vpr_cache.flush_all(&mut fb, &helpers);
                    reg_cache.flush_all(&mut fb, &helpers);
                    // rsp_cpu::run breaks before updating cycle_counter / pipeline state
                    pipe.flush(&mut fb, &helpers);
                    let next_pc = pc.wrapping_add(4) & 0xFFC;
                    helpers.emit_exit(&mut fb, next_pc, EXIT_BROKEN);
                    break;
                }

                if is_cop0_op(op) {
                    vpr_cache.flush_all(&mut fb, &helpers);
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

                    // Rare edge cases: branch/cop0 in a delay slot, or a 2-instruction
                    // conditional poll loop (upstream #1481 sets sync_point on taken
                    // branch to `pc - 4`) -> defer to interpreter for exact sync_point timing.
                    let is_two_insn_poll_branch = !matches!(op >> 26, 0 | 2 | 3)
                        && branch_target(pc, op) == Some(pc.wrapping_sub(4) & 0xFFC);
                    if is_branch_or_jump(ds_op) || is_cop0_op(ds_op) || is_two_insn_poll_branch {
                        vpr_cache.flush_all(&mut fb, &helpers);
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
                        vpr_cache.flush_all(&mut fb, &helpers);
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

                    emit_rsp_normal_op(&mut fb, &helpers, &mut reg_cache, &mut vpr_cache, ds_insn);
                    pipe.step(
                        &mut fb,
                        &helpers,
                        if is_vu_op(ds_op) { TY_VU } else { TY_SU },
                    );

                    // 3. Flush VPR/GPR cache & cycle delta before control transfer
                    vpr_cache.flush_all(&mut fb, &helpers);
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
                emit_rsp_normal_op(&mut fb, &helpers, &mut reg_cache, &mut vpr_cache, insn);
                pipe.step(&mut fb, &helpers, if is_vu_op(op) { TY_VU } else { TY_SU });

                let next_pc = pc.wrapping_add(4) & 0xFFC;
                if leaders.contains(&next_pc) {
                    vpr_cache.flush_all(&mut fb, &helpers);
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
    off_vpr: i32,
    off_acch: i32,
    off_accm: i32,
    off_accl: i32,
    off_vcol: i32,
    off_vcoh: i32,
    off_vccl: i32,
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
        fb.ins()
            .store(trusted, pc_val, self.ctx_ptr, self.off_ctx_pc);
        fb.ins()
            .store(trusted, r_val, self.ctx_ptr, self.off_ctx_exit);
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
        let v = fb.ins().load(
            types::I32,
            MemFlagsData::new().with_notrap(),
            h.dev_ptr,
            h.off_gpr + (r as i32) * 4,
        );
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
            fb.ins().store(
                MemFlagsData::new().with_notrap(),
                v,
                h.dev_ptr,
                h.off_gpr + (r as i32) * 4,
            );
        }
        self.dirty &= !(1u32 << r);
    }

    fn flush_all(&mut self, fb: &mut FunctionBuilder, h: &Helpers) {
        let mut mask = self.dirty;
        while mask != 0 {
            let r = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(v) = self.vals[r] {
                fb.ins().store(
                    MemFlagsData::new().with_notrap(),
                    v,
                    h.dev_ptr,
                    h.off_gpr + (r as i32) * 4,
                );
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

/// Per-basic-block 128-bit SIMD register cache for RSP VPRs, 48-bit accumulators,
/// and carry/compare flags (`I16X8`). Keeps hot MAC chains (`vmulf`/`vmacf`/`vmad*`)
/// resident in XMM (x86-64) or NEON V-registers (AArch64) with zero C-ABI calls!
struct VprCache {
    vpr: [Option<Value>; 32],
    vpr_dirty: u32,
    acch: Option<Value>,
    accm: Option<Value>,
    accl: Option<Value>,
    vcol: Option<Value>,
    vcoh: Option<Value>,
    vccl: Option<Value>,
    acc_dirty: u8, // bits: 0=acch, 1=accm, 2=accl, 3=vcol, 4=vcoh, 5=vccl
}

impl VprCache {
    fn new() -> Self {
        Self {
            vpr: [None; 32],
            vpr_dirty: 0,
            acch: None,
            accm: None,
            accl: None,
            vcol: None,
            vcoh: None,
            vccl: None,
            acc_dirty: 0,
        }
    }

    fn read_vpr(&mut self, fb: &mut FunctionBuilder, h: &Helpers, r: usize) -> Value {
        if let Some(v) = self.vpr[r] {
            return v;
        }
        let v = fb.ins().load(
            types::I16X8,
            MemFlagsData::new().with_notrap(),
            h.dev_ptr,
            h.off_vpr + (r as i32) * 16,
        );
        self.vpr[r] = Some(v);
        v
    }

    fn write_vpr(&mut self, r: usize, v: Value) {
        self.vpr[r] = Some(v);
        self.vpr_dirty |= 1u32 << r;
    }

    fn flush_vpr(&mut self, fb: &mut FunctionBuilder, h: &Helpers, r: usize) {
        if (self.vpr_dirty & (1u32 << r)) != 0 {
            if let Some(v) = self.vpr[r] {
                fb.ins().store(
                    MemFlagsData::new().with_notrap(),
                    v,
                    h.dev_ptr,
                    h.off_vpr + (r as i32) * 16,
                );
            }
            self.vpr_dirty &= !(1u32 << r);
        }
    }

    fn invalidate_vpr(&mut self, r: usize) {
        self.vpr[r] = None;
        self.vpr_dirty &= !(1u32 << r);
    }

    fn read_special(&mut self, fb: &mut FunctionBuilder, h: &Helpers, slot: u8) -> Value {
        let (field, off) = match slot {
            0 => (&mut self.acch, h.off_acch),
            1 => (&mut self.accm, h.off_accm),
            2 => (&mut self.accl, h.off_accl),
            3 => (&mut self.vcol, h.off_vcol),
            4 => (&mut self.vcoh, h.off_vcoh),
            5 => (&mut self.vccl, h.off_vccl),
            _ => unreachable!(),
        };
        if let Some(v) = *field {
            return v;
        }
        let v = fb.ins().load(
            types::I16X8,
            MemFlagsData::new().with_notrap(),
            h.dev_ptr,
            off,
        );
        *field = Some(v);
        v
    }

    fn write_special(&mut self, slot: u8, v: Value) {
        match slot {
            0 => self.acch = Some(v),
            1 => self.accm = Some(v),
            2 => self.accl = Some(v),
            3 => self.vcol = Some(v),
            4 => self.vcoh = Some(v),
            5 => self.vccl = Some(v),
            _ => unreachable!(),
        }
        self.acc_dirty |= 1u8 << slot;
    }

    fn flush_all(&mut self, fb: &mut FunctionBuilder, h: &Helpers) {
        let trusted = MemFlagsData::new().with_notrap();
        let mut mask = self.vpr_dirty;
        while mask != 0 {
            let r = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(v) = self.vpr[r] {
                fb.ins()
                    .store(trusted, v, h.dev_ptr, h.off_vpr + (r as i32) * 16);
            }
        }
        self.vpr_dirty = 0;

        let special_slots: [(u8, Option<Value>, i32); 6] = [
            (0, self.acch, h.off_acch),
            (1, self.accm, h.off_accm),
            (2, self.accl, h.off_accl),
            (3, self.vcol, h.off_vcol),
            (4, self.vcoh, h.off_vcoh),
            (5, self.vccl, h.off_vccl),
        ];
        for (bit, val_opt, off) in special_slots {
            if (self.acc_dirty & (1u8 << bit)) != 0
                && let Some(v) = val_opt
            {
                fb.ins().store(trusted, v, h.dev_ptr, off);
            }
        }
        self.acc_dirty = 0;
    }

    fn invalidate_all(&mut self) {
        self.vpr = [None; 32];
        self.vpr_dirty = 0;
        self.acch = None;
        self.accm = None;
        self.accl = None;
        self.vcol = None;
        self.vcoh = None;
        self.vccl = None;
        self.acc_dirty = 0;
    }
}

/// Broadcast/shuffle `vt` according to RSP element selector `ve` (`0..16`).
/// Exact match to `device.rsp.cpu.shuffle[ve]` in `src/device/rsp_cpu.rs`.
fn emit_vte(fb: &mut FunctionBuilder, vt_val: Value, ve: usize) -> Value {
    if ve <= 1 {
        return vt_val;
    }
    if ve >= 8 {
        let lane = (7 - (ve - 8)) as u8;
        let elem = fb.ins().extractlane(vt_val, lane);
        return fb.ins().splat(types::I16X8, elem);
    }
    let mask_bytes: [u8; 16] = match ve {
        2 => [2, 3, 2, 3, 6, 7, 6, 7, 10, 11, 10, 11, 14, 15, 14, 15],
        3 => [0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13],
        4 => [6, 7, 6, 7, 6, 7, 6, 7, 14, 15, 14, 15, 14, 15, 14, 15],
        5 => [4, 5, 4, 5, 4, 5, 4, 5, 12, 13, 12, 13, 12, 13, 12, 13],
        6 => [2, 3, 2, 3, 2, 3, 2, 3, 10, 11, 10, 11, 10, 11, 10, 11],
        7 => [0, 1, 0, 1, 0, 1, 0, 1, 8, 9, 8, 9, 8, 9, 8, 9],
        _ => unreachable!(),
    };
    let imm = fb
        .func
        .dfg
        .immediates
        .push(ConstantData::from(mask_bytes.as_slice()));
    let vt_b = fb.ins().bitcast(types::I8X16, MemFlagsData::new(), vt_val);
    let shuf_b = fb.ins().shuffle(vt_b, vt_b, imm);
    fb.ins().bitcast(types::I16X8, MemFlagsData::new(), shuf_b)
}

/// Saturating signed narrow of `(acch << 16 | accm)` (exact equivalent of `_mm_packs_epi32(unpacklo, unpackhi)`).
fn emit_pack_acch_accm(fb: &mut FunctionBuilder, accm: Value, acch: Value) -> Value {
    let accm_b = fb.ins().bitcast(types::I8X16, MemFlagsData::new(), accm);
    let acch_b = fb.ins().bitcast(types::I8X16, MemFlagsData::new(), acch);
    let lo_mask: [u8; 16] = [0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23];
    let hi_mask: [u8; 16] = [8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31];
    let lo_imm = fb
        .func
        .dfg
        .immediates
        .push(ConstantData::from(lo_mask.as_slice()));
    let hi_imm = fb
        .func
        .dfg
        .immediates
        .push(ConstantData::from(hi_mask.as_slice()));
    let lo_b = fb.ins().shuffle(accm_b, acch_b, lo_imm);
    let hi_b = fb.ins().shuffle(accm_b, acch_b, hi_imm);
    let lo_32 = fb.ins().bitcast(types::I32X4, MemFlagsData::new(), lo_b);
    let hi_32 = fb.ins().bitcast(types::I32X4, MemFlagsData::new(), hi_b);
    fb.ins().snarrow(lo_32, hi_32)
}

/// Clamp low-acc signed (`vmadl` / `vmadn` output clamp).
fn emit_clamp_accl(fb: &mut FunctionBuilder, acch: Value, accm: Value, accl: Value) -> Value {
    let s15 = fb.ins().iconst(types::I32, 15);
    let z16 = fb.ins().iconst(types::I16, 0);
    let vzero = fb.ins().splat(types::I16X8, z16);
    let nhi = fb.ins().sshr(acch, s15);
    let nmd = fb.ins().sshr(accm, s15);
    let shi = fb.ins().icmp(IntCC::Equal, nhi, acch);
    let smd = fb.ins().icmp(IntCC::Equal, nhi, nmd);
    let cmask = fb.ins().band(smd, shi);
    let cval = fb.ins().icmp(IntCC::Equal, nhi, vzero);
    fb.ins().bitselect(cmask, accl, cval)
}

/// Portable 8-lane signed 16x16->32 widening multiply returning `(lo_i16x8, hi_i16x8)`.
/// Uses `swiden_low`/`swiden_high` + `imul.i32x4` (supported natively on both x86-64 and AArch64 NEON `smull`).
fn emit_smul_lo_hi(fb: &mut FunctionBuilder, a: Value, b: Value) -> (Value, Value) {
    let a_lo = fb.ins().swiden_low(a);
    let b_lo = fb.ins().swiden_low(b);
    let p_lo = fb.ins().imul(a_lo, b_lo);
    let a_hi = fb.ins().swiden_high(a);
    let b_hi = fb.ins().swiden_high(b);
    let p_hi = fb.ins().imul(a_hi, b_hi);

    let p_lo_b = fb.ins().bitcast(types::I8X16, MemFlagsData::new(), p_lo);
    let p_hi_b = fb.ins().bitcast(types::I8X16, MemFlagsData::new(), p_hi);
    let lo_mask: [u8; 16] = [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29];
    let hi_mask: [u8; 16] = [2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31];
    let lo_imm = fb
        .func
        .dfg
        .immediates
        .push(ConstantData::from(lo_mask.as_slice()));
    let hi_imm = fb
        .func
        .dfg
        .immediates
        .push(ConstantData::from(hi_mask.as_slice()));
    let lo_b = fb.ins().shuffle(p_lo_b, p_hi_b, lo_imm);
    let hi_b = fb.ins().shuffle(p_lo_b, p_hi_b, hi_imm);
    let lo = fb.ins().bitcast(types::I16X8, MemFlagsData::new(), lo_b);
    let hi = fb.ins().bitcast(types::I16X8, MemFlagsData::new(), hi_b);
    (lo, hi)
}

/// Portable 8-lane unsigned 16x16->32 widening multiply returning `(lo_i16x8, hi_i16x8)`.
/// Uses `uwiden_low`/`uwiden_high` + `imul.i32x4` (supported natively on both x86-64 and AArch64 NEON `umull`).
fn emit_umul_lo_hi(fb: &mut FunctionBuilder, a: Value, b: Value) -> (Value, Value) {
    let a_lo = fb.ins().uwiden_low(a);
    let b_lo = fb.ins().uwiden_low(b);
    let p_lo = fb.ins().imul(a_lo, b_lo);
    let a_hi = fb.ins().uwiden_high(a);
    let b_hi = fb.ins().uwiden_high(b);
    let p_hi = fb.ins().imul(a_hi, b_hi);

    let p_lo_b = fb.ins().bitcast(types::I8X16, MemFlagsData::new(), p_lo);
    let p_hi_b = fb.ins().bitcast(types::I8X16, MemFlagsData::new(), p_hi);
    let lo_mask: [u8; 16] = [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29];
    let hi_mask: [u8; 16] = [2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31];
    let lo_imm = fb
        .func
        .dfg
        .immediates
        .push(ConstantData::from(lo_mask.as_slice()));
    let hi_imm = fb
        .func
        .dfg
        .immediates
        .push(ConstantData::from(hi_mask.as_slice()));
    let lo_b = fb.ins().shuffle(p_lo_b, p_hi_b, lo_imm);
    let hi_b = fb.ins().shuffle(p_lo_b, p_hi_b, hi_imm);
    let lo = fb.ins().bitcast(types::I16X8, MemFlagsData::new(), lo_b);
    let hi = fb.ins().bitcast(types::I16X8, MemFlagsData::new(), hi_b);
    (lo, hi)
}

/// Native portable Cranelift `I16X8` SIMD lowering for hot RSP VU vector instructions.
/// Returns `true` if lowered natively, `false` to fall back to `rsp_vu_instructions::*`.
fn emit_rsp_vu_simd(fb: &mut FunctionBuilder, h: &Helpers, vc: &mut VprCache, opcode: u32) -> bool {
    let func = opcode & 0x3F;
    let vt_idx = ((opcode >> 16) & 0x1F) as usize;
    let ve = ((opcode >> 21) & 0xF) as usize;
    let vs_idx = ((opcode >> 11) & 0x1F) as usize;
    let vd_idx = ((opcode >> 6) & 0x1F) as usize;

    match func {
        // VMULF (0) / VMULU (1)
        0 | 1 => {
            let vs = vc.read_vpr(fb, h, vs_idx);
            let vt = vc.read_vpr(fb, h, vt_idx);
            let vte = emit_vte(fb, vt, ve);
            let s1 = fb.ins().iconst(types::I32, 1);
            let s15 = fb.ins().iconst(types::I32, 15);
            let c_round = fb.ins().iconst(types::I16, -32768i16 as i64);
            let v_round = fb.ins().splat(types::I16X8, c_round);

            let (lo, hi) = emit_smul_lo_hi(fb, vs, vte);
            let sign1 = fb.ins().ushr(lo, s15);
            let lo_doubled = fb.ins().iadd(lo, lo);
            let sign2 = fb.ins().ushr(lo_doubled, s15);

            let accl = fb.ins().iadd(v_round, lo_doubled);
            let hi_shl = fb.ins().ishl(hi, s1);
            let signs = fb.ins().iadd(sign1, sign2);
            let accm = fb.ins().iadd(hi_shl, signs);
            let neg = fb.ins().sshr(accm, s15);
            let neq = fb.ins().icmp(IntCC::Equal, vs, vte);
            let acch = fb.ins().band_not(neg, neq); // _mm_andnot_si128(neq, neg)

            let vd = if func == 0 {
                let eq = fb.ins().band(neq, neg);
                fb.ins().iadd(accm, eq)
            } else {
                let res = fb.ins().bor(accm, neg);
                fb.ins().band_not(res, acch) // _mm_andnot_si128(acch, res)
            };
            vc.write_special(0, acch);
            vc.write_special(1, accm);
            vc.write_special(2, accl);
            vc.write_vpr(vd_idx, vd);
            true
        }
        // VMUDL (4)
        4 => {
            let vs = vc.read_vpr(fb, h, vs_idx);
            let vt = vc.read_vpr(fb, h, vt_idx);
            let vte = emit_vte(fb, vt, ve);
            let z16 = fb.ins().iconst(types::I16, 0);
            let vzero = fb.ins().splat(types::I16X8, z16);
            let (_, accl) = emit_umul_lo_hi(fb, vs, vte);
            vc.write_special(0, vzero);
            vc.write_special(1, vzero);
            vc.write_special(2, accl);
            vc.write_vpr(vd_idx, accl);
            true
        }
        // VMUDM (5) / VMUDN (6)
        5 | 6 => {
            let vs = vc.read_vpr(fb, h, vs_idx);
            let vt = vc.read_vpr(fb, h, vt_idx);
            let vte = emit_vte(fb, vt, ve);
            let s15 = fb.ins().iconst(types::I32, 15);
            let (accl, hi_u) = emit_umul_lo_hi(fb, vs, vte);
            let accm = if func == 5 {
                let sign = fb.ins().sshr(vs, s15);
                let vta = fb.ins().band(vte, sign);
                fb.ins().isub(hi_u, vta)
            } else {
                let sign = fb.ins().sshr(vte, s15);
                let vsa = fb.ins().band(vs, sign);
                fb.ins().isub(hi_u, vsa)
            };
            let acch = fb.ins().sshr(accm, s15);
            vc.write_special(0, acch);
            vc.write_special(1, accm);
            vc.write_special(2, accl);
            vc.write_vpr(vd_idx, if func == 5 { accm } else { accl });
            true
        }
        // VMUDH (7)
        7 => {
            let vs = vc.read_vpr(fb, h, vs_idx);
            let vt = vc.read_vpr(fb, h, vt_idx);
            let vte = emit_vte(fb, vt, ve);
            let z16 = fb.ins().iconst(types::I16, 0);
            let vzero = fb.ins().splat(types::I16X8, z16);
            let a_lo = fb.ins().swiden_low(vs);
            let b_lo = fb.ins().swiden_low(vte);
            let p_lo = fb.ins().imul(a_lo, b_lo);
            let a_hi = fb.ins().swiden_high(vs);
            let b_hi = fb.ins().swiden_high(vte);
            let p_hi = fb.ins().imul(a_hi, b_hi);
            let p_lo_b = fb.ins().bitcast(types::I8X16, MemFlagsData::new(), p_lo);
            let p_hi_b = fb.ins().bitcast(types::I8X16, MemFlagsData::new(), p_hi);
            let lo_mask: [u8; 16] = [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29];
            let hi_mask: [u8; 16] = [2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31];
            let lo_imm = fb
                .func
                .dfg
                .immediates
                .push(ConstantData::from(lo_mask.as_slice()));
            let hi_imm = fb
                .func
                .dfg
                .immediates
                .push(ConstantData::from(hi_mask.as_slice()));
            let accm_b = fb.ins().shuffle(p_lo_b, p_hi_b, lo_imm);
            let acch_b = fb.ins().shuffle(p_lo_b, p_hi_b, hi_imm);
            let accm = fb.ins().bitcast(types::I16X8, MemFlagsData::new(), accm_b);
            let acch = fb.ins().bitcast(types::I16X8, MemFlagsData::new(), acch_b);
            let vd = fb.ins().snarrow(p_lo, p_hi);
            vc.write_special(0, acch);
            vc.write_special(1, accm);
            vc.write_special(2, vzero);
            vc.write_vpr(vd_idx, vd);
            true
        }
        // VMACF (8) / VMACU (9)
        8 | 9 => {
            let vs = vc.read_vpr(fb, h, vs_idx);
            let vt = vc.read_vpr(fb, h, vt_idx);
            let vte = emit_vte(fb, vt, ve);
            let s1 = fb.ins().iconst(types::I32, 1);
            let s15 = fb.ins().iconst(types::I32, 15);
            let z16 = fb.ins().iconst(types::I16, 0);
            let vzero = fb.ins().splat(types::I16X8, z16);

            let (lo, hi) = emit_smul_lo_hi(fb, vs, vte);
            let carry = fb.ins().ushr(lo, s15);
            let hi_shl = fb.ins().ishl(hi, s1);
            let md = fb.ins().bor(hi_shl, carry);
            let lo_doubled = fb.ins().ishl(lo, s1);
            let hi_sign = fb.ins().sshr(hi, s15);

            let accl_old = vc.read_special(fb, h, 2);
            let accl = fb.ins().iadd(accl_old, lo_doubled);
            let sat_l = fb.ins().uadd_sat(accl_old, lo_doubled);
            let borrow_from_l = fb.ins().icmp(IntCC::NotEqual, sat_l, accl);

            let md_adjusted = fb.ins().isub(md, borrow_from_l);
            let zero_md = fb.ins().icmp(IntCC::Equal, md_adjusted, vzero);
            let borrow_to_h = fb.ins().band(zero_md, borrow_from_l);
            let hi_adjusted = fb.ins().isub(hi_sign, borrow_to_h);

            let accm_old = vc.read_special(fb, h, 1);
            let accm = fb.ins().iadd(accm_old, md_adjusted);
            let sat_m = fb.ins().uadd_sat(accm_old, md_adjusted);
            let borrow_from_m = fb.ins().icmp(IntCC::NotEqual, sat_m, accm);

            let acch_old = vc.read_special(fb, h, 0);
            let acch1 = fb.ins().iadd(acch_old, hi_adjusted);
            let acch = fb.ins().isub(acch1, borrow_from_m);

            let vd = if func == 8 {
                emit_pack_acch_accm(fb, accm, acch)
            } else {
                let mmask = fb.ins().sshr(accm, s15);
                let hmask = fb.ins().sshr(acch, s15);
                let md_res = fb.ins().bor(mmask, accm);
                let positive = fb.ins().icmp(IntCC::SignedGreaterThan, acch, vzero);
                let final_res = fb.ins().band_not(md_res, hmask);
                fb.ins().bor(positive, final_res)
            };
            vc.write_special(0, acch);
            vc.write_special(1, accm);
            vc.write_special(2, accl);
            vc.write_vpr(vd_idx, vd);
            true
        }
        // VMADL (12)
        12 => {
            let vs = vc.read_vpr(fb, h, vs_idx);
            let vt = vc.read_vpr(fb, h, vt_idx);
            let vte = emit_vte(fb, vt, ve);
            let z16 = fb.ins().iconst(types::I16, 0);
            let vzero = fb.ins().splat(types::I16X8, z16);

            let (_, hi) = emit_umul_lo_hi(fb, vs, vte);
            let accl_old = vc.read_special(fb, h, 2);
            let accl = fb.ins().iadd(accl_old, hi);
            let sat_l = fb.ins().uadd_sat(accl_old, hi);
            let borrow = fb.ins().icmp(IntCC::NotEqual, sat_l, accl);

            let accm_old = vc.read_special(fb, h, 1);
            let accm = fb.ins().isub(accm_old, borrow);
            let pos_borrow = fb.ins().isub(vzero, borrow);
            let sat_m = fb.ins().uadd_sat(accm_old, pos_borrow);
            let borrow_h = fb.ins().icmp(IntCC::NotEqual, sat_m, accm);

            let acch_old = vc.read_special(fb, h, 0);
            let acch = fb.ins().isub(acch_old, borrow_h);

            let vd = emit_clamp_accl(fb, acch, accm, accl);
            vc.write_special(0, acch);
            vc.write_special(1, accm);
            vc.write_special(2, accl);
            vc.write_vpr(vd_idx, vd);
            true
        }
        // VMADM (13) / VMADN (14)
        13 | 14 => {
            let vs = vc.read_vpr(fb, h, vs_idx);
            let vt = vc.read_vpr(fb, h, vt_idx);
            let vte = emit_vte(fb, vt, ve);
            let s15 = fb.ins().iconst(types::I32, 15);

            let (lo, hi_u) = emit_umul_lo_hi(fb, vs, vte);
            let hi0 = if func == 13 {
                let sign = fb.ins().sshr(vs, s15);
                let vta = fb.ins().band(vte, sign);
                fb.ins().isub(hi_u, vta)
            } else {
                let sign = fb.ins().sshr(vte, s15);
                let vsa = fb.ins().band(vs, sign);
                fb.ins().isub(hi_u, vsa)
            };

            let accl_old = vc.read_special(fb, h, 2);
            let accl = fb.ins().iadd(accl_old, lo);
            let sat_l = fb.ins().uadd_sat(accl_old, lo);
            let borrow = fb.ins().icmp(IntCC::NotEqual, sat_l, accl);

            let hi = fb.ins().isub(hi0, borrow);
            let accm_old = vc.read_special(fb, h, 1);
            let accm = fb.ins().iadd(accm_old, hi);
            let sat_m = fb.ins().uadd_sat(accm_old, hi);
            let borrow_h = fb.ins().icmp(IntCC::NotEqual, sat_m, accm);

            let hi_sign = fb.ins().sshr(hi, s15);
            let acch_old = vc.read_special(fb, h, 0);
            let acch1 = fb.ins().iadd(acch_old, hi_sign);
            let acch = fb.ins().isub(acch1, borrow_h);

            let vd = if func == 13 {
                emit_pack_acch_accm(fb, accm, acch)
            } else {
                emit_clamp_accl(fb, acch, accm, accl)
            };
            vc.write_special(0, acch);
            vc.write_special(1, accm);
            vc.write_special(2, accl);
            vc.write_vpr(vd_idx, vd);
            true
        }
        // VMADH (15)
        15 => {
            let vs = vc.read_vpr(fb, h, vs_idx);
            let vt = vc.read_vpr(fb, h, vt_idx);
            let vte = emit_vte(fb, vt, ve);

            let (lo, hi0) = emit_smul_lo_hi(fb, vs, vte);

            let accm_old = vc.read_special(fb, h, 1);
            let accm = fb.ins().iadd(accm_old, lo);
            let sat_m = fb.ins().uadd_sat(accm_old, lo);
            let borrow = fb.ins().icmp(IntCC::NotEqual, sat_m, accm);

            let hi = fb.ins().isub(hi0, borrow);
            let acch_old = vc.read_special(fb, h, 0);
            let acch = fb.ins().iadd(acch_old, hi);

            let vd = emit_pack_acch_accm(fb, accm, acch);
            vc.write_special(0, acch);
            vc.write_special(1, accm);
            vc.write_vpr(vd_idx, vd);
            true
        }
        // VADD (16)
        16 => {
            let vs = vc.read_vpr(fb, h, vs_idx);
            let vt = vc.read_vpr(fb, h, vt_idx);
            let vte = emit_vte(fb, vt, ve);
            let vcol = vc.read_special(fb, h, 3);
            let z16 = fb.ins().iconst(types::I16, 0);
            let vzero = fb.ins().splat(types::I16X8, z16);

            let sum = fb.ins().iadd(vs, vte);
            let accl = fb.ins().isub(sum, vcol);
            let minv = fb.ins().smin(vs, vte);
            let maxv = fb.ins().smax(vs, vte);
            let min_adj = fb.ins().ssub_sat(minv, vcol);
            let vd = fb.ins().sadd_sat(min_adj, maxv);

            vc.write_special(2, accl);
            vc.write_special(3, vzero);
            vc.write_special(4, vzero);
            vc.write_vpr(vd_idx, vd);
            true
        }
        // VSUB (17)
        17 => {
            let vs = vc.read_vpr(fb, h, vs_idx);
            let vt = vc.read_vpr(fb, h, vt_idx);
            let vte = emit_vte(fb, vt, ve);
            let vcol = vc.read_special(fb, h, 3);
            let z16 = fb.ins().iconst(types::I16, 0);
            let vzero = fb.ins().splat(types::I16X8, z16);

            let udiff = fb.ins().isub(vte, vcol);
            let sdiff = fb.ins().ssub_sat(vte, vcol);
            let accl = fb.ins().isub(vs, udiff);
            let ov = fb.ins().icmp(IntCC::SignedGreaterThan, sdiff, udiff);
            let sub_res = fb.ins().ssub_sat(vs, sdiff);
            let vd = fb.ins().sadd_sat(sub_res, ov);

            vc.write_special(2, accl);
            vc.write_special(3, vzero);
            vc.write_special(4, vzero);
            vc.write_vpr(vd_idx, vd);
            true
        }
        // VABS (19)
        19 => {
            let vs = vc.read_vpr(fb, h, vs_idx);
            let vt = vc.read_vpr(fb, h, vt_idx);
            let vte = emit_vte(fb, vt, ve);
            let z16 = fb.ins().iconst(types::I16, 0);
            let vzero = fb.ins().splat(types::I16X8, z16);
            let s15 = fb.ins().iconst(types::I32, 15);

            let vs0 = fb.ins().icmp(IntCC::Equal, vs, vzero);
            let slt = fb.ins().sshr(vs, s15);
            let r0 = fb.ins().band_not(vte, vs0);
            let r1 = fb.ins().bxor(r0, slt);
            let accl = fb.ins().isub(r1, slt);
            let vd = fb.ins().ssub_sat(r1, slt);

            vc.write_special(2, accl);
            vc.write_vpr(vd_idx, vd);
            true
        }
        // VADDC (20)
        20 => {
            let vs = vc.read_vpr(fb, h, vs_idx);
            let vt = vc.read_vpr(fb, h, vt_idx);
            let vte = emit_vte(fb, vt, ve);
            let z16 = fb.ins().iconst(types::I16, 0);
            let vzero = fb.ins().splat(types::I16X8, z16);

            let sum = fb.ins().uadd_sat(vs, vte);
            let accl = fb.ins().iadd(vs, vte);
            let vcol = fb.ins().icmp(IntCC::NotEqual, sum, accl);

            vc.write_special(2, accl);
            vc.write_special(3, vcol);
            vc.write_special(4, vzero);
            vc.write_vpr(vd_idx, accl);
            true
        }
        // VSUBC (21)
        21 => {
            let vs = vc.read_vpr(fb, h, vs_idx);
            let vt = vc.read_vpr(fb, h, vt_idx);
            let vte = emit_vte(fb, vt, ve);
            let z16 = fb.ins().iconst(types::I16, 0);
            let vzero = fb.ins().splat(types::I16X8, z16);

            let udiff = fb.ins().usub_sat(vs, vte);
            let equal = fb.ins().icmp(IntCC::Equal, vs, vte);
            let diff0 = fb.ins().icmp(IntCC::Equal, udiff, vzero);
            let vcoh = fb.ins().icmp(IntCC::NotEqual, vs, vte);
            let vcol = fb.ins().band_not(diff0, equal);
            let accl = fb.ins().isub(vs, vte);

            vc.write_special(2, accl);
            vc.write_special(3, vcol);
            vc.write_special(4, vcoh);
            vc.write_vpr(vd_idx, accl);
            true
        }
        // VSAR (29)
        29 => {
            let vd = match ve {
                0x8 => vc.read_special(fb, h, 0),
                0x9 => vc.read_special(fb, h, 1),
                0xa => vc.read_special(fb, h, 2),
                _ => {
                    let z16 = fb.ins().iconst(types::I16, 0);
                    fb.ins().splat(types::I16X8, z16)
                }
            };
            vc.write_vpr(vd_idx, vd);
            true
        }
        // VMRG (39)
        39 => {
            let vs = vc.read_vpr(fb, h, vs_idx);
            let vt = vc.read_vpr(fb, h, vt_idx);
            let vte = emit_vte(fb, vt, ve);
            let vccl = vc.read_special(fb, h, 5);
            let z16 = fb.ins().iconst(types::I16, 0);
            let vzero = fb.ins().splat(types::I16X8, z16);

            let accl = fb.ins().bitselect(vccl, vs, vte);
            vc.write_special(2, accl);
            vc.write_special(3, vzero);
            vc.write_special(4, vzero);
            vc.write_vpr(vd_idx, accl);
            true
        }
        // VAND (40) / VNAND (41) / VOR (42) / VNOR (43) / VXOR (44) / VNXOR (45)
        40..=45 => {
            let vs = vc.read_vpr(fb, h, vs_idx);
            let vt = vc.read_vpr(fb, h, vt_idx);
            let vte = emit_vte(fb, vt, ve);
            let res = match func {
                40 => fb.ins().band(vs, vte),
                41 => {
                    let t = fb.ins().band(vs, vte);
                    fb.ins().bnot(t)
                }
                42 => fb.ins().bor(vs, vte),
                43 => {
                    let t = fb.ins().bor(vs, vte);
                    fb.ins().bnot(t)
                }
                44 => fb.ins().bxor(vs, vte),
                45 => {
                    let t = fb.ins().bxor(vs, vte);
                    fb.ins().bnot(t)
                }
                _ => unreachable!(),
            };
            vc.write_special(2, res);
            vc.write_vpr(vd_idx, res);
            true
        }
        // VZERO (18, 22..28, 30, 31, 46, 47, 56..62)
        18 | 22..=28 | 30 | 31 | 46 | 47 | 56..=62 => {
            let vs = vc.read_vpr(fb, h, vs_idx);
            let vt = vc.read_vpr(fb, h, vt_idx);
            let vte = emit_vte(fb, vt, ve);
            let z16 = fb.ins().iconst(types::I16, 0);
            let vzero = fb.ins().splat(types::I16X8, z16);
            let accl = fb.ins().iadd(vs, vte);
            vc.write_special(2, accl);
            vc.write_vpr(vd_idx, vzero);
            true
        }
        // VNOP (55, 63)
        55 | 63 => true,
        _ => false,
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
                1 => fb
                    .ins()
                    .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, v_rs, 0), // BGEZ
                16 => {
                    let c = fb.ins().icmp_imm_s(IntCC::SignedLessThan, v_rs, 0);
                    let lp = fb.ins().iconst(types::I32, link_pc as i64);
                    regs.write(31, lp);
                    c
                }
                17 => {
                    let c = fb
                        .ins()
                        .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, v_rs, 0);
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
    vcache: &mut VprCache,
    insn: device::rsp_cpu::Instructions,
) {
    let opcode = insn.opcode;
    let trusted = MemFlagsData::new().with_notrap();

    // Pure VU vector ALU instruction: lower hot vector ops natively into portable I16X8 SIMD!
    if is_vu_op(opcode) {
        if emit_rsp_vu_simd(fb, h, vcache, opcode) {
            return;
        }
        vcache.flush_all(fb, h);
        let faddr = insn.func as usize;
        let op_val = fb.ins().iconst(types::I32, opcode as i64);
        if let Some(&direct) = h.local_hot.get(&faddr) {
            fb.ins().call(direct, &[h.dev_ptr, op_val]);
        } else {
            let fptr = fb.ins().iconst(h.ptr_ty, faddr as i64);
            fb.ins().call(h.h_call_vu, &[h.dev_ptr, fptr, op_val]);
        }
        vcache.invalidate_all();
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
                        let res = if sa == 0 {
                            v
                        } else {
                            fb.ins().ishl_imm_s(v, sa)
                        };
                        regs.write(rd, res);
                    }
                }
                2 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let res = if sa == 0 {
                            v
                        } else {
                            fb.ins().ushr_imm_s(v, sa)
                        };
                        regs.write(rd, res);
                    }
                }
                3 => {
                    if rd != 0 {
                        let v = regs.read(fb, h, rt);
                        let res = if sa == 0 {
                            v
                        } else {
                            fb.ins().sshr_imm_s(v, sa)
                        };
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
                43 if rd != 0 => {
                    let a = regs.read(fb, h, rs);
                    let b = regs.read(fb, h, rt);
                    let c = fb.ins().icmp(IntCC::UnsignedLessThan, a, b);
                    let res = fb.ins().uextend(types::I32, c);
                    regs.write(rd, res);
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
                let c = fb
                    .ins()
                    .icmp_imm_s(IntCC::SignedLessThan, a, imm_i16 as i64);
                let res = fb.ins().uextend(types::I32, c);
                regs.write(rt, res);
            }
        }
        11 => {
            if rt != 0 {
                let a = regs.read(fb, h, rs);
                let c =
                    fb.ins()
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

                let ok = fb
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, addr, 0xFFE);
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
                let callee = if op_hi == 33 {
                    h.h_lh_slow
                } else {
                    h.h_lhu_slow
                };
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

                let ok = fb
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, addr, 0xFFC);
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

            let ok = fb
                .ins()
                .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, addr, 0xFFE);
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

            let ok = fb
                .ins()
                .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, addr, 0xFFC);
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
        50 => {
            // LWC2: reads gpr[rs], writes vpr[rt] (or 8 VPRs for LTV rd==11)
            regs.flush_reg(fb, h, rs);
            if rd == 11 {
                vcache.flush_all(fb, h);
            } else {
                vcache.flush_vpr(fb, h, rt);
            }
            let faddr = insn.func as usize;
            let op_val = fb.ins().iconst(types::I32, opcode as i64);
            if let Some(&direct) = h.local_hot.get(&faddr) {
                fb.ins().call(direct, &[h.dev_ptr, op_val]);
            } else {
                let fptr = fb.ins().iconst(h.ptr_ty, faddr as i64);
                fb.ins().call(h.h_call_su, &[h.dev_ptr, fptr, op_val]);
            }
            if rd == 11 {
                vcache.invalidate_all();
            } else {
                vcache.invalidate_vpr(rt);
            }
        }
        58 => {
            // SWC2: reads gpr[rs] and vpr[rt] (or 8 VPRs for STV rd==11); never modifies VPRs/acc!
            regs.flush_reg(fb, h, rs);
            if rd == 11 {
                vcache.flush_all(fb, h);
            } else {
                vcache.flush_vpr(fb, h, rt);
            }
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
            vcache.flush_all(fb, h);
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
                    vcache.invalidate_all();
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
        if verified.is_multiple_of(1000) {
            eprintln!("[RSP-VERIFY] passed {verified} verified bursts ({total} total bursts)");
        }
    }

    jit_cycles
}
