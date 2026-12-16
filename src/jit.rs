//! Cross-platform Cranelift JIT compilers for Greedent64's VR4300 CPU and RSP.
//!
//! Targets x86-64 and AArch64 across Windows, macOS, and Linux with deterministic
//! IEEE-754 floating-point codegen (no implicit FMA contraction).
//!
//! Runtime environment toggles (accepts `GREEDENT64_*` or legacy `GOPHER64_*` prefix):
//! - `GREEDENT64_NO_JIT=1` — disable both CPU and RSP JITs (cycle-exact interpreter).
//! - `GREEDENT64_NO_CPU_JIT=1` — disable only the CPU JIT.
//! - `GREEDENT64_NO_RSP_JIT=1` — disable only the RSP JIT.
//! - `GREEDENT64_NO_TAIL_CHAIN=1` — disable direct/indirect L1 tail-call block chaining.
//! - `GREEDENT64_COUNT_PER_OP=<1..=8>` — override CPU cycles charged per instruction (default `1`).
//! - `GREEDENT64_JIT_STATS=1` — log periodic CPU JIT compile/flush counters to stderr.
//! - `GREEDENT64_VERIFY_CPU_JIT=1` — lockstep differential verifier for the CPU JIT.
//! - `GREEDENT64_VERIFY_RSP_JIT=1` — lockstep differential verifier for the RSP JIT.

use cranelift_codegen::settings::{self, Configurable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::default_libcall_names;

pub mod cpu;
pub mod rsp;

/// Number of 4 KiB RDRAM pages tracked by the CPU JIT (16 MiB / 4 KiB = 4096,
/// covering standard 8 MiB N64 RDRAM plus RMG-K `extraRam` above 0x8080_0000).
pub const CPU_JIT_PAGES: usize = 4096;
pub const CPU_JIT_PAGE_WORDS: usize = CPU_JIT_PAGES / 64;

/// Inline RDRAM code/dirty page tracking owned by [`JitState`].
///
/// Kept inline inside `Device` so Cranelift-generated stores can probe
/// `code_page_flags[phys >> 12]` and tail-call chains can test `any_dirty`
/// with a single base-relative load and zero pointer chasing.
pub(crate) struct CpuTracking {
    pub(crate) code_pages: [u64; CPU_JIT_PAGE_WORDS],
    /// Flat 1-byte-per-page flag (2 KiB inline) for fast SMC store guards.
    pub(crate) code_page_flags: [u8; CPU_JIT_PAGES],
    /// Flat 1-byte-per-page dirty bitmap (2 KiB inline) set by JIT fast stores & DMAs
    /// so rollback snapshots diff only pages written since the previous frame.
    pub(crate) rdram_dirty: [u8; CPU_JIT_PAGES],
    /// Per-page 4-byte-word compiled instruction bitmap (`1024` words/page -> `[u64; 16]`)
    /// so data writes in mixed code+data pages never thrash compiled code.
    pub(crate) code_words: Box<[[u64; 16]; CPU_JIT_PAGES]>,
    pub(crate) dirty_pages: [u64; CPU_JIT_PAGE_WORDS],
    pub(crate) any_dirty: bool,
    pub(crate) invalidate_all: bool,
    pub(crate) verify_all: bool,
    /// Remaining Tier-0 compiles allowed in the current local-play frame (reset in `begin_frame`).
    pub(crate) tier0_compile_budget: u32,
    /// Remaining Tier-1 promotions allowed in the current visible frame (reset in `begin_frame`).
    pub(crate) tier1_promote_budget: u32,
}

impl CpuTracking {
    fn new(invalidate_all: bool) -> Self {
        Self {
            code_pages: [0; CPU_JIT_PAGE_WORDS],
            code_page_flags: [0; CPU_JIT_PAGES],
            rdram_dirty: [1; CPU_JIT_PAGES],
            code_words: Box::new([[0; 16]; CPU_JIT_PAGES]),
            dirty_pages: [0; CPU_JIT_PAGE_WORDS],
            any_dirty: false,
            invalidate_all,
            verify_all: false,
            tier0_compile_budget: 16,
            tier1_promote_budget: 4,
        }
    }
}

/// Top-level JIT state attached to `device::Device` (skipped by serde/savestates).
///
/// Cloning produces a lightweight empty handle with identical configuration flags
/// so savestate snapshots never duplicate executable JIT code buffers.
pub struct JitState {
    pub rsp_enabled: bool,
    pub cpu_enabled: bool,
    pub verify_rsp: bool,
    pub verify_cpu: bool,
    pub(crate) rsp_dirty: bool,
    pub(crate) rsp: Option<Box<rsp::RspJit>>,
    pub(crate) cpu_tracking: CpuTracking,
    pub(crate) cpu: Option<Box<cpu::CpuJit>>,
}

impl Clone for JitState {
    fn clone(&self) -> Self {
        Self {
            rsp_enabled: self.rsp_enabled,
            cpu_enabled: self.cpu_enabled,
            verify_rsp: self.verify_rsp,
            verify_cpu: self.verify_cpu,
            rsp_dirty: true,
            rsp: None,
            cpu_tracking: CpuTracking::new(true),
            cpu: None,
        }
    }
}

impl Default for JitState {
    fn default() -> Self {
        let has_flag = |suffix: &str| {
            std::env::var_os(format!("GREEDENT64_{suffix}")).is_some()
                || std::env::var_os(format!("GOPHER64_{suffix}")).is_some()
        };
        let no_jit = has_flag("NO_JIT");
        let rsp_enabled = !no_jit && !has_flag("NO_RSP_JIT");
        let cpu_enabled = !no_jit && !has_flag("NO_CPU_JIT");
        let verify_rsp = has_flag("VERIFY_RSP_JIT");
        let verify_cpu = has_flag("VERIFY_CPU_JIT");
        Self {
            rsp_enabled,
            cpu_enabled,
            verify_rsp,
            verify_cpu,
            rsp_dirty: true,
            rsp: None,
            cpu_tracking: CpuTracking::new(false),
            cpu: None,
        }
    }
}

impl JitState {
    #[inline(always)]
    pub fn begin_frame(&mut self) {
        self.cpu_tracking.tier0_compile_budget = 16;
        self.cpu_tracking.tier1_promote_budget = 4;
    }

    #[inline(always)]
    pub fn invalidate_rsp(&mut self) {
        self.rsp_dirty = true;
        if let Some(rsp) = &mut self.rsp {
            rsp.mark_dirty();
        }
    }

    /// Invalidate compiled CPU code if the specific 4-byte word at `phys_addr` is compiled code,
    /// and mark the containing 4 KiB RDRAM page dirty for rollback delta tracking.
    #[inline(always)]
    pub fn invalidate_cpu_word(&mut self, phys_addr: u64) {
        let page = (phys_addr >> 12) as usize;
        if page < CPU_JIT_PAGES {
            self.cpu_tracking.rdram_dirty[page] = 1;
            let word = page >> 6;
            let bit = 1u64 << (page & 63);
            if (self.cpu_tracking.code_pages[word] & bit) != 0 {
                let wi = ((phys_addr >> 2) & 0x3FF) as usize;
                if (self.cpu_tracking.code_words[page][wi >> 6] & (1u64 << (wi & 63))) != 0 {
                    self.cpu_tracking.dirty_pages[word] |= bit;
                    self.cpu_tracking.any_dirty = true;
                }
            }
        }
    }

    /// Invalidate compiled CPU code if any word in the 32-byte I-Cache line at `phys_addr` is code.
    #[inline(always)]
    pub fn invalidate_cpu_line(&mut self, phys_addr: u64) {
        let page = (phys_addr >> 12) as usize;
        if page < CPU_JIT_PAGES {
            let word = page >> 6;
            let bit = 1u64 << (page & 63);
            if (self.cpu_tracking.code_pages[word] & bit) != 0 {
                let wi = ((phys_addr >> 2) & 0x3F8) as usize;
                if (self.cpu_tracking.code_words[page][wi >> 6] & (0xFFu64 << (wi & 63))) != 0 {
                    self.cpu_tracking.dirty_pages[word] |= bit;
                    self.cpu_tracking.any_dirty = true;
                }
            }
        }
    }

    #[inline(always)]
    pub fn invalidate_cpu_page(&mut self, phys_addr: u64) {
        self.invalidate_cpu_line(phys_addr);
    }

    #[inline(always)]
    pub fn invalidate_cpu_range(&mut self, phys_addr: u32, length: u32) {
        if length == 0 {
            return;
        }
        let end_addr = phys_addr.saturating_add(length - 1);
        let start_page = (phys_addr >> 12) as usize;
        let end_page = (end_addr >> 12) as usize;
        let last = end_page.min(CPU_JIT_PAGES - 1);
        for page in start_page..=last {
            self.cpu_tracking.rdram_dirty[page] = 1;
            let word = page >> 6;
            let bit = 1u64 << (page & 63);
            if (self.cpu_tracking.code_pages[word] & bit) == 0 {
                continue;
            }
            let page_start = (page as u32) << 12;
            let lo = phys_addr.max(page_start);
            let hi = end_addr.min(page_start + 0xFFF);
            let w0 = ((lo >> 2) & 0x3FF) as usize;
            let w1 = ((hi >> 2) & 0x3FF) as usize;
            let words = &self.cpu_tracking.code_words[page];
            let c0 = w0 >> 6;
            let c1 = w1 >> 6;
            let hit = words
                .iter()
                .enumerate()
                .take(c1 + 1)
                .skip(c0)
                .any(|(c, &chunk_bits)| {
                    let lo_b = if c == c0 { w0 & 63 } else { 0 };
                    let hi_b = if c == c1 { w1 & 63 } else { 63 };
                    let m = (u64::MAX >> (63 - (hi_b - lo_b))) << lo_b;
                    (chunk_bits & m) != 0
                });
            if hit {
                self.cpu_tracking.dirty_pages[word] |= bit;
                self.cpu_tracking.any_dirty = true;
            }
        }
    }

    #[inline(always)]
    pub fn invalidate_cpu_all(&mut self) {
        self.cpu_tracking.invalidate_all = true;
        self.cpu_tracking.any_dirty = true;
    }

    /// Called on savestate/rollback/rewind load: re-verifies only compiled CPU code pages
    /// against live RDRAM hashes so unchanged code (e.g. rollback frames) incurs zero recompiles.
    pub fn on_state_loaded(&mut self) {
        self.invalidate_rsp();
        self.cpu_tracking.verify_all = true;
        self.cpu_tracking.any_dirty = true;
    }
}

/// Build a cross-platform Cranelift `JITModule` configured for deterministic
/// native codegen on x86-64 and AArch64 (Windows, macOS, Linux).
pub(crate) fn create_jit_module(symbols: &[(&str, *const u8)], opt_level: &str) -> JITModule {
    let mut flag_builder = settings::builder();
    flag_builder.set("opt_level", opt_level).unwrap();
    flag_builder.set("enable_verifier", "false").unwrap();
    flag_builder.set("preserve_frame_pointers", "true").unwrap();
    // Match cranelift-jit's own defaults for cross-platform relocation safety (Windows/macOS/ARM64).
    flag_builder.set("use_colocated_libcalls", "false").unwrap();
    flag_builder.set("is_pic", "false").unwrap();
    // Cranelift never auto-contracts fmul+fadd into FMA (FMA is explicit in CLIF IR),
    // ensuring IEEE-754 parity between x86-64 and AArch64.

    let isa_builder = cranelift_native::builder().expect("host ISA not supported by Cranelift");
    let isa = isa_builder
        .finish(settings::Flags::new(flag_builder))
        .expect("failed to build Cranelift target ISA");

    let mut builder = JITBuilder::with_isa(isa, default_libcall_names());
    for &(name, ptr) in symbols {
        builder.symbol(name, ptr);
    }
    JITModule::new(builder)
}
