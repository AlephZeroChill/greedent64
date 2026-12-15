use cranelift_codegen::settings::{self, Configurable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::default_libcall_names;

pub mod cpu;
pub mod rsp;

/// Number of 4 KiB RDRAM pages tracked by the CPU JIT (8 MiB / 4 KiB = 2048).
pub const CPU_JIT_PAGES: usize = 2048;
pub const CPU_JIT_PAGE_WORDS: usize = CPU_JIT_PAGES / 64;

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
    pub(crate) cpu_code_pages: [u64; CPU_JIT_PAGE_WORDS],
    /// Flat 1-byte-per-page flag (2 KiB inline in JitState, always hot in L1d) so direct-RDRAM
    /// JIT stores detect writes to compiled code pages in 2 instructions with zero pointer chasing.
    pub(crate) cpu_code_page_flags: [u8; CPU_JIT_PAGES],
    /// Per-page 4-byte-word compiled instruction bitmap (1024 words per 4 KiB page -> [u64; 16])
    /// so data writes in mixed code+data pages or cache lines never thrash compiled code.
    pub(crate) cpu_code_words: Box<[[u64; 16]; CPU_JIT_PAGES]>,
    pub(crate) cpu_dirty_pages: [u64; CPU_JIT_PAGE_WORDS],
    pub(crate) cpu_any_dirty: bool,
    pub(crate) cpu_invalidate_all: bool,
    pub(crate) cpu_verify_all: bool,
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
            cpu_code_pages: [0; CPU_JIT_PAGE_WORDS],
            cpu_code_page_flags: [0; CPU_JIT_PAGES],
            cpu_code_words: Box::new([[0; 16]; CPU_JIT_PAGES]),
            cpu_dirty_pages: [0; CPU_JIT_PAGE_WORDS],
            cpu_any_dirty: false,
            cpu_invalidate_all: true,
            cpu_verify_all: false,
            cpu: None,
        }
    }
}

impl Default for JitState {
    fn default() -> Self {
        let no_jit = std::env::var_os("GOPHER64_NO_JIT").is_some();
        let rsp_enabled = !no_jit && std::env::var_os("GOPHER64_NO_RSP_JIT").is_none();
        let cpu_enabled = !no_jit && std::env::var_os("GOPHER64_NO_CPU_JIT").is_none();
        let verify_rsp = std::env::var_os("GOPHER64_VERIFY_RSP_JIT").is_some();
        let verify_cpu = std::env::var_os("GOPHER64_VERIFY_CPU_JIT").is_some();
        Self {
            rsp_enabled,
            cpu_enabled,
            verify_rsp,
            verify_cpu,
            rsp_dirty: true,
            rsp: None,
            cpu_code_pages: [0; CPU_JIT_PAGE_WORDS],
            cpu_code_page_flags: [0; CPU_JIT_PAGES],
            cpu_code_words: Box::new([[0; 16]; CPU_JIT_PAGES]),
            cpu_dirty_pages: [0; CPU_JIT_PAGE_WORDS],
            cpu_any_dirty: false,
            cpu_invalidate_all: false,
            cpu_verify_all: false,
            cpu: None,
        }
    }
}

impl JitState {
    #[inline(always)]
    pub fn invalidate_rsp(&mut self) {
        self.rsp_dirty = true;
        if let Some(rsp) = &mut self.rsp {
            rsp.mark_dirty();
        }
    }

    /// Invalidate compiled CPU code if the specific 4-byte word at `phys_addr` is compiled code.
    #[inline(always)]
    pub fn invalidate_cpu_word(&mut self, phys_addr: u64) {
        let page = (phys_addr >> 12) as usize;
        if page < CPU_JIT_PAGES {
            let word = page >> 6;
            let bit = 1u64 << (page & 63);
            if (self.cpu_code_pages[word] & bit) != 0 {
                let wi = ((phys_addr >> 2) & 0x3FF) as usize;
                if (self.cpu_code_words[page][wi >> 6] & (1u64 << (wi & 63))) != 0 {
                    self.cpu_dirty_pages[word] |= bit;
                    self.cpu_any_dirty = true;
                }
            }
        }
    }

    /// Invalidate compiled CPU code on a 16-byte DCache writeback ONLY if at least one compiled
    /// instruction word within the 4 written words actually changed value in RDRAM.
    #[inline(always)]
    pub fn invalidate_cpu_dcache_line(
        &mut self,
        phys_addr: u64,
        rdram: &[u8],
        new_words: &[u32; 4],
    ) {
        let page = (phys_addr >> 12) as usize;
        if page < CPU_JIT_PAGES {
            let word = page >> 6;
            let bit = 1u64 << (page & 63);
            if (self.cpu_code_pages[word] & bit) != 0 {
                let wi = ((phys_addr >> 2) & 0x3FC) as usize;
                let mask = self.cpu_code_words[page][wi >> 6] & (0xFu64 << (wi & 63));
                if mask != 0 {
                    let base = (phys_addr as usize) & !0xF;
                    if base + 16 <= rdram.len() {
                        let shift = wi & 63;
                        for i in 0..4 {
                            if (mask & (1u64 << (shift + i))) != 0 {
                                let off = base + i * 4;
                                let old = u32::from_ne_bytes(rdram[off..off + 4].try_into().unwrap());
                                if old != new_words[i] {
                                    self.cpu_dirty_pages[word] |= bit;
                                    self.cpu_any_dirty = true;
                                    return;
                                }
                            }
                        }
                    } else {
                        self.cpu_dirty_pages[word] |= bit;
                        self.cpu_any_dirty = true;
                    }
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
            if (self.cpu_code_pages[word] & bit) != 0 {
                let wi = ((phys_addr >> 2) & 0x3F8) as usize;
                if (self.cpu_code_words[page][wi >> 6] & (0xFFu64 << (wi & 63))) != 0 {
                    self.cpu_dirty_pages[word] |= bit;
                    self.cpu_any_dirty = true;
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
            let word = page >> 6;
            let bit = 1u64 << (page & 63);
            if (self.cpu_code_pages[word] & bit) == 0 {
                continue;
            }
            let page_start = (page as u32) << 12;
            let lo = phys_addr.max(page_start);
            let hi = end_addr.min(page_start + 0xFFF);
            let w0 = ((lo >> 2) & 0x3FF) as usize;
            let w1 = ((hi >> 2) & 0x3FF) as usize;
            let words = &self.cpu_code_words[page];
            let c0 = w0 >> 6;
            let c1 = w1 >> 6;
            let mut hit = false;
            for c in c0..=c1 {
                let lo_b = if c == c0 { w0 & 63 } else { 0 };
                let hi_b = if c == c1 { w1 & 63 } else { 63 };
                let m = (u64::MAX >> (63 - (hi_b - lo_b))) << lo_b;
                if (words[c] & m) != 0 {
                    hit = true;
                    break;
                }
            }
            if hit {
                self.cpu_dirty_pages[word] |= bit;
                self.cpu_any_dirty = true;
            }
        }
    }

    #[inline(always)]
    pub fn invalidate_cpu_all(&mut self) {
        self.cpu_invalidate_all = true;
        self.cpu_any_dirty = true;
    }

    /// Called on savestate/rollback/rewind load: re-verifies only compiled CPU code pages
    /// against live RDRAM hashes so unchanged code (e.g. rollback frames) incurs zero recompiles.
    pub fn on_state_loaded(&mut self) {
        self.invalidate_rsp();
        self.cpu_verify_all = true;
        self.cpu_any_dirty = true;
    }
}

/// Build a cross-platform Cranelift `JITModule` configured for deterministic
/// native codegen on x86-64 and AArch64 (Windows, macOS MAP_JIT, Linux).
pub(crate) fn create_jit_module(
    symbols: &[(&str, *const u8)],
    opt_level: &str,
    fast_regalloc: bool,
) -> JITModule {
    let mut flag_builder = settings::builder();
    flag_builder.set("opt_level", opt_level).unwrap();
    flag_builder.set("enable_verifier", "false").unwrap();
    flag_builder.set("preserve_frame_pointers", "true").unwrap();
    if fast_regalloc {
        flag_builder.set("regalloc_algorithm", "single_pass").unwrap();
    }
    // Needed on some platforms (macOS/Linux x86-64/aarch64) for JIT relocations.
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
