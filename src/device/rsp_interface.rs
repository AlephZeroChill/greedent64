use crate::device;
use crate::ui;

const SP_MEM_ADDR_REG: usize = 0;
const SP_DRAM_ADDR_REG: usize = 1;
const SP_RD_LEN_REG: usize = 2;
const SP_WR_LEN_REG: usize = 3;
pub const SP_STATUS_REG: usize = 4;
const SP_DMA_FULL_REG: usize = 5;
const SP_DMA_BUSY_REG: usize = 6;
pub const SP_SEMAPHORE_REG: usize = 7;
pub const SP_REGS_COUNT: usize = 8;

pub const SP_PC_REG: usize = 0;
//const SP_IBIST_REG: usize = 1;
pub const SP_REGS2_COUNT: usize = 2;

/* SP_STATUS - read */
pub const SP_STATUS_HALT: u32 = 1 << 0;
const SP_STATUS_BROKE: u32 = 1 << 1;
const SP_STATUS_DMA_BUSY: u32 = 1 << 2;
const SP_STATUS_DMA_FULL: u32 = 1 << 3;
//const SP_STATUS_IO_FULL: u32 = 1 << 4;
const SP_STATUS_SSTEP: u32 = 1 << 5;
const SP_STATUS_INTR_BREAK: u32 = 1 << 6;
const SP_STATUS_SIG0: u32 = 1 << 7;
const SP_STATUS_SIG1: u32 = 1 << 8;
const SP_STATUS_SIG2: u32 = 1 << 9;
const SP_STATUS_SIG3: u32 = 1 << 10;
const SP_STATUS_SIG4: u32 = 1 << 11;
const SP_STATUS_SIG5: u32 = 1 << 12;
const SP_STATUS_SIG6: u32 = 1 << 13;
const SP_STATUS_SIG7: u32 = 1 << 14;

/* SP_STATUS - write */
const SP_CLR_HALT: u32 = 1 << 0;
pub const SP_SET_HALT: u32 = 1 << 1;
const SP_CLR_BROKE: u32 = 1 << 2;
const SP_CLR_INTR: u32 = 1 << 3;
const SP_SET_INTR: u32 = 1 << 4;
const SP_CLR_SSTEP: u32 = 1 << 5;
const SP_SET_SSTEP: u32 = 1 << 6;
const SP_CLR_INTR_BREAK: u32 = 1 << 7;
const SP_SET_INTR_BREAK: u32 = 1 << 8;
const SP_CLR_SIG0: u32 = 1 << 9;
const SP_SET_SIG0: u32 = 1 << 10;
const SP_CLR_SIG1: u32 = 1 << 11;
const SP_SET_SIG1: u32 = 1 << 12;
const SP_CLR_SIG2: u32 = 1 << 13;
const SP_SET_SIG2: u32 = 1 << 14;
const SP_CLR_SIG3: u32 = 1 << 15;
const SP_SET_SIG3: u32 = 1 << 16;
const SP_CLR_SIG4: u32 = 1 << 17;
const SP_SET_SIG4: u32 = 1 << 18;
const SP_CLR_SIG5: u32 = 1 << 19;
const SP_SET_SIG5: u32 = 1 << 20;
const SP_CLR_SIG6: u32 = 1 << 21;
const SP_SET_SIG6: u32 = 1 << 22;
const SP_CLR_SIG7: u32 = 1 << 23;
const SP_SET_SIG7: u32 = 1 << 24;

const RSP_MEM_MASK: usize = 0x1FFF;

#[derive(PartialEq, Copy, Clone, serde::Serialize, serde::Deserialize)]
pub enum DmaDir {
    None,
    Write,
    Read,
}

#[derive(Copy, Clone, serde::Serialize, serde::Deserialize)]
pub struct RspDma {
    pub dir: DmaDir,
    pub length: u32,
    pub memaddr: u32,
    pub dramaddr: u32,
}

#[derive(Clone)]
struct ShadowAudioPage {
    data: [u8; 4096],
    /// Baseline `device.rdram.mem` bytes captured when `M_AUDTASK` first wrote each word, so
    /// `sync_cpu_writes` detects CPU overwrites on shared boundary pages at word granularity.
    base: [u8; 4096],
    /// 1 bit per 32-bit word (1024 words/page -> 16 × u64).
    valid: [u64; 16],
}

impl Default for ShadowAudioPage {
    fn default() -> Self {
        Self {
            data: [0; 4096],
            base: [0; 4096],
            valid: [0; 16],
        }
    }
}

/// Sparse RDRAM overlay for shadow-isolated `M_AUDTASK` execution in rollback mode.
///
/// Visible frames run real LLE RSP audio microcode and write mixed PCM / reverb state here
/// instead of mutating deterministic `device.rdram.mem` (or dirtying rollback delta pages).
/// Host audio playback (`ui::audio::play_audio`) reads through this overlay, while resimulated
/// frames skip `M_AUDTASK` completely with 100% bit-exact determinism.
#[derive(Default, Clone)]
pub struct ShadowAudioOverlay {
    pages: Vec<Option<Box<ShadowAudioPage>>>,
}

impl ShadowAudioOverlay {
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    pub fn clear(&mut self) {
        self.pages.clear();
    }

    pub fn invalidate_range(&mut self, dram_addr: u32, length: u32) {
        if self.pages.is_empty() || length == 0 {
            return;
        }
        let start_page = (dram_addr >> 12) as usize;
        let end_page = (dram_addr.saturating_add(length - 1) >> 12) as usize;
        let last = end_page.min(self.pages.len().saturating_sub(1));
        for slot in self.pages.iter_mut().take(last + 1).skip(start_page) {
            *slot = None;
        }
    }

    #[inline(always)]
    fn write_word(&mut self, phys_addr: usize, bytes: [u8; 4], rdram: &[u8]) {
        let page_idx = phys_addr >> 12;
        if page_idx >= self.pages.len() {
            self.pages.resize_with(page_idx + 1, || None);
        }
        let page = self.pages[page_idx].get_or_insert_with(|| Box::new(ShadowAudioPage::default()));
        let off = phys_addr & 0xFFC;
        let w = off >> 2;
        let bit = 1u64 << (w & 63);
        if (page.valid[w >> 6] & bit) == 0 && phys_addr + 4 <= rdram.len() {
            page.base[off..off + 4].copy_from_slice(&rdram[phys_addr..phys_addr + 4]);
        }
        page.data[off..off + 4].copy_from_slice(&bytes);
        page.valid[w >> 6] |= bit;
    }

    #[inline(always)]
    pub fn read_word(&self, phys_addr: usize, rdram: &[u8]) -> [u8; 4] {
        let page_idx = phys_addr >> 12;
        if let Some(Some(page)) = self.pages.get(page_idx) {
            let off = phys_addr & 0xFFC;
            let w = off >> 2;
            if (page.valid[w >> 6] & (1u64 << (w & 63))) != 0 {
                return page.data[off..off + 4].try_into().unwrap();
            }
        }
        if phys_addr + 4 <= rdram.len() {
            rdram[phys_addr..phys_addr + 4].try_into().unwrap()
        } else {
            [0; 4]
        }
    }

    #[inline(always)]
    pub fn read_byte(&self, phys_addr: usize, rdram: &[u8]) -> u8 {
        let page_idx = phys_addr >> 12;
        if let Some(Some(page)) = self.pages.get(page_idx) {
            let off = phys_addr & 0xFFF;
            let w = off >> 2;
            if (page.valid[w >> 6] & (1u64 << (w & 63))) != 0 {
                return page.data[off];
            }
        }
        *rdram.get(phys_addr).unwrap_or(&0)
    }

    /// Reconcile overlay entries against CPU/DMA writes recorded in `rdram_dirty` before
    /// `RdramDeltaTracker::snapshot()` clears the bitmap or before a visible `M_AUDTASK` runs.
    ///
    /// - Full audio-only pages (`valid == [u64::MAX; 16]`) dirtied by CPU (including `bzero` on
    ///   stage/song transitions) are invalidated cleanly.
    /// - Partially shared boundary pages invalidate every word whose live RDRAM bytes diverged
    ///   from `base`.
    pub fn sync_cpu_writes(&mut self, rdram_dirty: &[u8; crate::jit::CPU_JIT_PAGES], rdram: &[u8]) {
        if self.pages.is_empty() {
            return;
        }
        let limit = self.pages.len().min(rdram_dirty.len());
        for (page_idx, slot) in self.pages.iter_mut().enumerate().take(limit) {
            if rdram_dirty[page_idx] == 0 {
                continue;
            }
            let Some(page) = slot.as_mut() else {
                continue;
            };
            if page.valid == [u64::MAX; 16] {
                *slot = None;
                continue;
            }
            let page_base = page_idx << 12;
            let mut any_valid = false;
            for chunk in 0..16 {
                let mut mask = page.valid[chunk];
                while mask != 0 {
                    let bit_idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let off = ((chunk << 6) | bit_idx) << 2;
                    let phys = page_base + off;
                    if phys + 4 <= rdram.len() && rdram[phys..phys + 4] != page.base[off..off + 4] {
                        page.valid[chunk] &= !(1u64 << bit_idx);
                    }
                }
                if page.valid[chunk] != 0 {
                    any_valid = true;
                }
            }
            if !any_valid {
                *slot = None;
            }
        }
    }
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct Rsp {
    pub cpu: device::rsp_cpu::Cpu,
    pub regs: [u32; SP_REGS_COUNT],
    pub regs2: [u32; SP_REGS2_COUNT],
    #[serde(with = "serde_big_array::BigArray")]
    pub mem: [u8; 0x2000],
    pub fifo: [RspDma; 2],
    pub last_status_value: Option<u32>,
    pub run_after_dma: bool,
    pub pending_status: u32,
    #[serde(skip)]
    pub in_shadow_gfx: bool,
    #[serde(skip)]
    pub in_shadow_aud: bool,
    #[serde(skip)]
    pub(crate) shadow_rdram_undo: Vec<(usize, Vec<u8>)>,
    #[serde(skip)]
    pub shadow_aud_overlay: ShadowAudioOverlay,
}

pub fn read_mem_fast(
    device: &device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    let masked_address = address as usize & RSP_MEM_MASK;
    u32::from_be_bytes(
        device.rsp.mem[masked_address..masked_address + 4]
            .try_into()
            .unwrap(),
    )
}

pub fn read_mem(
    device: &mut device::Device,
    address: u64,
    access_size: device::memory::AccessSize,
) -> u32 {
    // CPU access to DMEM/IMEM goes through the RCP bus (n64-systembench: SP DMEM IO R)
    device::cop0::add_cycles(
        device,
        match access_size {
            device::memory::AccessSize::Word => 27,
            device::memory::AccessSize::Dword => 14,
            device::memory::AccessSize::Dcache => 7,
            _ => 4,
        },
    );

    let masked_address = address as usize & RSP_MEM_MASK;
    u32::from_be_bytes(
        device.rsp.mem[masked_address..masked_address + 4]
            .try_into()
            .unwrap(),
    )
}

pub fn write_mem(device: &mut device::Device, address: u64, value: u32, _mask: u32) {
    let masked_address = address as usize & RSP_MEM_MASK;
    let mut data = u32::from_be_bytes(
        device.rsp.mem[masked_address..masked_address + 4]
            .try_into()
            .unwrap(),
    );
    device::memory::masked_write_32(&mut data, value, 0xFFFFFFFF);
    device.rsp.mem[masked_address..masked_address + 4].copy_from_slice(&data.to_be_bytes());

    if masked_address & 0x1000 != 0 {
        // imem being updated
        device.rsp.cpu.instructions[(masked_address & 0xFFF) / 4] =
            device::rsp_cpu::decode_opcode(device, data);
        device.jit.invalidate_rsp();
    }

    // SH/SB are broken: They overwrite the whole 32 bit, filling everything that isn't written with zeroes
}

fn do_dma(device: &mut device::Device, dma: RspDma) {
    let l = dma.length;

    let length = ((l & 0xfff) | 7) + 1;
    let count = ((l >> 12) & 0xff) + 1;
    let skip = (l >> 20) & 0xff8;

    let mut mem_addr = dma.memaddr & 0xff8;
    let mut dram_addr = dma.dramaddr & 0xfffff8;
    let offset = dma.memaddr & 0x1000;

    let dram_length = count * (length + skip) - skip;
    let in_shadow_gfx = device.rsp.in_shadow_gfx;
    let in_shadow_aud = device.rsp.in_shadow_aud;
    let in_sync = in_shadow_gfx || in_shadow_aud;
    let rdram_len = device.rdram.mem.len();
    if dma.dir == DmaDir::Read {
        // SP read DMA: DMEM/IMEM -> RDRAM
        if in_shadow_aud {
            let mut j = 0;
            while j < count {
                let mut i = 0;
                while i < length {
                    let src_off = (offset + (mem_addr & 0xFFF)) as usize;
                    let data = u32::from_be_bytes(
                        device.rsp.mem[src_off..src_off + 4].try_into().unwrap(),
                    );
                    let dst_off = dram_addr as usize;
                    if dst_off + 4 <= rdram_len {
                        device.rsp.shadow_aud_overlay.write_word(
                            dst_off,
                            data.to_ne_bytes(),
                            &device.rdram.mem,
                        );
                    }
                    mem_addr += 4;
                    dram_addr += 4;
                    i += 4;
                }
                dram_addr += skip;
                j += 1;
            }
        } else {
            if in_shadow_gfx {
                // Record original RDRAM slices so shadow GFX execution never mutates deterministic RDRAM.
                let mut save_addr = dram_addr as usize;
                let mut j = 0;
                while j < count {
                    let end = (save_addr + length as usize).min(rdram_len);
                    if save_addr < end {
                        let orig = device.rdram.mem[save_addr..end].to_vec();
                        device.rsp.shadow_rdram_undo.push((save_addr, orig));
                    }
                    save_addr += (length + skip) as usize;
                    j += 1;
                }
            } else {
                ui::video::check_rdram_write(dram_addr, dram_length);
                device.jit.invalidate_cpu_range(dram_addr, dram_length);
            }
            let mut j = 0;
            while j < count {
                let mut i = 0;
                while i < length {
                    let src_off = (offset + (mem_addr & 0xFFF)) as usize;
                    let data = u32::from_be_bytes(
                        device.rsp.mem[src_off..src_off + 4].try_into().unwrap(),
                    );
                    let dst_off = dram_addr as usize;
                    if dst_off + 4 <= rdram_len {
                        device.rdram.mem[dst_off..dst_off + 4].copy_from_slice(&data.to_ne_bytes());
                    }
                    mem_addr += 4;
                    dram_addr += 4;
                    i += 4;
                }
                dram_addr += skip;
                j += 1;
            }
        }
    } else {
        if !in_shadow_aud {
            ui::video::check_rdram_read(dram_addr, dram_length);
        }
        let mut j = 0;
        while j < count {
            let mut i = 0;
            while i < length {
                let src_off = dram_addr as usize;
                let data = if in_shadow_aud {
                    u32::from_ne_bytes(
                        device
                            .rsp
                            .shadow_aud_overlay
                            .read_word(src_off, &device.rdram.mem),
                    )
                } else if src_off + 4 <= rdram_len {
                    u32::from_ne_bytes(device.rdram.mem[src_off..src_off + 4].try_into().unwrap())
                } else {
                    0
                };

                let dst_off = (offset + (mem_addr & 0xFFF)) as usize;
                if offset != 0 {
                    // imem being updated
                    device.rsp.cpu.instructions[((mem_addr & 0xFFF) / 4) as usize] =
                        device::rsp_cpu::decode_opcode(device, data);
                }
                device.rsp.mem[dst_off..dst_off + 4].copy_from_slice(&data.to_be_bytes());
                mem_addr += 4;
                dram_addr += 4;
                i += 4;
            }
            dram_addr += skip;
            j += 1;
        }
        if offset != 0 {
            device.jit.invalidate_rsp();
        }
    }
    device.rsp.regs[SP_MEM_ADDR_REG] = (mem_addr & 0xfff) + (dma.memaddr & 0x1000);
    device.rsp.regs[SP_DRAM_ADDR_REG] = dram_addr;
    device.rsp.regs[SP_RD_LEN_REG] = 0xff8;
    device.rsp.regs[SP_WR_LEN_REG] = 0xff8;

    if !in_sync {
        let rsp_cycles = if device.rsp.cpu.running {
            device::rsp_cpu::elapsed_cpu_cycles(device)
        } else {
            0
        };
        device::events::create_event(
            device,
            device::events::EVENT_TYPE_SPDMA,
            rsp_cycles + dma_cycles(dma.dir, count as u64, length as u64),
        );
    }
}

// based on n64-systembench
fn dma_cycles(dir: DmaDir, count: u64, length: u64) -> u64 {
    let (row, min_row) = if dir == DmaDir::Read {
        // DMEM/IMEM -> RDRAM
        (length * 217 / 1000, 15)
    } else {
        // RDRAM -> DMEM/IMEM
        (length * 23 / 100, 22)
    };
    37 + row + (count - 1) * row.max(min_row)
}

fn fifo_push(device: &mut device::Device, dir: DmaDir) {
    if device.rsp.in_shadow_gfx || device.rsp.in_shadow_aud {
        let dma = RspDma {
            dir,
            length: if dir == DmaDir::Read {
                device.rsp.regs[SP_WR_LEN_REG]
            } else {
                device.rsp.regs[SP_RD_LEN_REG]
            },
            memaddr: device.rsp.regs[SP_MEM_ADDR_REG],
            dramaddr: device.rsp.regs[SP_DRAM_ADDR_REG],
        };
        do_dma(device, dma);
        return;
    }

    if device.rsp.regs[SP_DMA_FULL_REG] != 0 {
        panic!("RSP DMA already full")
    }

    device.rsp.cpu.sync_point = true;

    if device.rsp.regs[SP_DMA_BUSY_REG] != 0 {
        device.rsp.fifo[1].dir = dir;
        if dir == DmaDir::Read {
            device.rsp.fifo[1].length = device.rsp.regs[SP_WR_LEN_REG]
        } else {
            device.rsp.fifo[1].length = device.rsp.regs[SP_RD_LEN_REG]
        }
        device.rsp.fifo[1].memaddr = device.rsp.regs[SP_MEM_ADDR_REG];
        device.rsp.fifo[1].dramaddr = device.rsp.regs[SP_DRAM_ADDR_REG];
        device.rsp.regs[SP_DMA_FULL_REG] = 1;
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_DMA_FULL
    } else {
        device.rsp.fifo[0].dir = dir;
        if dir == DmaDir::Read {
            device.rsp.fifo[0].length = device.rsp.regs[SP_WR_LEN_REG]
        } else {
            device.rsp.fifo[0].length = device.rsp.regs[SP_RD_LEN_REG]
        }
        device.rsp.fifo[0].memaddr = device.rsp.regs[SP_MEM_ADDR_REG];
        device.rsp.fifo[0].dramaddr = device.rsp.regs[SP_DRAM_ADDR_REG];
        device.rsp.regs[SP_DMA_BUSY_REG] = 1;
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_DMA_BUSY;

        do_dma(device, device.rsp.fifo[0])
    }
}

pub fn fifo_pop(device: &mut device::Device) {
    if device.rsp.regs[SP_DMA_FULL_REG] != 0 {
        device.rsp.fifo[0].dir = device.rsp.fifo[1].dir;
        device.rsp.fifo[0].length = device.rsp.fifo[1].length;
        device.rsp.fifo[0].memaddr = device.rsp.fifo[1].memaddr;
        device.rsp.fifo[0].dramaddr = device.rsp.fifo[1].dramaddr;
        device.rsp.regs[SP_DMA_FULL_REG] = 0;
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_DMA_FULL;

        do_dma(device, device.rsp.fifo[0])
    } else {
        device.rsp.regs[SP_DMA_BUSY_REG] = 0;
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_DMA_BUSY;
        if device.rsp.run_after_dma {
            device.rsp.run_after_dma = false;
            if device.rsp.regs[SP_STATUS_REG] & SP_STATUS_HALT == 0 {
                do_task(device);
            }
        }
    }
}

pub fn read_regs(
    device: &mut device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    if !device.rsp.cpu.running {
        device::cop0::add_cycles(device, 20);
    }
    let reg = (address & 0xFFFF) >> 2;
    match reg as usize {
        SP_STATUS_REG => {
            let value = device.rsp.regs[reg as usize]
                & (SP_STATUS_SIG0
                    | SP_STATUS_SIG1
                    | SP_STATUS_SIG2
                    | SP_STATUS_SIG3
                    | SP_STATUS_SIG4
                    | SP_STATUS_SIG5
                    | SP_STATUS_SIG6
                    | SP_STATUS_SIG7);
            if device.rsp.last_status_value == Some(value) {
                device.rsp.cpu.sync_point = true;
            }

            device.rsp.last_status_value = Some(value);
            device.rsp.regs[reg as usize]
        }
        SP_SEMAPHORE_REG => {
            let value = device.rsp.regs[reg as usize];
            if value == 1 {
                device.rsp.cpu.sync_point = true;
            }
            device.rsp.regs[reg as usize] = 1;
            value
        }
        _ => device.rsp.regs[reg as usize],
    }
}

pub fn write_regs(device: &mut device::Device, address: u64, value: u32, mask: u32) {
    let reg = (address & 0xFFFF) >> 2;
    match reg as usize {
        SP_STATUS_REG => {
            if device.rsp.cpu.running {
                device.rsp.pending_status = value;
                device.rsp.cpu.sync_point = true;
            } else {
                apply_pending_status(device);
                update_sp_status(device, value)
            }
        }
        SP_RD_LEN_REG => {
            device::memory::masked_write_32(&mut device.rsp.regs[reg as usize], value, mask);
            fifo_push(device, DmaDir::Write)
        }
        SP_WR_LEN_REG => {
            device::memory::masked_write_32(&mut device.rsp.regs[reg as usize], value, mask);
            fifo_push(device, DmaDir::Read)
        }
        SP_SEMAPHORE_REG => {
            device::memory::masked_write_32(&mut device.rsp.regs[reg as usize], 0, mask)
        }
        _ => device::memory::masked_write_32(&mut device.rsp.regs[reg as usize], value, mask),
    }
}

pub fn read_regs2(
    device: &mut device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    device::cop0::add_cycles(device, 20);
    device.rsp.regs2[((address & 0xFFFF) >> 2) as usize]
}

pub fn write_regs2(device: &mut device::Device, address: u64, value: u32, mask: u32) {
    let reg = (address & 0xFFFF) >> 2;
    match reg as usize {
        SP_PC_REG => {
            device::memory::masked_write_32(
                &mut device.rsp.regs2[reg as usize],
                value & 0xFFC,
                mask,
            );
            // writing SP_PC resets the pipeline, discarding any pending branch
            device.rsp.cpu.branch_state.state = device::cpu::State::Step;
        }
        _ => device::memory::masked_write_32(&mut device.rsp.regs2[reg as usize], value, mask),
    }
}

fn update_sp_status(device: &mut device::Device, w: u32) {
    let was_halted = device.rsp.regs[SP_STATUS_REG] & SP_STATUS_HALT != 0;

    /* clear / set halt */
    if w & SP_CLR_HALT != 0 && w & SP_SET_HALT == 0 {
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_HALT
    }
    if w & SP_SET_HALT != 0 && w & SP_CLR_HALT == 0 {
        device::events::remove_event(device, device::events::EVENT_TYPE_SP);
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_HALT;
        device.rsp.run_after_dma = false;
    }

    /* clear broke */
    if w & SP_CLR_BROKE != 0 {
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_BROKE
    }

    /* clear SP interrupt */
    if (w & SP_CLR_INTR) != 0 && (w & SP_SET_INTR) == 0 {
        device::mi::clear_rcp_interrupt(device, device::mi::MI_INTR_SP)
    }
    /* set SP interrupt */
    if (w & SP_SET_INTR) != 0 && (w & SP_CLR_INTR) == 0 {
        device::mi::set_rcp_interrupt(device, device::mi::MI_INTR_SP);
    }

    /* clear / set single step */
    if w & SP_CLR_SSTEP != 0 && w & SP_SET_SSTEP == 0 {
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_SSTEP
    }
    if w & SP_SET_SSTEP != 0 && w & SP_CLR_SSTEP == 0 {
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_SSTEP
    }

    /* clear / set interrupt on break */
    if w & SP_CLR_INTR_BREAK != 0 && w & SP_SET_INTR_BREAK == 0 {
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_INTR_BREAK
    }
    if w & SP_SET_INTR_BREAK != 0 && w & SP_CLR_INTR_BREAK == 0 {
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_INTR_BREAK
    }

    /* clear / set signal 0 */
    if w & SP_CLR_SIG0 != 0 && w & SP_SET_SIG0 == 0 {
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_SIG0
    }
    if w & SP_SET_SIG0 != 0 && w & SP_CLR_SIG0 == 0 {
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_SIG0
    }

    /* clear / set signal 1 */
    if w & SP_CLR_SIG1 != 0 && w & SP_SET_SIG1 == 0 {
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_SIG1
    }
    if w & SP_SET_SIG1 != 0 && w & SP_CLR_SIG1 == 0 {
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_SIG1
    }

    /* clear / set signal 2 */
    if w & SP_CLR_SIG2 != 0 && w & SP_SET_SIG2 == 0 {
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_SIG2
    }
    if w & SP_SET_SIG2 != 0 && w & SP_CLR_SIG2 == 0 {
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_SIG2
    }

    /* clear / set signal 3 */
    if w & SP_CLR_SIG3 != 0 && w & SP_SET_SIG3 == 0 {
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_SIG3
    }
    if w & SP_SET_SIG3 != 0 && w & SP_CLR_SIG3 == 0 {
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_SIG3
    }

    /* clear / set signal 4 */
    if w & SP_CLR_SIG4 != 0 && w & SP_SET_SIG4 == 0 {
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_SIG4
    }
    if w & SP_SET_SIG4 != 0 && w & SP_CLR_SIG4 == 0 {
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_SIG4
    }

    /* clear / set signal 5 */
    if w & SP_CLR_SIG5 != 0 && w & SP_SET_SIG5 == 0 {
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_SIG5
    }
    if w & SP_SET_SIG5 != 0 && w & SP_CLR_SIG5 == 0 {
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_SIG5
    }

    /* clear / set signal 6 */
    if w & SP_CLR_SIG6 != 0 && w & SP_SET_SIG6 == 0 {
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_SIG6
    }
    if w & SP_SET_SIG6 != 0 && w & SP_CLR_SIG6 == 0 {
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_SIG6
    }

    /* clear / set signal 7 */
    if w & SP_CLR_SIG7 != 0 && w & SP_SET_SIG7 == 0 {
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_SIG7
    }
    if w & SP_SET_SIG7 != 0 && w & SP_CLR_SIG7 == 0 {
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_SIG7
    }

    if device.rsp.regs[SP_STATUS_REG] & SP_STATUS_HALT == 0 && was_halted {
        device.rsp.cpu.broken = false;
        if try_run_shadow_gfx_task(device) || try_run_shadow_audio_task(device) {
            return;
        }
        do_task(device);
    }
}

const SHADOW_AUD_SP_CYCLES: u64 = 15_000;

/// Validate a libultra `OSTask_t` header at `DMEM[0xFC0..0x1000]` so non-libultra RSP programs
/// (e.g. homebrew test ROMs) are never intercepted by rollback shadow execution.
fn is_valid_ostask(mem: &[u8; 0x2000], rdram_len: usize, expected_type: u32) -> bool {
    let rd = |off: usize| u32::from_be_bytes(mem[off..off + 4].try_into().unwrap());
    let task_type = rd(0xFC0);
    let task_flags = rd(0xFC4);
    if task_type != expected_type || (task_flags & 1) != 0 {
        return false;
    }
    let ucode_boot = rd(0xFC8) & 0x1FFF_FFFF;
    let ucode_boot_size = rd(0xFCC);
    let ucode = rd(0xFD0) & 0x1FFF_FFFF;
    let ucode_size = rd(0xFD4);
    let ucode_data = rd(0xFD8) & 0x1FFF_FFFF;
    let ucode_data_size = rd(0xFDC);
    let data_ptr = rd(0xFF0) & 0x1FFF_FFFF;
    let limit = rdram_len as u32;
    ucode_boot != 0
        && ucode_boot < limit
        && (1..=0x1000).contains(&ucode_boot_size)
        && ucode != 0
        && ucode < limit
        && (1..=0x1000).contains(&ucode_size)
        && ucode_data != 0
        && ucode_data < limit
        && (1..=0x1000).contains(&ucode_data_size)
        && data_ptr != 0
        && data_ptr < limit
}

/// In rollback mode, shadow-isolate self-contained `M_AUDTASK` (`OSTask.type == 2`, `pc == 0`):
/// - On resimulated frames: skip LLE RSP audio mixing completely (`0` instructions, `0` DMAs)
///   and schedule fixed deterministic `EVENT_TYPE_SP` completion.
/// - On visible frames: execute the real LLE RSP audio microcode synchronously into
///   `shadow_aud_overlay` (read by `ui::audio::play_audio` for real audible output) without
///   mutating deterministic RDRAM/dirty-page tracking, then restore RSP/MI/events/COUNT and
///   apply the exact same deterministic completion.
fn try_run_shadow_audio_task(device: &mut device::Device) -> bool {
    if device.rsp.in_shadow_gfx
        || device.rsp.in_shadow_aud
        || !crate::rollback::shadow_gfx_enabled(device)
        || device.rsp.regs[SP_DMA_BUSY_REG] != 0
        || device.rsp.regs[SP_STATUS_REG] & SP_STATUS_SSTEP != 0
        || device.rsp.regs2[SP_PC_REG] != 0
        || !is_valid_ostask(&device.rsp.mem, device.rdram.mem.len(), 2)
    {
        return false;
    }

    if !crate::rollback::is_resimulating(device) {
        device
            .rsp
            .shadow_aud_overlay
            .sync_cpu_writes(&device.jit.cpu_tracking.rdram_dirty, &device.rdram.mem);
        let saved_rsp = crate::rollback::state::RspMutableState::from_rsp(&device.rsp);
        let saved_mi_regs = device.mi.regs;
        let saved_events = device.cpu.events;
        let saved_next_event = device.cpu.next_event;
        let saved_next_event_count = device.cpu.next_event_count;
        let saved_count = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];

        device.rsp.in_shadow_aud = true;
        let mut iters = 0u32;
        loop {
            device.rsp.cpu.sync_point = false;
            device.rsp.last_status_value = None;
            device.rdp.last_status_value = 0;
            let cycles = device::rsp_cpu::run(device);
            device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] =
                device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG].wrapping_add(cycles);
            apply_pending_status(device);
            if device.rsp.cpu.broken || (device.rsp.regs[SP_STATUS_REG] & SP_STATUS_HALT) != 0 {
                break;
            }
            iters += 1;
            if iters >= 100_000 {
                break;
            }
        }
        device.rsp.in_shadow_aud = false;

        saved_rsp.restore_into(device);
        device.mi.regs = saved_mi_regs;
        device.cpu.events = saved_events;
        device.cpu.next_event = saved_next_event;
        device.cpu.next_event_count = saved_next_event_count;
        device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = saved_count;
    }

    device.rsp.cpu.broken = true;
    device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_SIG2;
    device::events::create_event(device, device::events::EVENT_TYPE_SP, SHADOW_AUD_SP_CYCLES);
    true
}

const SHADOW_GFX_SP_CYCLES: u64 = 10_000;
const SHADOW_GFX_DP_CYCLES: u64 = 20_000;

/// In rollback mode (when graphics RSP skipping is enabled), isolate fresh `M_GFXTASK`
/// executions (`OSTask.type == 1`, `pc == 0`, not yielded, no active SP DMA):
/// - On resimulated frames: skip LLE RSP + Parallel-RDP completely (`0` instructions, `0` DMAs)
///   and schedule fixed deterministic `EVENT_TYPE_SP` / `EVENT_TYPE_DP` completion.
/// - On visible frames: execute the real LLE RSP microcode + real Vulkan Parallel-RDP in a
///   synchronous shadow sandbox, restore any RDRAM FIFO (`output_buff`) / RSP / RDP / event
///   mutations, and apply the exact same deterministic completion so visible and resimulated
///   frames produce bit-identical guest state.
fn try_run_shadow_gfx_task(device: &mut device::Device) -> bool {
    if device.rsp.in_shadow_gfx
        || device.rsp.in_shadow_aud
        || !crate::rollback::shadow_gfx_enabled(device)
        || device.rsp.regs[SP_DMA_BUSY_REG] != 0
        || device.rsp.regs[SP_STATUS_REG] & SP_STATUS_SSTEP != 0
        || device.rdp.regs_dpc[device::rdp::DPC_STATUS_REG] & device::rdp::DPC_STATUS_FREEZE != 0
        || device.rsp.regs2[SP_PC_REG] != 0
        || !is_valid_ostask(&device.rsp.mem, device.rdram.mem.len(), 1)
    {
        return false;
    }

    if crate::rollback::is_resimulating(device) {
        if let Some(rb) = &mut device.rollback
            && let Some(cs) = &mut rb.camera_smooth
        {
            cs.note_hidden_gfx(&device.rdram.mem);
        }
    } else {
        // Snapshot mutable RSP/RDP/MI/CPU-event state before shadow LLE GFX run.
        let saved_rsp = crate::rollback::state::RspMutableState::from_rsp(&device.rsp);
        let saved_rdp = device.rdp.clone();
        let saved_rdp_timing = ui::video::save_timing_state();
        let saved_mi_regs = device.mi.regs;
        let saved_events = device.cpu.events;
        let saved_next_event = device.cpu.next_event;
        let saved_next_event_count = device.cpu.next_event_count;
        let saved_count = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];

        device.rsp.in_shadow_gfx = true;
        device.rsp.shadow_rdram_undo.clear();

        if let Some(rb) = &mut device.rollback
            && let Some(cs) = &mut rb.camera_smooth
        {
            let data_ptr = u32::from_be_bytes(device.rsp.mem[0xFF0..0xFF4].try_into().unwrap());
            cs.prepare_shown_gfx(
                &mut device.rdram.mem,
                data_ptr,
                &mut device.rsp.shadow_rdram_undo,
            );
        }

        let mut iters = 0u32;
        loop {
            device.rsp.cpu.sync_point = false;
            device.rsp.last_status_value = None;
            device.rdp.last_status_value = 0;
            let cycles = device::rsp_cpu::run(device);
            device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] =
                device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG].wrapping_add(cycles);
            apply_pending_status(device);
            if device.rsp.cpu.broken || (device.rsp.regs[SP_STATUS_REG] & SP_STATUS_HALT) != 0 {
                break;
            }
            iters += 1;
            if iters >= 100_000 {
                break;
            }
        }

        device.rsp.in_shadow_gfx = false;

        // Undo any RDRAM writes performed by SP Read DMA (e.g. RDP FIFO output_buff) in reverse order.
        let undo = std::mem::take(&mut device.rsp.shadow_rdram_undo);
        for (addr, orig) in undo.into_iter().rev() {
            device.rdram.mem[addr..addr + orig.len()].copy_from_slice(&orig);
        }

        saved_rsp.restore_into(device);
        device.rdp = saved_rdp;
        ui::video::load_timing_state(&saved_rdp_timing);
        device.mi.regs = saved_mi_regs;
        device.cpu.events = saved_events;
        device.cpu.next_event = saved_next_event;
        device.cpu.next_event_count = saved_next_event_count;
        device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = saved_count;
    }

    // Apply identical deterministic completion on both visible and resimulated frames.
    device.rsp.cpu.broken = true;
    device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_SIG2;
    device::events::create_event(device, device::events::EVENT_TYPE_SP, SHADOW_GFX_SP_CYCLES);
    device::rdp::schedule_shadow_dp_complete(device, SHADOW_GFX_DP_CYCLES);
    true
}

fn do_task(device: &mut device::Device) {
    // single-step mode: the burst ends after one instruction
    device.rsp.cpu.sync_point = device.rsp.regs[SP_STATUS_REG] & SP_STATUS_SSTEP != 0;
    device.rsp.last_status_value = None;
    device.rdp.last_status_value = 0;
    if device.rsp.regs[SP_DMA_BUSY_REG] == 1 {
        device.rsp.run_after_dma = true
    } else {
        let timer = device::rsp_cpu::run(device);
        device::events::create_event(device, device::events::EVENT_TYPE_SP, timer)
    }
}

fn apply_pending_status(device: &mut device::Device) {
    let pending = std::mem::take(&mut device.rsp.pending_status);
    if pending != 0 {
        update_sp_status(device, pending)
    }
}

pub fn rsp_event(device: &mut device::Device) {
    apply_pending_status(device);
    if device.rsp.cpu.broken {
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_HALT | SP_STATUS_BROKE;

        if device.rsp.regs[SP_STATUS_REG] & SP_STATUS_INTR_BREAK != 0 {
            device::mi::set_rcp_interrupt(device, device::mi::MI_INTR_SP)
        }
        return;
    }
    if device.rsp.regs[SP_STATUS_REG] & SP_STATUS_HALT != 0 {
        return;
    }
    // single-step mode: the RSP halts itself after each instruction
    if device.rsp.regs[SP_STATUS_REG] & SP_STATUS_SSTEP != 0 {
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_HALT;
        return;
    }
    do_task(device)
}

pub fn init(device: &mut device::Device) {
    device.rsp.regs[SP_STATUS_REG] = 1;
    device::rsp_cpu::init(device);
}

#[cfg(test)]
mod tests {
    use super::ShadowAudioOverlay;
    use crate::jit::CPU_JIT_PAGES;

    #[test]
    fn shadow_audio_overlay_coherency_and_unaligned_reads() {
        let mut rdram = vec![0u8; 0x10000];
        rdram[0x2000..0x2004].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        rdram[0x2004..0x2008].copy_from_slice(&[0x55, 0x66, 0x77, 0x88]);

        let mut ov = ShadowAudioOverlay::default();
        ov.write_word(0x2000, [0xAA, 0xBB, 0xCC, 0xDD], &rdram);

        // Shadow word overrides RDRAM; untouched sibling falls through to RDRAM.
        assert_eq!(ov.read_word(0x2000, &rdram), [0xAA, 0xBB, 0xCC, 0xDD]);
        assert_eq!(ov.read_word(0x2004, &rdram), [0x55, 0x66, 0x77, 0x88]);
        assert_eq!(ov.read_byte(0x2002, &rdram), 0xCC);
        assert_eq!(ov.read_byte(0x2005, &rdram), 0x66);

        // CPU writes to a sibling word on the SAME shared 4 KiB page: shadow word survives.
        let mut dirty = [0u8; CPU_JIT_PAGES];
        rdram[0x2004..0x2008].copy_from_slice(&[0x99, 0x99, 0x99, 0x99]);
        dirty[2] = 1;
        ov.sync_cpu_writes(&dirty, &rdram);
        assert_eq!(ov.read_word(0x2000, &rdram), [0xAA, 0xBB, 0xCC, 0xDD]);
        assert_eq!(ov.read_word(0x2004, &rdram), [0x99, 0x99, 0x99, 0x99]);

        // CPU overwrites the shadow word itself on that shared page: word invalidates cleanly.
        rdram[0x2000..0x2004].copy_from_slice(&[0x01, 0x02, 0x03, 0x04]);
        ov.sync_cpu_writes(&dirty, &rdram);
        assert_eq!(ov.read_word(0x2000, &rdram), [0x01, 0x02, 0x03, 0x04]);

        // Full audio-only page dirtied by CPU bzero (same 0x00000000 baseline): whole page invalidates.
        for off in (0x3000..0x4000).step_by(4) {
            ov.write_word(off, [0xDE, 0xAD, 0xBE, 0xEF], &rdram);
        }
        assert_eq!(ov.read_word(0x3000, &rdram), [0xDE, 0xAD, 0xBE, 0xEF]);
        dirty[2] = 0;
        dirty[3] = 1;
        ov.sync_cpu_writes(&dirty, &rdram);
        assert_eq!(ov.read_word(0x3000, &rdram), [0, 0, 0, 0]);

        // PI DMA range invalidation clears overlapping pages.
        ov.write_word(0x4000, [1, 2, 3, 4], &rdram);
        ov.invalidate_range(0x4000, 16);
        assert_eq!(ov.read_word(0x4000, &rdram), [0, 0, 0, 0]);
    }
}
