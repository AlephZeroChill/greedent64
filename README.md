# Greedent64

**Greedent64** is a feature-rich ("fat") fork of [Gopher64](https://github.com/gopher64/gopher64) built for high-performance, deterministic N64 emulation and **[BrawlOnline.net](https://brawlonline.net)** whole-machine rollback netplay (with first-class support for *Super Smash Bros. 64* and *Smash Remix*).

All Greedent64-specific subsystems are cleanly isolated under `src/jit/`, `src/rollback/`, and `third_party/`, keeping the diff against upstream Gopher64 minimal (<200 lines across upstream Rust files) so hardware accuracy fixes, Parallel-RDP updates, and UI improvements from upstream Gopher64 can be merged cleanly.

---

## Key Additions Over Upstream Gopher64

- **Cross-Platform 2-Tier Cranelift CPU & RSP JITs (`src/jit/`)**: Direct-RDRAM fast-mem VR4300 CPU JIT (Tier-0 `fastalloc` first compile + per-frame budgeted Tier-1 `opt_level=speed` promotion + tail-call block chaining) and RSP SU/VU JIT targeting x86-64 and AArch64 across Windows, macOS (Apple Silicon), and Linux with deterministic IEEE-754 floating-point codegen (no implicit FMA contraction).
- **Sub-40 µs Delta Rollback Engine & Shadow GFX/Audio Isolation (`src/rollback/mem.rs`, `state.rs`, `src/device/rsp_interface.rs`)**: 1-instruction inline JIT dirty-page write barrier (`rdram_dirty[2048]`) + 64-byte cache-line undo-log snapshots + incremental 64-bit XOR RDRAM hashing + shadow-isolated `M_GFXTASK`/`M_AUDTASK` (`ShadowAudioOverlay`) and lean snapshots (`~34 µs` save, `~10–44 µs` restore, `0.65–0.77 ms/f` 4P resimulation) with zero OS signal handlers or `mprotect` traps.
- **Native GameCube Controller Adapter Support (`src/ui/gc_adapter.rs`)**: Pure-Rust Wii U / Switch WUP-028 (`057e:0337`) driver via `nusb` (Linux `usbfs`, Windows WinUSB, macOS IOKit — zero C `libusb` dependency), up to 1000 Hz polling, held-stick-safe origin calibration, GameCube stick range scaling (`±100` → full `±85` N64 range), springless trigger support, WaveBird-safe Rumble Pak output, and interactive profile binding.
- **BrawlOnline.net Whole-Machine Rollback (`src/rollback/net.rs`, `bridge.rs`, `harness.rs`)**:
  - Vendored bit-identical `GekkoLib` (2–4P UDP rollback + `'S'` v1 subframe input suggestions + N64 `SuggestionWorseCost` judge + `gekko_frames_ahead()` pacing).
  - Strict `'H'` v2 pre-sync handshake verifying ROM SHA-256, RDRAM size (4 MiB / 8 MiB Expansion Pak), overclock mode, and S0 RAM/core hashes.
  - Vendored BrawlOnline ENet 1.3 + IPv6 (`ENET_BRAWL_IPV6=1`) matchmaking room client (`mm.brawlonline.net:43113`), NAT `mods-endpoint` probe, and `<User>/Online/` launcher file handoff.
  - BrawlOnline v1 JSON-over-TCP automation harness (`--harness-port`).

---

## Why Build on Gopher64 for BrawlOnline?

**RMG-K** (`mupen64plus` + RMG) is a great, fast, battle-tested emulator for Smash 64 and Smash Remix—with mature Kaillera tooling, strong x86-64 dynarec performance, and swappable plugins including both Parallel-RDP and GLideN64 (helpful on older or non-Vulkan GPUs).

Greedent64 starts from **Gopher64** because its architecture is an especially clean fit for **BrawlOnline.net's** specific goal: shipping whole-machine GekkoNet rollback with subframe input suggestions across **Windows, macOS (including Apple Silicon ARM64), and Linux (x86-64 & ARM64)** while keeping long-term maintenance light:

- **One monolithic Rust `Device` struct, no plugin boundaries:** CPU, COP0/1, caches, RSP, RDP timing, PIF/Joybus, VI/AI/PI/SI/MI, RNG, and saves all live in one strongly-typed struct with Parallel-RDP statically linked in-tree. Whole-machine rollback, deterministic state hashing, and Parallel-RDP resim-skip don't have to coordinate across separate C/C++ core and plugin ABIs.
- **One cross-platform JIT backend (Cranelift):** Rather than maintaining separate hand-written x86-64 and ARM assembly emitters across Windows, macOS ARM64, and Linux—and verifying cross-ISA determinism and dirty-memory barriers per backend—Cranelift lets Greedent64 emit deterministic x86-64 and AArch64 code (plus a 1-instruction `rdram_dirty` write barrier, with no OS-specific `mprotect`/`SIGSEGV`/VEH traps) from a single Rust IR.
- **Single-upstream maintainability:** Upstream Gopher64 is one actively developed Rust repository. Keeping all JIT and rollback additions isolated under `src/jit/`, `src/rollback/`, and `third_party/` keeps the diff against upstream core files under ~200 lines, instead of carrying deep rollback and dynarec changes across RMG, `mupen64plus-core`, and multiple plugins.

The main trade-off is that Greedent64 is **Parallel-RDP-only** (requiring Vulkan, or MoltenVK on macOS) rather than offering GLideN64 fallback for non-Vulkan hardware—a trade-off that pays off in simpler determinism and fast resim-skip for online play.

---

## Verified Performance & Rollback Benchmarks

Measured on Linux x86-64 (Parallel-RDP Vulkan, headless live gameplay, non-frozen frames verified):

### Warm Gameplay Throughput (Uncapped, Parallel-RDP)
| Workload | Greedent64 | RMG-K (mupen64plus) |
|---|---:|---:|
| **Vanilla SSB64 — 1v1** | **531.0 FPS** (1% low 183.2, p99 3.52 ms) | 502.3 FPS |
| **Vanilla SSB64 — 4P** | **395.2 FPS** (1% low 155.0, p99 4.61 ms) | 371.7 FPS |
| **Smash Remix 2.0.1 — 4P** (8 MiB Expansion Pak) | **357.1 FPS** (1% low 148.2, p99 4.87 ms) | — |

### Rollback Determinism & Latency
| Test Suite | Result | Snapshot | Restore | Resimulation |
|---|---|---:|---:|---:|
| **Local 8-Frame Rollback Stress — Vanilla SSB64 4P** | **45/45 cycles, 0 mismatches** | **34.8 µs** | **44.1 µs** (2f: **13.0 µs**) | **0.77 ms/f** (~1,299 FPS) |
| **Local 8-Frame Rollback Stress — Smash Remix 2.0.1 4P** | **45/45 cycles, 0 mismatches** | **33.6 µs** | **38.5 µs** (2f: **10.3 µs**) | **0.65 ms/f** (~1,538 FPS) |
| **2P WAN-Jitter Loopback — Vanilla SSB64** (`40±15 ms`, `1%` loss, `1f` delay) | **0 desyncs, 0 stalls**, `'S'` `hurt=0` | **29.9–30.4 µs** | **14.2–15.5 µs** | **1.23–1.75 ms/f** (2–4f bursts) |
| **4P WAN-Jitter Loopback — Smash Remix 2.0.1** (`35±10 ms`, `1f` delay) | **0 desyncs, 0 stalls**, `'S'` `hurt=0` | **37.4–37.9 µs** | **17.0–19.6 µs** | **1.56–1.64 ms/f** (4 concurrent Vulkan peers) |

*For reference on the same Linux x86-64 machine (4P Vanilla SSB64), RMG-K's Stress Debug Replay measured `0.99 ms/f` resimulation with GLideN64 (HLE) and `3.92 ms/f` with Parallel-RDP (LLE), with `465 µs` save / `662 µs` restore (note: RMG-K on Linux lacks Win32 `MEM_WRITE_WATCH` and copies full RDRAM; Windows snapshot overhead is lower). On games that read GPU framebuffer pixels or mixed audio back on the CPU, shadow GFX/Audio skip can be disabled via `GREEDENT64_NO_GFX_RSP_SKIP=1` (`2.40 ms/f` on 4P SSB64).*

### Accuracy Verification
- **89/89** Dillonb + PeterLemon N64 CPU, CP0, CP1/FPU, and RSP accuracy test ROMs clean.
- **48M+** lockstep-verified SSB64 / Smash Remix CPU blocks (Tier-0 & Tier-1) and **12.87M** RSP bursts with **0** architectural mismatches against the reference interpreter.

---

## BrawlOnline CLI & Automation Harness

```bash
greedent64 \
  --user-dir "/path/to/BrawlOnline/User" \
  --mods-room '{"host":true,"build":{"hash":"<64 lowercase hex>","name":"Smash Remix 2.0.1"},"public":true,"controller":"n64","delay":2}' \
  /path/to/rom.z64
```

| Flag | Env Fallback | Purpose |
|---|---|---|
| `--rollback-netplay` | `GREEDENT64_ROLLBACK=1` | Arm deterministic rollback engine & JIT |
| `--machine-session <json>` | `PPR_MACHINE_SESSION` | Direct 2–4P whole-machine session (`slot`, `port`, `delay`, `peers`, `rtc`, `start_boot_frame`) |
| `--mods-room <json>` | `PPR_MODS_ROOM` | BrawlOnline room config (`host` or `join`, `build`, `public`, `controller`, `delay`) |
| `--user-dir <dir>` | `GREEDENT64_BRAWLONLINE_USER_DIR` | BrawlOnline `<User>` dir containing `Online/` handoff files |
| `--online-dir <dir>` | `GREEDENT64_BRAWLONLINE_ONLINE_DIR` | Direct path to `Online/` directory |
| `--mm-host <host>` / `--mm-port <port>` | `GREEDENT64_MM_HOST` / `GREEDENT64_MM_PORT` | Override `mm.brawlonline.net:43113` |
| `--use-dev-server` | — | Connect matchmaking to `127.0.0.1:43113` |
| `--input-delay <0..9>` | `GREEDENT64_NET_DELAY` | Override local GekkoNet input delay |
| `--harness-port <port>` | `PPR_HARNESS_PORT` | Start BrawlOnline v1 JSON-over-TCP harness on `127.0.0.1:<port>` |
| `--mute-audio` | `GREEDENT64_MUTE_AUDIO=1` | Mute host audio output (keeps guest audio deterministic) |

### Runtime Debug / Benchmark Environment Variables
All `GREEDENT64_*` toggles also accept legacy `GOPHER64_*` names:
- `GREEDENT64_NO_JIT=1`, `GREEDENT64_NO_CPU_JIT=1`, `GREEDENT64_NO_RSP_JIT=1` — fall back to upstream cycle-exact interpreter.
- `GREEDENT64_VERIFY_CPU_JIT=1`, `GREEDENT64_VERIFY_RSP_JIT=1` — lockstep differential verification against the interpreter.
- `GREEDENT64_NO_GFX_RSP_SKIP=1` — disable rollback shadow GFX/Audio isolation (for games with CPU framebuffer/audio readback).
- `GREEDENT64_ROLLBACK_TEST=<depth>` — run continuous local `RunA`/`RunB` determinism & timing stress test.
- `GREEDENT64_NET_SIM_LATENCY_MS`, `GREEDENT64_NET_SIM_JITTER_MS`, `GREEDENT64_NET_SIM_LOSS_PCT` — built-in WAN impairment simulator.

---

## Building

1. Install Rust, `clang`/`llvm` (`lld` recommended for thin-LTO on Linux), and [SDL3 build dependencies](https://wiki.libsdl.org/SDL3/README-linux#build-dependencies).
2. Clone with submodules (`git submodule update --init --recursive`).
3. Build release:
   ```bash
   cargo build --release
   ./target/release/greedent64 /path/to/rom.z64
   ```
   *(On Linux x86-64, `.cargo/config.toml` defaults to `clang` + `lld` automatically so Rust links Parallel-RDP's Clang thin-LTO archive cleanly.)*

### Portable Mode
Create a `portable.txt` file next to the `greedent64` executable to store config, saves, and cache in `portable_data/`.

---

## Upstream Sync Design

Greedent64 is intentionally structured to stay easy to rebase/merge against [upstream Gopher64](https://github.com/gopher64/gopher64):
- All JIT code lives under [`src/jit/`](src/jit/) and [`src/jit.rs`](src/jit.rs).
- All BrawlOnline rollback, ENet bridge, and harness code lives under [`src/rollback/`](src/rollback/) and [`third_party/`](third_party/).
- Core upstream hooks are restricted to minimal, isolated call sites in `src/device.rs`, `src/device/{cpu,pi,pif,rdram,rsp_cpu,rsp_interface,si,vi,controller}.rs`, `src/ui/{audio,video}.rs`, `src/lib.rs`, `build.rs`, and `parallel-rdp/interface.{hpp,cpp}`.

---

## License & Attribution

Greedent64 is licensed under the **GPLv3** license, forked from [Gopher64](https://github.com/gopher64/gopher64).
- Upstream Gopher64 adapts components from [mupen64plus](https://github.com/mupen64plus/mupen64plus-core/blob/master/LICENSES) and [ares](https://github.com/ares-emulator/ares/blob/master/LICENSE), and uses [parallel-rdp-standalone](https://github.com/Themaister/parallel-rdp-standalone).
- Vendored rollback networking libraries in [`third_party/`](third_party/) are pinned from [brawlonline.net](https://github.com/sarahkittyy/brawlonline.net) ([`PINNED.json`](third_party/brawlonline/PINNED.json)): **GekkoNet** (BSD 2-Clause) and **ENet 1.3 + BrawlOnline IPv6** (MIT).
