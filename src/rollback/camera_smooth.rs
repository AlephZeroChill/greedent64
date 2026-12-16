//! LLE rollback camera smoothing for Super Smash Bros. 64 (US, JP) and Smash Remix.
//!
//! Ported from RMG-K's `CameraSmooth.cpp` (`gmcamera.c` easing model) and adapted for
//! Greedent64's cycle-accurate LLE RSP + Parallel-RDP renderer:
//! - On resimulated (hidden) `M_GFXTASK` frames, only reads RDRAM to snapshot the camera
//!   state the skipped display list would have drawn.
//! - On visible (shown) `M_GFXTASK` frames after a rollback, freezes the presented camera
//!   where it was last shown (`e += jolt`), steps one frame of SSB64's own `gmcamera.c`
//!   easing (`panScale`, `eyeGoal` using `dLBCommonSinLookup`, quake push scaling, Zebes
//!   acid floor), walks the F3DEX2 display list from `OSTask.data_ptr` to locate the
//!   64-byte fixed-point `G_MTX_PROJECTION | G_MTX_LOAD` matrix matching `gGMCameraMatrix`,
//!   temporarily substitutes `C * M` inside `try_run_shadow_gfx_task`'s `shadow_rdram_undo`
//!   sandbox, and restores the exact original 64 RDRAM bytes immediately after LLE RSP
//!   execution so deterministic RDRAM is never modified.
//!
//! Automatically enabled in rollback mode for SSB64 / Smash Remix ROMs (`?AL?`); opt out
//! via `GREEDENT64_NO_CAMERA_SMOOTH=1`.

const SCENE_VS_BATTLE: u8 = 0x16;
const GAME_STATUS_OFF: u32 = 0x11;
const GAME_STATUS_GO: u8 = 1;
const GROUND_LIGHT_ANGLE_Z_OFF: u32 = 0x68;
const ZEBES_ACID_RISE: u8 = 3;
const GOBJ_KIND_OFF: u32 = 0x0F;
const GOBJ_OBJ_OFF: u32 = 0x74;
const COBJ_EYE_OFF: u32 = 0x3C;
const COBJ_AT_OFF: u32 = 0x48;
const COBJ_UP_OFF: u32 = 0x54;

const EPS: f64 = 0.01;
const SAFETY_CUT: f64 = 20_000.0;
const SELFCHECK_RATIO_MAX: f64 = 1e-3;
const MAX_DL_CMDS: usize = 16_384;
const MAX_DL_STACK: usize = 18;

#[derive(Copy, Clone)]
struct Addrs {
    scene_current: u32,
    battle_state: u32,
    camera_gobj: u32,
    pause_eye_y: u32,
    pause_eye_x: u32,
    camera_matrix: u32,
    camera_func: u32,
    camera_target_dist: u32,
    camera_vel_at: u32,
    ground_data: u32,
    sin_table: u32,
    zebes_acid_curr: u32,
    zebes_acid_step: u32,
    zebes_acid_status: u32,
    func_default: u32,
    func_inishie: u32,
    func_zebes: u32,
}

/// Super Smash Bros. (US) and Smash Remix (keeps US symbol addresses).
const ADDRS_US: Addrs = Addrs {
    scene_current: 0x800A_4AD0,
    battle_state: 0x800A_50E8,
    camera_gobj: 0x8013_1460,
    pause_eye_y: 0x8013_1464,
    pause_eye_x: 0x8013_1468,
    camera_matrix: 0x8013_1470,
    camera_func: 0x8013_14BC,
    camera_target_dist: 0x8013_14C0,
    camera_vel_at: 0x8013_14C4,
    ground_data: 0x8013_1300,
    sin_table: 0x800D_4CA0,
    zebes_acid_curr: 0x8013_13FC,
    zebes_acid_step: 0x8013_1400,
    zebes_acid_status: 0x8013_1406,
    func_default: 0x8010_C734,
    func_inishie: 0x8010_CB48,
    func_zebes: 0x8010_C8C4,
};

/// Nintendo All-Star! Dairantou Smash Brothers (JP).
const ADDRS_JP: Addrs = Addrs {
    scene_current: 0x800A_2A90,
    battle_state: 0x800A_30A8,
    camera_gobj: 0x8012_EFF0,
    pause_eye_y: 0x8012_EFF4,
    pause_eye_x: 0x8012_EFF8,
    camera_matrix: 0x8012_F000,
    camera_func: 0x8012_F04C,
    camera_target_dist: 0x8012_F050,
    camera_vel_at: 0x8012_F054,
    ground_data: 0x8012_EE90,
    sin_table: 0x800D_2B50,
    zebes_acid_curr: 0x8012_EF8C,
    zebes_acid_step: 0x8012_EF90,
    zebes_acid_status: 0x8012_EF96,
    func_default: 0x8010_A344,
    func_inishie: 0x8010_A758,
    func_zebes: 0x8010_A4D4,
};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CamModel {
    Off,
    Default,
    Inishie,
    Zebes,
}

impl Addrs {
    fn model_of(&self, func: u32) -> CamModel {
        if func == self.func_default {
            CamModel::Default
        } else if func == self.func_inishie {
            CamModel::Inishie
        } else if func == self.func_zebes {
            CamModel::Zebes
        } else {
            CamModel::Off
        }
    }
}

#[derive(Copy, Clone, Debug, Default)]
struct Vec3 {
    x: f64,
    y: f64,
    z: f64,
}

impl Vec3 {
    const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    #[inline]
    fn add(self, o: Self) -> Self {
        Self {
            x: self.x + o.x,
            y: self.y + o.y,
            z: self.z + o.z,
        }
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self {
            x: self.x - o.x,
            y: self.y - o.y,
            z: self.z - o.z,
        }
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
            z: self.z * s,
        }
    }

    #[inline]
    fn len(self) -> f64 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    #[inline]
    fn max_abs(self) -> f64 {
        self.x.abs().max(self.y.abs()).max(self.z.abs())
    }
}

type M4 = [[f64; 4]; 4];

#[derive(Copy, Clone, Debug)]
struct Cam {
    eye: Vec3,
    at: Vec3,
    up: Vec3,
    vel: Vec3,
    dist: f32,
    model: CamModel,
}

#[derive(Copy, Clone, Default)]
struct FocusCtx {
    pause_eye_y: f32,
    pause_eye_x: f32,
    light_z: f32,
    zebes: bool,
    acid_floor: f32,
}

#[inline]
fn in_rdram(rdram: &[u8], addr: u32, size: usize) -> bool {
    let phys = (addr & 0x1FFF_FFFF) as usize;
    phys.checked_add(size).is_some_and(|end| end <= rdram.len())
}

#[inline]
fn is_kseg0_ptr(rdram: &[u8], ptr: u32, size: usize) -> bool {
    (ptr & 0xE000_0000) == 0x8000_0000 && (ptr & 3) == 0 && in_rdram(rdram, ptr, size)
}

#[inline]
fn read_u8(rdram: &[u8], addr: u32) -> u8 {
    let phys = (addr & 0x1FFF_FFFF) as usize;
    #[cfg(target_endian = "little")]
    let idx = phys ^ 3;
    #[cfg(target_endian = "big")]
    let idx = phys;
    rdram.get(idx).copied().unwrap_or(0)
}

#[inline]
fn read_u32(rdram: &[u8], addr: u32) -> u32 {
    let phys = (addr & 0x1FFF_FFFC) as usize;
    if phys + 4 <= rdram.len() {
        u32::from_ne_bytes(rdram[phys..phys + 4].try_into().unwrap())
    } else {
        0
    }
}

#[inline]
fn write_u32(rdram: &mut [u8], phys: usize, val: u32) {
    if phys + 4 <= rdram.len() {
        rdram[phys..phys + 4].copy_from_slice(&val.to_ne_bytes());
    }
}

#[inline]
fn read_f32(rdram: &[u8], addr: u32) -> f32 {
    f32::from_bits(read_u32(rdram, addr))
}

#[inline]
fn read_f32_finite(rdram: &[u8], addr: u32) -> f32 {
    let f = read_f32(rdram, addr);
    if f.is_finite() { f } else { 0.0 }
}

#[inline]
fn read_vec(rdram: &[u8], addr: u32) -> Option<Vec3> {
    let x = read_f32(rdram, addr);
    let y = read_f32(rdram, addr.wrapping_add(4));
    let z = read_f32(rdram, addr.wrapping_add(8));
    if x.is_finite() && y.is_finite() && z.is_finite() {
        Some(Vec3 {
            x: x as f64,
            y: y as f64,
            z: z as f64,
        })
    } else {
        None
    }
}

fn read_camera_matrix(rdram: &[u8], base: u32) -> M4 {
    let mut m = [[0.0f64; 4]; 4];
    for (i, row) in m.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = read_f32(rdram, base + ((i * 4 + j) * 4) as u32) as f64;
        }
    }
    m
}

/// Decode a 64-byte N64 s15.16 fixed-point `Mtx` from RDRAM into `M4`.
fn read_n64_mtx_f64(rdram: &[u8], phys: usize) -> Option<M4> {
    if phys + 64 > rdram.len() || (phys & 3) != 0 {
        return None;
    }
    let mut m = [[0.0f64; 4]; 4];
    for k in 0..8usize {
        let int_w = read_u32(rdram, (phys + k * 4) as u32);
        let frac_w = read_u32(rdram, (phys + 32 + k * 4) as u32);
        let idx0 = k * 2;
        let idx1 = idx0 + 1;
        let hi_fixed = ((((int_w >> 16) as u16 as i16) as i32) << 16) | ((frac_w >> 16) as i32);
        let lo_fixed =
            ((((int_w & 0xFFFF) as u16 as i16) as i32) << 16) | ((frac_w & 0xFFFF) as i32);
        m[idx0 / 4][idx0 % 4] = (hi_fixed as f64) / 65536.0;
        m[idx1 / 4][idx1 % 4] = (lo_fixed as f64) / 65536.0;
    }
    Some(m)
}

/// Encode `M4` into a 64-byte N64 s15.16 fixed-point `Mtx` in RDRAM.
fn write_n64_mtx_f64(rdram: &mut [u8], phys: usize, m: &M4) {
    if phys + 64 > rdram.len() || (phys & 3) != 0 {
        return;
    }
    let to_fixed = |v: f64| -> (u16, u16) {
        let scaled = (v * 65536.0)
            .round()
            .clamp(i32::MIN as f64, i32::MAX as f64) as i32;
        ((scaled >> 16) as u16, (scaled & 0xFFFF) as u16)
    };
    for k in 0..8usize {
        let idx0 = k * 2;
        let idx1 = idx0 + 1;
        let (i0, f0) = to_fixed(m[idx0 / 4][idx0 % 4]);
        let (i1, f1) = to_fixed(m[idx1 / 4][idx1 % 4]);
        write_u32(rdram, phys + k * 4, ((i0 as u32) << 16) | (i1 as u32));
        write_u32(rdram, phys + 32 + k * 4, ((f0 as u32) << 16) | (f1 as u32));
    }
}

fn look_at(eye: Vec3, at: Vec3, up: Vec3) -> Option<M4> {
    let mut l = at.sub(eye);
    let n = l.len();
    if n < 1e-6 {
        return None;
    }
    l = l.scale(-1.0 / n);
    let mut r = Vec3 {
        x: up.y * l.z - up.z * l.y,
        y: up.z * l.x - up.x * l.z,
        z: up.x * l.y - up.y * l.x,
    };
    let rn = r.len();
    if rn < 1e-9 {
        return None;
    }
    r = r.scale(1.0 / rn);
    let mut u = Vec3 {
        x: l.y * r.z - l.z * r.y,
        y: l.z * r.x - l.x * r.z,
        z: l.x * r.y - l.y * r.x,
    };
    let un = u.len();
    if un < 1e-9 {
        return None;
    }
    u = u.scale(1.0 / un);
    Some([
        [r.x, u.x, l.x, 0.0],
        [r.y, u.y, l.y, 0.0],
        [r.z, u.z, l.z, 0.0],
        [
            -(eye.x * r.x + eye.y * r.y + eye.z * r.z),
            -(eye.x * u.x + eye.y * u.y + eye.z * u.z),
            -(eye.x * l.x + eye.y * l.y + eye.z * l.z),
            1.0,
        ],
    ])
}

fn rigid_inverse(v: &M4) -> M4 {
    let mut inv = [[0.0f64; 4]; 4];
    for i in 0..3 {
        for j in 0..3 {
            inv[i][j] = v[j][i];
        }
    }
    for j in 0..3 {
        inv[3][j] = -(v[3][0] * v[j][0] + v[3][1] * v[j][1] + v[3][2] * v[j][2]);
    }
    inv[3][3] = 1.0;
    inv
}

fn mat_mul(a: &M4, b: &M4) -> M4 {
    let mut out = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] =
                a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + a[i][3] * b[3][j];
        }
    }
    out
}

fn selfcheck_ratio(view_inv: &M4, m: &M4) -> f64 {
    let p = mat_mul(view_inv, m);
    let mut max_all = 0.0f64;
    for row in &p {
        for &v in row {
            max_all = max_all.max(v.abs());
        }
    }
    if max_all <= 0.0 {
        return 1.0;
    }
    const ZEROS: [(usize, usize); 11] = [
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 0),
        (1, 2),
        (1, 3),
        (2, 0),
        (2, 1),
        (3, 0),
        (3, 1),
        (3, 3),
    ];
    let mut max_zero = 0.0f64;
    for (r, c) in ZEROS {
        max_zero = max_zero.max(p[r][c].abs());
    }
    max_zero / max_all
}

fn camera_explains(cam: &Cam, m: &M4) -> bool {
    let Some(v) = look_at(cam.eye, cam.at, cam.up) else {
        return false;
    };
    let v_inv = rigid_inverse(&v);
    selfcheck_ratio(&v_inv, m) < SELFCHECK_RATIO_MAX
}

fn matrices_match_fixed(mtx: &M4, g: &M4) -> bool {
    for i in 0..4 {
        for j in 0..4 {
            let tol = 2.0 / 65536.0 + 1e-6 * g[i][j].abs();
            if (mtx[i][j] - g[i][j]).abs() > tol {
                return false;
            }
        }
    }
    true
}

#[inline]
fn clc_dtor(x: f32) -> f32 {
    (x * std::f32::consts::PI) / 180.0_f32
}

#[inline]
fn pan_scale(dist: f32) -> f32 {
    if dist > 15000.0 {
        0.1
    } else if dist < 2000.0 {
        0.05
    } else {
        ((1.0 - ((dist - 2000.0) / 13000.0)) * 0.05) + 0.05
    }
}

#[inline]
fn quake_factor(eye_at_dist: f64) -> f64 {
    if eye_at_dist > 6500.0 {
        eye_at_dist / 6500.0
    } else {
        1.0
    }
}

#[inline]
fn offset_mag(a: Vec3, b: Vec3) -> f64 {
    a.len().max(b.len())
}

/// Walk an F3DEX2 display list starting at `data_ptr` and return all distinct RDRAM
/// physical addresses of 64-byte `G_MTX_PROJECTION | G_MTX_LOAD` matrices that match `g_mtx`.
fn find_f3dex2_camera_matrices(rdram: &[u8], data_ptr: u32, g_mtx: &M4) -> Vec<usize> {
    let mut matched = Vec::new();
    let mut segments = [0u32; 16];
    let mut stack = [0u32; MAX_DL_STACK];
    let mut sp = 0usize;
    let mut pc = data_ptr & 0x00FF_FFFF;

    let resolve = |seg_addr: u32, segs: &[u32; 16]| -> usize {
        let seg = ((seg_addr >> 24) & 0x0F) as usize;
        ((segs[seg].wrapping_add(seg_addr & 0x00FF_FFFF)) & 0x00FF_FFFF) as usize
    };

    for _ in 0..MAX_DL_CMDS {
        let phys = (pc as usize) & !7;
        if phys + 8 > rdram.len() {
            break;
        }
        let w0 = read_u32(rdram, phys as u32);
        let w1 = read_u32(rdram, (phys + 4) as u32);
        pc = pc.wrapping_add(8);

        match (w0 >> 24) as u8 {
            // G_DL (F3DEX2)
            0xDE => {
                let target = resolve(w1, &segments) as u32;
                let branch_no_push = ((w0 >> 16) & 0xFF) != 0;
                if !branch_no_push {
                    if sp >= MAX_DL_STACK {
                        break;
                    }
                    stack[sp] = pc;
                    sp += 1;
                }
                pc = target;
            }
            // G_ENDDL (F3DEX2)
            0xDF => {
                if sp == 0 {
                    break;
                }
                sp -= 1;
                pc = stack[sp];
            }
            // G_MOVEWORD (F3DEX2): G_MW_SEGMENT == 0x06
            0xDB => {
                let index = ((w0 >> 16) & 0xFF) as u8;
                if index == 0x06 {
                    let seg = (((w0 & 0xFFFF) >> 2) as usize) & 0x0F;
                    segments[seg] = w1 & 0x00FF_FFFF;
                }
            }
            // G_MTX (F3DEX2): params = w0 & 0xFF; G_MTX_PROJECTION = 0x04, G_MTX_LOAD = 0x02
            0xDA => {
                let params = (w0 & 0xFF) as u8;
                if (params & (0x04 | 0x02)) == (0x04 | 0x02) {
                    let mtx_phys = resolve(w1, &segments);
                    if !matched.contains(&mtx_phys)
                        && let Some(mtx) = read_n64_mtx_f64(rdram, mtx_phys)
                        && matrices_match_fixed(&mtx, g_mtx)
                    {
                        matched.push(mtx_phys);
                    }
                }
            }
            _ => {}
        }
    }
    matched
}

pub struct CameraSmoother {
    addrs: Addrs,
    sin_table_checked: i8, // -1 unchecked, 1 use RDRAM table, 0 fallback sinf
    hidden_pending: u32,
    snap_valid: bool,
    snap_seq: u32,
    snap: Option<Cam>,
    e_eye: Vec3,
    e_at: Vec3,
    shown_true: Option<Cam>,
    prev_cam: Option<Cam>,
    last_cam_func: u32,
    pub rollbacks_smoothed: u64,
    pub frames_smoothed: u64,
}

impl CameraSmoother {
    /// Detect Super Smash Bros. 64 (US, JP) or Smash Remix from the N64 ROM header (`?AL?`).
    pub fn from_rom(rom: &[u8]) -> Option<Self> {
        if std::env::var_os("GREEDENT64_NO_CAMERA_SMOOTH").is_some() {
            return None;
        }
        if rom.len() < 0x40 || rom[0x3C] != b'A' || rom[0x3D] != b'L' {
            return None;
        }
        let addrs = if rom[0x3E] == b'J' {
            ADDRS_JP
        } else {
            ADDRS_US
        };
        Some(Self {
            addrs,
            sin_table_checked: -1,
            hidden_pending: 0,
            snap_valid: false,
            snap_seq: 0,
            snap: None,
            e_eye: Vec3::ZERO,
            e_at: Vec3::ZERO,
            shown_true: None,
            prev_cam: None,
            last_cam_func: 0,
            rollbacks_smoothed: 0,
            frames_smoothed: 0,
        })
    }

    pub fn reset(&mut self) {
        self.reset_offset();
        self.shown_true = None;
        self.prev_cam = None;
        self.snap_valid = false;
        self.snap = None;
        self.last_cam_func = 0;
        self.hidden_pending = 0;
        self.sin_table_checked = -1;
    }

    fn reset_offset(&mut self) {
        self.e_eye = Vec3::ZERO;
        self.e_at = Vec3::ZERO;
    }

    fn gate_and_read_camera(&self, rdram: &[u8], shown: bool) -> (Option<Cam>, u32) {
        let a = &self.addrs;
        if read_u8(rdram, a.scene_current) != SCENE_VS_BATTLE {
            return (None, 0);
        }
        let battle = read_u32(rdram, a.battle_state);
        if !is_kseg0_ptr(rdram, battle, 0x20)
            || read_u8(rdram, battle.wrapping_add(GAME_STATUS_OFF)) != GAME_STATUS_GO
        {
            return (None, 0);
        }
        let cam_func = read_u32(rdram, a.camera_func);
        let model = a.model_of(cam_func);
        if model == CamModel::Off {
            return (None, cam_func);
        }
        if shown && self.last_cam_func != cam_func {
            return (None, cam_func);
        }
        let gobj = read_u32(rdram, a.camera_gobj);
        if !is_kseg0_ptr(rdram, gobj, 0x78) || read_u8(rdram, gobj.wrapping_add(GOBJ_KIND_OFF)) != 3
        {
            return (None, cam_func);
        }
        let cobj = read_u32(rdram, gobj.wrapping_add(GOBJ_OBJ_OFF));
        if !is_kseg0_ptr(rdram, cobj, 0x60) {
            return (None, cam_func);
        }
        let (Some(eye), Some(at), Some(up)) = (
            read_vec(rdram, cobj.wrapping_add(COBJ_EYE_OFF)),
            read_vec(rdram, cobj.wrapping_add(COBJ_AT_OFF)),
            read_vec(rdram, cobj.wrapping_add(COBJ_UP_OFF)),
        ) else {
            return (None, cam_func);
        };
        let dist = read_f32(rdram, a.camera_target_dist);
        if !dist.is_finite() {
            return (None, cam_func);
        }
        let vel = read_vec(rdram, a.camera_vel_at).unwrap_or(Vec3::ZERO);
        (
            Some(Cam {
                eye,
                at,
                up,
                vel,
                dist,
                model,
            }),
            cam_func,
        )
    }

    fn sin_table_entry(&mut self, rdram: &[u8], i: u32) -> f32 {
        if self.sin_table_checked < 0 {
            self.sin_table_checked = 1;
            const PROBE: [u32; 8] = [0, 1, 100, 256, 512, 768, 1000, 1023];
            for p in PROBE {
                let t = read_f32(rdram, self.addrs.sin_table + p * 4);
                let expected = ((p as f64) * (std::f64::consts::TAU / 4096.0)).sin();
                if !t.is_finite() || ((t as f64) - expected).abs() > 1e-4 {
                    self.sin_table_checked = 0;
                    break;
                }
            }
        }
        if self.sin_table_checked == 1 {
            read_f32(rdram, self.addrs.sin_table + i * 4)
        } else {
            ((i as f64) * (std::f64::consts::TAU / 4096.0)).sin() as f32
        }
    }

    fn lb_sin_index(&mut self, rdram: &[u8], scaled: f32) -> f32 {
        if !scaled.is_finite() || scaled.abs() >= 1e9_f32 {
            return 0.0;
        }
        let index = (scaled as i32 as u16) & 0x0FFF;
        let idx = if (index & 0x0400) != 0 {
            0x03FF - (index & 0x03FF)
        } else {
            index & 0x03FF
        };
        let s = self.sin_table_entry(rdram, idx as u32);
        if (index & 0x0800) != 0 { -s } else { s }
    }

    fn lb_sin(&mut self, rdram: &[u8], angle: f32) -> f32 {
        self.lb_sin_index(rdram, angle * 651.8986_f32)
    }

    fn lb_cos(&mut self, rdram: &[u8], angle: f32) -> f32 {
        const DTOR_90: f32 = 90.0_f32 * ((std::f64::consts::PI / 180.0) as f32);
        self.lb_sin_index(rdram, (angle + DTOR_90) * 651.8986_f32)
    }

    fn read_focus_ctx(&self, rdram: &[u8], model: CamModel) -> FocusCtx {
        let a = &self.addrs;
        let pause_eye_y = read_f32_finite(rdram, a.pause_eye_y);
        let pause_eye_x = read_f32_finite(rdram, a.pause_eye_x);
        let ground = read_u32(rdram, a.ground_data);
        let light_z = if is_kseg0_ptr(rdram, ground, (GROUND_LIGHT_ANGLE_Z_OFF + 4) as usize) {
            read_f32_finite(rdram, ground.wrapping_add(GROUND_LIGHT_ANGLE_Z_OFF))
        } else {
            0.0
        };
        let zebes = model == CamModel::Zebes;
        let acid_floor = if zebes {
            let curr = read_f32_finite(rdram, a.zebes_acid_curr);
            let step = if read_u8(rdram, a.zebes_acid_status) == ZEBES_ACID_RISE {
                read_f32_finite(rdram, a.zebes_acid_step)
            } else {
                0.0
            };
            curr + (step + 3000.0_f32)
        } else {
            0.0
        };
        FocusCtx {
            pause_eye_y,
            pause_eye_x,
            light_z,
            zebes,
            acid_floor,
        }
    }

    fn eye_goal(
        &mut self,
        rdram: &[u8],
        at: [f32; 3],
        dist: f32,
        model: CamModel,
        ctx: &FocusCtx,
    ) -> [f32; 3] {
        let (x, y) = if model != CamModel::Inishie {
            let y = (-clc_dtor((at[1] - 900.0_f32) / 133.0_f32))
                .clamp(clc_dtor(-7.0_f32), clc_dtor(5.0_f32));
            let x = (-clc_dtor(at[0] / 133.0_f32)).clamp(clc_dtor(-17.5_f32), clc_dtor(17.5_f32));
            (x, y)
        } else {
            (0.0, 0.0)
        };
        let angle_x = ctx.pause_eye_y + y + ctx.light_z;
        let vy = -self.lb_sin(rdram, angle_x);
        let vz0 = self.lb_cos(rdram, angle_x);
        let angle_y = ctx.pause_eye_x + x;
        let vx = self.lb_sin(rdram, angle_y) * vz0;
        let vz = vz0 * self.lb_cos(rdram, angle_y);
        let mut out = [at[0] + dist * vx, at[1] + dist * vy, at[2] + dist * vz];
        if ctx.zebes && out[1] < ctx.acid_floor {
            out[1] = ctx.acid_floor;
        }
        out
    }

    fn game_step(&mut self, rdram: &[u8], cur: &Cam, prev: Option<&Cam>) {
        let have_prev = prev.is_some_and(|p| p.model == cur.model);
        let ctx = self.read_focus_ctx(rdram, cur.model);
        let mut v = if have_prev {
            prev.unwrap().vel
        } else {
            Vec3::ZERO
        };
        let mut at_pan_c = [
            (cur.at.x - v.x) as f32,
            (cur.at.y - v.y) as f32,
            (cur.at.z - v.z) as f32,
        ];
        let mut goal_c = self.eye_goal(rdram, at_pan_c, cur.dist, cur.model, &ctx);

        if have_prev {
            let prev_c = prev.unwrap();
            let pe = [
                prev_c.eye.x as f32,
                prev_c.eye.y as f32,
                prev_c.eye.z as f32,
            ];
            let eye_err = |goal: [f32; 3]| -> f64 {
                let ex = ((pe[0] + (goal[0] - pe[0]) * 0.1_f32) as f64 - cur.eye.x).abs();
                let ey = ((pe[1] + (goal[1] - pe[1]) * 0.1_f32) as f64 - cur.eye.y).abs();
                let ez = ((pe[2] + (goal[2] - pe[2]) * 0.1_f32) as f64 - cur.eye.z).abs();
                ex.max(ey).max(ez)
            };
            let pred_err = eye_err(goal_c);
            if pred_err > 0.05 && !(ctx.zebes && goal_c[1] == ctx.acid_floor) {
                let gx = 10.0 * cur.eye.x - 9.0 * prev_c.eye.x;
                let gy = 10.0 * cur.eye.y - 9.0 * prev_c.eye.y;
                let mut a = at_pan_c;
                for _ in 0..6 {
                    let g = self.eye_goal(rdram, a, cur.dist, cur.model, &ctx);
                    let nx = (gx - ((g[0] as f64) - (a[0] as f64))) as f32;
                    let ny = (gy - ((g[1] as f64) - (a[1] as f64))) as f32;
                    if nx == a[0] && ny == a[1] {
                        break;
                    }
                    a[0] = nx;
                    a[1] = ny;
                }
                let g = self.eye_goal(rdram, a, cur.dist, cur.model, &ctx);
                let err2 = eye_err(g);
                if err2 < 0.05 && err2 < pred_err {
                    v.x = cur.at.x - a[0] as f64;
                    v.y = cur.at.y - a[1] as f64;
                    at_pan_c[0] = a[0];
                    at_pan_c[1] = a[1];
                    goal_c = g;
                }
            }
        }

        let s = pan_scale(cur.dist) as f64;
        let e_at_pan = self.e_at.scale(1.0 - s);
        let dv = if have_prev && (v.x != 0.0 || v.y != 0.0 || v.z != 0.0) {
            let p = prev.unwrap();
            let f_c = quake_factor(p.at.sub(p.eye).len());
            let f_s = quake_factor(p.at.add(self.e_at).sub(p.eye.add(self.e_eye)).len());
            v.scale(f_s / f_c - 1.0)
        } else {
            Vec3::ZERO
        };

        let at_pan_s = [
            (at_pan_c[0] as f64 + e_at_pan.x) as f32,
            (at_pan_c[1] as f64 + e_at_pan.y) as f32,
            (at_pan_c[2] as f64 + e_at_pan.z) as f32,
        ];
        let goal_s = self.eye_goal(rdram, at_pan_s, cur.dist, cur.model, &ctx);
        let d_goal = Vec3 {
            x: goal_s[0] as f64 - goal_c[0] as f64,
            y: goal_s[1] as f64 - goal_c[1] as f64,
            z: goal_s[2] as f64 - goal_c[2] as f64,
        };
        self.e_eye = self.e_eye.scale(0.9).add(d_goal.scale(0.1));
        self.e_at = e_at_pan.add(dv);
    }

    fn apply_rollback_jolt(&mut self, depth: u32, dl_cam: &Cam) {
        let Some(shown_true) = self.shown_true else {
            return;
        };
        let ref_cam = if self.snap_valid && self.snap_seq == depth {
            self.snap.as_ref().unwrap_or(dl_cam)
        } else {
            dl_cam
        };
        let j_eye = shown_true.eye.sub(ref_cam.eye);
        let j_at = shown_true.at.sub(ref_cam.at);
        let j = offset_mag(j_eye, j_at);
        if !j.is_finite() || j > SAFETY_CUT {
            self.reset_offset();
        } else if j > 0.0 {
            self.e_eye = self.e_eye.add(j_eye);
            self.e_at = self.e_at.add(j_at);
            let e = offset_mag(self.e_eye, self.e_at);
            if !e.is_finite() || e > SAFETY_CUT {
                self.reset_offset();
            } else {
                self.rollbacks_smoothed += 1;
            }
        }
    }

    /// Record a hidden (resimulated) `M_GFXTASK` frame without mutating RDRAM.
    pub fn note_hidden_gfx(&mut self, rdram: &[u8]) {
        self.hidden_pending = self.hidden_pending.saturating_add(1);
        self.snap_valid = false;
        let (cam_opt, _) = self.gate_and_read_camera(rdram, false);
        if let Some(cam) = cam_opt {
            let g_mtx = read_camera_matrix(rdram, self.addrs.camera_matrix);
            if camera_explains(&cam, &g_mtx) {
                self.snap = Some(cam);
                self.snap_valid = true;
                self.snap_seq = self.hidden_pending;
            }
        }
    }

    /// Step camera smoothing for a visible `M_GFXTASK` frame and, if an active post-rollback
    /// offset exists, temporarily substitute the matched F3DEX2 `G_MTX_PROJECTION|G_MTX_LOAD`
    /// matrix in `rdram`, recording its original 64 bytes in `undo` for immediate restoration.
    pub fn prepare_shown_gfx(
        &mut self,
        rdram: &mut [u8],
        data_ptr: u32,
        undo: &mut Vec<(usize, Vec<u8>)>,
    ) {
        let depth = std::mem::replace(&mut self.hidden_pending, 0);
        let (cam_opt, cam_func) = self.gate_and_read_camera(rdram, true);
        self.last_cam_func = cam_func;

        let Some(dl_cam) = cam_opt else {
            self.reset_offset();
            self.shown_true = None;
            self.prev_cam = None;
            self.snap_valid = false;
            return;
        };

        let g_mtx = read_camera_matrix(rdram, self.addrs.camera_matrix);
        let Some(v_t) = look_at(dl_cam.eye, dl_cam.at, dl_cam.up) else {
            self.reset_offset();
            self.shown_true = None;
            self.prev_cam = None;
            self.snap_valid = false;
            return;
        };
        let v_t_inv = rigid_inverse(&v_t);
        if selfcheck_ratio(&v_t_inv, &g_mtx) >= SELFCHECK_RATIO_MAX {
            self.reset_offset();
            self.shown_true = None;
            self.prev_cam = None;
            self.snap_valid = false;
            return;
        }

        if depth > 0 {
            self.apply_rollback_jolt(depth, &dl_cam);
            if self.snap_valid && self.snap_seq == depth {
                self.prev_cam = self.snap;
            } else {
                self.prev_cam = None;
            }
        }
        self.snap_valid = false;

        let mut draw_eye = Vec3::ZERO;
        let mut draw_at = Vec3::ZERO;
        if offset_mag(self.e_eye, self.e_at) > 0.0 {
            let prev_copy = self.prev_cam;
            self.game_step(rdram, &dl_cam, prev_copy.as_ref());
            let e = offset_mag(self.e_eye, self.e_at);
            if !e.is_finite()
                || e > SAFETY_CUT
                || (self.e_eye.max_abs() < EPS && self.e_at.max_abs() < EPS)
            {
                self.reset_offset();
            } else {
                draw_eye = self.e_eye;
                draw_at = self.e_at;
            }
        }

        self.shown_true = Some(dl_cam);
        self.prev_cam = Some(dl_cam);

        if offset_mag(draw_eye, draw_at) > 0.0
            && let Some(v_p) = look_at(dl_cam.eye.add(draw_eye), dl_cam.at.add(draw_at), dl_cam.up)
        {
            let corr = mat_mul(&v_p, &v_t_inv);
            let addrs = find_f3dex2_camera_matrices(rdram, data_ptr, &g_mtx);
            if !addrs.is_empty() {
                for mtx_phys in addrs {
                    if let Some(orig_mtx) = read_n64_mtx_f64(rdram, mtx_phys) {
                        undo.push((mtx_phys, rdram[mtx_phys..mtx_phys + 64].to_vec()));
                        let smoothed = mat_mul(&corr, &orig_mtx);
                        write_n64_mtx_f64(rdram, mtx_phys, &smoothed);
                    }
                }
                self.frames_smoothed += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_persp(fov_y_deg: f64, aspect: f64, near: f64, far: f64) -> M4 {
        let f = 1.0 / (fov_y_deg.to_radians() * 0.5).tan();
        [
            [f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, (near + far) / (near - far), -1.0],
            [0.0, 0.0, (2.0 * near * far) / (near - far), 0.0],
        ]
    }

    #[test]
    fn n64_fixed_point_mtx_roundtrip() {
        let mut rdram = vec![0u8; 256];
        let m: M4 = [
            [1.0, -0.25, 0.5, 0.0],
            [0.125, 2.75, -1.5, 0.0],
            [-0.0625, 0.0, 1.0, -1.0],
            [123.5, -456.25, 789.125, 1.0],
        ];
        write_n64_mtx_f64(&mut rdram, 64, &m);
        let decoded = read_n64_mtx_f64(&rdram, 64).unwrap();
        assert!(matrices_match_fixed(&decoded, &m));
    }

    #[test]
    fn f3dex2_camera_patch_and_undo_restores_exact_rdram() {
        let mut rom = vec![0u8; 0x100];
        rom[0x3B..0x3F].copy_from_slice(b"NALE");
        let mut smoother = CameraSmoother::from_rom(&rom).expect("detect SSB64 US/Remix");

        let mut rdram = vec![0u8; 0x20_0000];
        let write_u8_be = |ram: &mut [u8], addr: u32, v: u8| {
            let phys = (addr & 0x1FFF_FFFF) as usize;
            #[cfg(target_endian = "little")]
            let idx = phys ^ 3;
            #[cfg(target_endian = "big")]
            let idx = phys;
            ram[idx] = v;
        };
        let write_f32_be = |ram: &mut [u8], addr: u32, v: f32| {
            write_u32(ram, (addr & 0x1FFF_FFFC) as usize, v.to_bits());
        };

        let a = &ADDRS_US;
        write_u8_be(&mut rdram, a.scene_current, SCENE_VS_BATTLE);
        let battle_ptr = 0x8004_0000u32;
        write_u32(
            &mut rdram,
            (a.battle_state & 0x1FFF_FFFF) as usize,
            battle_ptr,
        );
        write_u8_be(&mut rdram, battle_ptr + GAME_STATUS_OFF, GAME_STATUS_GO);
        write_u32(
            &mut rdram,
            (a.camera_func & 0x1FFF_FFFF) as usize,
            a.func_default,
        );
        write_f32_be(&mut rdram, a.camera_target_dist, 4000.0);
        let gobj_ptr = 0x8004_1000u32;
        let cobj_ptr = 0x8004_2000u32;
        write_u32(&mut rdram, (a.camera_gobj & 0x1FFF_FFFF) as usize, gobj_ptr);
        write_u8_be(&mut rdram, gobj_ptr + GOBJ_KIND_OFF, 3);
        write_u32(
            &mut rdram,
            ((gobj_ptr + GOBJ_OBJ_OFF) & 0x1FFF_FFFF) as usize,
            cobj_ptr,
        );

        let setup_cam = |ram: &mut [u8], eye: Vec3, at: Vec3, mtx_phys: usize| -> M4 {
            write_f32_be(ram, cobj_ptr + COBJ_EYE_OFF, eye.x as f32);
            write_f32_be(ram, cobj_ptr + COBJ_EYE_OFF + 4, eye.y as f32);
            write_f32_be(ram, cobj_ptr + COBJ_EYE_OFF + 8, eye.z as f32);
            write_f32_be(ram, cobj_ptr + COBJ_AT_OFF, at.x as f32);
            write_f32_be(ram, cobj_ptr + COBJ_AT_OFF + 4, at.y as f32);
            write_f32_be(ram, cobj_ptr + COBJ_AT_OFF + 8, at.z as f32);
            write_f32_be(ram, cobj_ptr + COBJ_UP_OFF, 0.0);
            write_f32_be(ram, cobj_ptr + COBJ_UP_OFF + 4, 1.0);
            write_f32_be(ram, cobj_ptr + COBJ_UP_OFF + 8, 0.0);

            let v = look_at(
                eye,
                at,
                Vec3 {
                    x: 0.0,
                    y: 1.0,
                    z: 0.0,
                },
            )
            .unwrap();
            let p = make_persp(38.0, 4.0 / 3.0, 100.0, 30000.0);
            let m = mat_mul(&v, &p);
            for (i, row) in m.iter().enumerate() {
                for (j, &val) in row.iter().enumerate() {
                    write_f32_be(ram, a.camera_matrix + ((i * 4 + j) * 4) as u32, val as f32);
                }
            }
            write_n64_mtx_f64(ram, mtx_phys, &m);
            m
        };

        // Build a minimal F3DEX2 display list: G_MOVEWORD (seg 1 = 0x50000), G_MTX proj|load, G_ENDDL
        let dl_phys = 0x0006_0000usize;
        let mtx_phys = 0x0005_0100usize;
        write_u32(&mut rdram, dl_phys, 0xDB06_0004); // G_MOVEWORD G_MW_SEGMENT seg 1
        write_u32(&mut rdram, dl_phys + 4, 0x0005_0000);
        write_u32(&mut rdram, dl_phys + 8, 0xDA38_0006); // G_MTX PROJECTION|LOAD|NOPUSH (0x04|0x02)
        write_u32(&mut rdram, dl_phys + 12, 0x0100_0100); // seg 1 + 0x100 => 0x50100
        write_u32(&mut rdram, dl_phys + 16, 0xDF00_0000); // G_ENDDL
        write_u32(&mut rdram, dl_phys + 20, 0);

        // Frame 1 & 2 (shown, establishes last_cam_func & shown_true)
        let eye1 = Vec3 {
            x: 0.0,
            y: 500.0,
            z: 4000.0,
        };
        let at1 = Vec3 {
            x: 0.0,
            y: 200.0,
            z: 0.0,
        };
        setup_cam(&mut rdram, eye1, at1, mtx_phys);
        let mut undo = Vec::new();
        smoother.prepare_shown_gfx(&mut rdram, dl_phys as u32, &mut undo);
        smoother.prepare_shown_gfx(&mut rdram, dl_phys as u32, &mut undo);
        assert!(undo.is_empty());

        // Hidden rollback resimulation shifts camera by +300 units in X
        let eye2 = Vec3 {
            x: 300.0,
            y: 500.0,
            z: 4000.0,
        };
        let at2 = Vec3 {
            x: 300.0,
            y: 200.0,
            z: 0.0,
        };
        setup_cam(&mut rdram, eye2, at2, mtx_phys);
        smoother.note_hidden_gfx(&rdram);

        // Next shown frame: smoother should patch the 64-byte matrix AND record undo!
        let snapshot_before = rdram.clone();
        let orig_mtx = read_n64_mtx_f64(&rdram, mtx_phys).unwrap();
        smoother.prepare_shown_gfx(&mut rdram, dl_phys as u32, &mut undo);
        assert_eq!(smoother.rollbacks_smoothed, 1);
        assert_eq!(smoother.frames_smoothed, 1);
        assert_eq!(undo.len(), 1);
        assert_eq!(undo[0].0, mtx_phys);
        let patched_mtx = read_n64_mtx_f64(&rdram, mtx_phys).unwrap();
        assert!(!matrices_match_fixed(&patched_mtx, &orig_mtx));

        // Applying undo must restore RDRAM byte-for-byte!
        for (addr, orig) in undo.drain(..).rev() {
            rdram[addr..addr + orig.len()].copy_from_slice(&orig);
        }
        assert_eq!(rdram, snapshot_before);
    }
}
