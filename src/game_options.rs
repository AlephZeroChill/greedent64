//! In-memory RMG-K `GameOptions` (`format: 1`) ROM patch pack support.
//!
//! Loads bundled RMG-K-compatible JSON packs (such as Smash Remix 2.0.1) as well as
//! optional user packs from `<config_dir>/game_options/*.json` and `<data_dir>/game_options/*.json`,
//! matches them against big-endian `.z64` ROM bytes by MD5, generates deterministic
//! stage-list patches (presets and Crockford base32 share codes), validates every
//! `expect` byte slice atomically before mutating ROM memory, and computes RMG-K
//! FNV-1a patch hashes and `extraRam` requirements.

use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const BUNDLED_PACKS: &[(&str, &str)] = &[(
    "smash-remix-2.0.1.json",
    include_str!("../data/game_options/smash-remix-2.0.1.json"),
)];

const MAX_EXTRA_RAM: u32 = 0x10_0000;
const EXTRA_RAM_ALIGN: u32 = 0x1000;

const STAGE_MODE_HAZARDS_OFF: u8 = 1 << 0;
const STAGE_MODE_MOVEMENT_OFF: u8 = 1 << 1;

const CROCKFORD_ALPHABET: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
const CODE_VERSION: u32 = 0;
const VERSION_BITS: usize = 2;
const RANDOM_BITS: usize = 1;
const PAGE_COUNT_BITS: usize = 3;
const ROW_COUNT_BITS: usize = 2;
const ROW_BITS: usize = 5;
const STAGE_BITS: usize = 8;
const CRC_BITS: usize = 16;
const SHAPE_COLUMNS: usize = 6;
const ROW_SHAPES: usize = SHAPE_COLUMNS * (SHAPE_COLUMNS + 1) / 2;

const GRID_AREA_X: i32 = 30;
const GRID_AREA_Y: i32 = 20;
const GRID_AREA_W: i32 = 250;
const GRID_AREA_H: i32 = 94;

// ---------------------------------------------------------------------------
// Public API types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GameOptionsSelection {
    pub preset: Option<String>,
    pub options: Vec<String>,
    pub stage_list: Option<String>,
}

impl GameOptionsSelection {
    pub fn is_empty(&self) -> bool {
        self.preset.is_none() && self.options.is_empty() && self.stage_list.is_none()
    }

    /// Merge CLI/UI values with `GREEDENT64_GAME_PRESET`, `GREEDENT64_GAME_OPTIONS`,
    /// and `GREEDENT64_STAGE_LIST` environment variable fallbacks.
    pub fn resolve_with_env(mut self) -> Self {
        if self.preset.is_none() {
            self.preset = env_nonempty("GREEDENT64_GAME_PRESET");
        }
        if self.options.is_empty()
            && let Some(raw) = env_nonempty("GREEDENT64_GAME_OPTIONS")
        {
            self.options = raw
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
        }
        if self.stage_list.is_none() {
            self.stage_list = env_nonempty("GREEDENT64_STAGE_LIST");
        }
        self
    }
}

fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppliedOptionSummary {
    pub id: String,
    pub label: String,
    pub stage_list_code: Option<String>,
    pub fnv1a_hash: u64,
    pub patch_count: usize,
    pub extra_ram: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppliedGameOptions {
    pub pack_id: String,
    pub game: String,
    pub preset_id: Option<String>,
    pub preset_label: Option<String>,
    pub options: Vec<AppliedOptionSummary>,
    pub extra_ram: u32,
    pub requires_blank_save: bool,
    pub total_patches: usize,
    pub total_bytes_patched: usize,
}

impl AppliedGameOptions {
    pub fn summary_line(&self) -> String {
        let mut parts = Vec::new();
        if let Some(label) = &self.preset_label {
            parts.push(format!("preset={label}"));
        }
        let opt_ids: Vec<&str> = self.options.iter().map(|o| o.id.as_str()).collect();
        parts.push(format!("options=[{}]", opt_ids.join(", ")));
        if self.extra_ram > 0 {
            parts.push(format!("extraRam=0x{:X}", self.extra_ram));
        }
        if self.requires_blank_save {
            parts.push("blankSave=true".to_string());
        }
        format!(
            "{} ({}): {} ({} patches, {} bytes)",
            self.game,
            self.pack_id,
            parts.join(", "),
            self.total_patches,
            self.total_bytes_patched
        )
    }
}

#[derive(Clone, Debug)]
pub struct GameOptionsPack {
    pub id: String,
    pub game: String,
    pub rom_md5: Vec<String>,
    pub groups: Vec<OptionGroup>,
    pub presets: Vec<GamePreset>,
    pub options: Vec<GameOption>,
    pub is_custom: bool,
}

#[derive(Clone, Debug)]
pub struct OptionGroup {
    pub id: String,
    pub label: String,
}

#[derive(Clone, Debug)]
pub struct PresetWithPlayers {
    pub min_players: usize,
    pub options: Vec<String>,
    pub description: Option<String>,
}

#[derive(Clone, Debug)]
pub struct GamePreset {
    pub id: String,
    pub label: String,
    pub description: String,
    pub options: Vec<String>,
    pub stage_lists: BTreeMap<String, String>,
    pub with_players: Vec<PresetWithPlayers>,
    pub aliases: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct OptionAlias {
    pub id: String,
    pub stage_list: Option<String>,
    pub with: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RomPatch {
    pub offset: u32,
    pub expect: Vec<u8>,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct GameOption {
    pub id: String,
    pub label: String,
    pub description: String,
    pub group: Option<String>,
    pub requires: Vec<String>,
    pub conflicts: Vec<String>,
    pub aliases: Vec<OptionAlias>,
    pub hidden: bool,
    pub retired: bool,
    pub replaced_by: Option<String>,
    pub blank_save: bool,
    pub extra_ram: u32,
    pub patches: Vec<RomPatch>,
    pub stage_list: Option<StageListDef>,
}

#[derive(Clone, Debug)]
pub struct StageListStage {
    pub id: u8,
    pub name: String,
    pub hazards: bool,
    pub movement: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageListRow {
    pub start: u8,
    pub length: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageListEntry {
    pub stage: u8,
    pub mode: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageList {
    pub random: bool,
    pub pages: Vec<Vec<StageListRow>>,
    pub stages: Vec<StageListEntry>,
}

#[derive(Clone, Debug)]
pub struct StageListPreset {
    pub id: String,
    pub label: String,
    pub description: String,
    pub list: StageList,
}

#[derive(Clone, Debug)]
pub struct StageListDef {
    pub code_prefix: String,
    pub code_salt: String,
    pub max_stages: usize,
    pub max_pages: usize,
    pub page_cells: usize,
    pub columns: usize,
    pub rows: usize,
    pub random_stage: u8,
    pub blank_cell: u8,
    pub table_offset: u32,
    pub table_expect: Vec<u8>,
    pub pages_offset: u32,
    pub pages_expect: Vec<u8>,
    pub modes_offset: u32,
    pub modes_expect: Vec<u8>,
    pub grid_offset: u32,
    pub grid_expect: Vec<u8>,
    pub shifts_offset: u32,
    pub shifts_expect: Vec<u8>,
    pub stages: Vec<StageListStage>,
    pub presets: Vec<StageListPreset>,
}

// ---------------------------------------------------------------------------
// Serde raw JSON structures
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(untagged)]
enum HexOrU32 {
    Num(u64),
    Str(String),
}

impl HexOrU32 {
    fn parse_u32(&self) -> Result<u32, String> {
        match self {
            HexOrU32::Num(n) => {
                u32::try_from(*n).map_err(|_| format!("integer out of u32 range: {n}"))
            }
            HexOrU32::Str(s) => parse_hex_or_dec_u32(s),
        }
    }

    fn parse_u8(&self) -> Result<u8, String> {
        let v = self.parse_u32()?;
        u8::try_from(v).map_err(|_| format!("integer out of u8 range: {v}"))
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawPack {
    format: u32,
    id: String,
    game: String,
    rom_md5: Vec<String>,
    #[serde(default)]
    groups: Vec<RawGroup>,
    #[serde(default)]
    presets: Vec<RawPreset>,
    #[serde(default)]
    options: Vec<RawOption>,
}

#[derive(Deserialize)]
struct RawGroup {
    id: String,
    label: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawWithPlayers {
    min_players: usize,
    #[serde(default)]
    options: Vec<String>,
    #[serde(default)]
    description: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawPreset {
    id: String,
    label: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    options: Vec<String>,
    #[serde(default)]
    stage_lists: BTreeMap<String, String>,
    #[serde(default)]
    with_players: Vec<RawWithPlayers>,
    #[serde(default)]
    aliases: Vec<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawOptionAlias {
    Simple(String),
    Detailed {
        id: String,
        #[serde(default, rename = "stageList")]
        stage_list: Option<String>,
        #[serde(default)]
        with: Vec<String>,
    },
}

#[derive(Deserialize)]
struct RawPatch {
    offset: HexOrU32,
    expect: String,
    bytes: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawOption {
    id: String,
    label: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    group: Option<String>,
    #[serde(default)]
    requires: Vec<String>,
    #[serde(default)]
    conflicts: Vec<String>,
    #[serde(default)]
    aliases: Vec<RawOptionAlias>,
    #[serde(default)]
    hidden: bool,
    #[serde(default)]
    retired: bool,
    #[serde(default)]
    replaced_by: Option<String>,
    #[serde(default)]
    save_data: Option<String>,
    #[serde(default)]
    extra_ram: Option<HexOrU32>,
    #[serde(default)]
    patches: Vec<RawPatch>,
    #[serde(default)]
    stage_list: Option<RawStageList>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawStageListTable {
    offset: HexOrU32,
    expect: String,
    page_cells: usize,
    columns: usize,
    rows: usize,
    random: HexOrU32,
    blank: HexOrU32,
}

#[derive(Deserialize)]
struct RawStageListRange {
    offset: HexOrU32,
    expect: String,
}

#[derive(Deserialize)]
struct RawStageListStage {
    id: HexOrU32,
    name: String,
    #[serde(default)]
    hazards: bool,
    #[serde(default)]
    movement: bool,
}

#[derive(Deserialize)]
struct RawStageListPreset {
    id: String,
    label: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    random: bool,
    pages: Vec<Vec<[u8; 2]>>,
    stages: Vec<(HexOrU32, u8)>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawStageList {
    code_prefix: String,
    code_salt: String,
    max_stages: usize,
    table: RawStageListTable,
    pages: RawStageListRange,
    modes: RawStageListRange,
    grid: RawStageListRange,
    shifts: RawStageListRange,
    #[serde(default)]
    presets: Vec<RawStageListPreset>,
    #[serde(default)]
    stages: Vec<RawStageListStage>,
}

// ---------------------------------------------------------------------------
// Parsing & pack discovery
// ---------------------------------------------------------------------------

fn parse_hex_or_dec_u32(s: &str) -> Result<u32, String> {
    let trimmed = s.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u32::from_str_radix(hex, 16).map_err(|_| format!("invalid hex integer '{s}'"))
    } else {
        trimmed
            .parse::<u32>()
            .map_err(|_| format!("invalid integer '{s}'"))
    }
}

fn decode_hex_bytes(s: &str) -> Result<Vec<u8>, String> {
    let s = s.trim();
    if !s.len().is_multiple_of(2) {
        return Err(format!("odd-length hex string ({} chars)", s.len()));
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    for pair in bytes.as_chunks::<2>().0 {
        let hi = hex_nibble(pair[0]).ok_or_else(|| format!("invalid hex byte in '{s}'"))?;
        let lo = hex_nibble(pair[1]).ok_or_else(|| format!("invalid hex byte in '{s}'"))?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub fn parse_pack_json(json: &str, is_custom: bool) -> Result<GameOptionsPack, String> {
    let raw: RawPack =
        serde_json::from_str(json).map_err(|e| format!("invalid GameOptions JSON: {e}"))?;
    if raw.format != 1 {
        return Err(format!(
            "unsupported GameOptions pack format {} in '{}'",
            raw.format, raw.id
        ));
    }

    let rom_md5 = raw
        .rom_md5
        .into_iter()
        .map(|m| m.trim().to_ascii_uppercase())
        .collect::<Vec<_>>();

    let groups = raw
        .groups
        .into_iter()
        .map(|g| OptionGroup {
            id: g.id,
            label: g.label,
        })
        .collect();

    let presets = raw
        .presets
        .into_iter()
        .map(|p| {
            let mut with_players = p
                .with_players
                .into_iter()
                .map(|w| PresetWithPlayers {
                    min_players: w.min_players,
                    options: w.options,
                    description: w.description,
                })
                .collect::<Vec<_>>();
            with_players.sort_by_key(|w| w.min_players);
            GamePreset {
                id: p.id,
                label: p.label,
                description: p.description,
                options: p.options,
                stage_lists: p.stage_lists,
                with_players,
                aliases: p.aliases,
            }
        })
        .collect();

    let mut options = Vec::with_capacity(raw.options.len());
    for o in raw.options {
        let extra_ram = match o.extra_ram {
            Some(v) => {
                let n = v.parse_u32()?;
                if n > MAX_EXTRA_RAM || !n.is_multiple_of(EXTRA_RAM_ALIGN) {
                    return Err(format!(
                        "option '{}' has invalid extraRam 0x{:X} (must be multiple of 0x1000 <= 0x100000)",
                        o.id, n
                    ));
                }
                n
            }
            None => 0,
        };

        let mut patches = Vec::with_capacity(o.patches.len());
        for p in o.patches {
            let offset = p.offset.parse_u32()?;
            let expect = decode_hex_bytes(&p.expect)?;
            let bytes = decode_hex_bytes(&p.bytes)?;
            if expect.len() != bytes.len() {
                return Err(format!(
                    "option '{}' patch at 0x{:X} has mismatched expect/bytes length ({} != {})",
                    o.id,
                    offset,
                    expect.len(),
                    bytes.len()
                ));
            }
            patches.push(RomPatch {
                offset,
                expect,
                bytes,
            });
        }

        let aliases = o
            .aliases
            .into_iter()
            .map(|a| match a {
                RawOptionAlias::Simple(id) => OptionAlias {
                    id,
                    stage_list: None,
                    with: Vec::new(),
                },
                RawOptionAlias::Detailed {
                    id,
                    stage_list,
                    with,
                } => OptionAlias {
                    id,
                    stage_list,
                    with,
                },
            })
            .collect();

        let stage_list = match o.stage_list {
            Some(sl) => Some(parse_stage_list_def(sl)?),
            None => None,
        };

        options.push(GameOption {
            id: o.id,
            label: o.label,
            description: o.description,
            group: o.group,
            requires: o.requires,
            conflicts: o.conflicts,
            aliases,
            hidden: o.hidden,
            retired: o.retired,
            replaced_by: o.replaced_by,
            blank_save: o.save_data.as_deref() == Some("blank"),
            extra_ram,
            patches,
            stage_list,
        });
    }

    // Symmetrize conflicts just like RMG-K's GameOptions loader.
    let mut symmetric: Vec<(usize, String)> = Vec::new();
    for opt in &options {
        for conflict_id in &opt.conflicts {
            if let Some(idx) = options.iter().position(|other| other.id == *conflict_id)
                && !options[idx].conflicts.contains(&opt.id)
            {
                symmetric.push((idx, opt.id.clone()));
            }
        }
    }
    for (idx, id) in symmetric {
        if !options[idx].conflicts.contains(&id) {
            options[idx].conflicts.push(id);
        }
    }

    Ok(GameOptionsPack {
        id: raw.id,
        game: raw.game,
        rom_md5,
        groups,
        presets,
        options,
        is_custom,
    })
}

fn parse_stage_list_def(raw: RawStageList) -> Result<StageListDef, String> {
    let table_offset = raw.table.offset.parse_u32()?;
    let table_expect = decode_hex_bytes(&raw.table.expect)?;
    if raw.table.page_cells == 0 || !table_expect.len().is_multiple_of(raw.table.page_cells) {
        return Err("stageList.table expect length must be a multiple of pageCells".to_string());
    }
    let max_pages = table_expect.len() / raw.table.page_cells;
    let pages_offset = raw.pages.offset.parse_u32()?;
    let pages_expect = decode_hex_bytes(&raw.pages.expect)?;
    let modes_offset = raw.modes.offset.parse_u32()?;
    let modes_expect = decode_hex_bytes(&raw.modes.expect)?;
    let grid_offset = raw.grid.offset.parse_u32()?;
    let grid_expect = decode_hex_bytes(&raw.grid.expect)?;
    let shifts_offset = raw.shifts.offset.parse_u32()?;
    let shifts_expect = decode_hex_bytes(&raw.shifts.expect)?;

    let mut stages = Vec::with_capacity(raw.stages.len());
    for s in raw.stages {
        stages.push(StageListStage {
            id: s.id.parse_u8()?,
            name: s.name,
            hazards: s.hazards,
            movement: s.movement,
        });
    }

    let mut presets = Vec::with_capacity(raw.presets.len());
    for p in raw.presets {
        let mut pages = Vec::with_capacity(p.pages.len());
        for page in p.pages {
            let mut rows = Vec::with_capacity(page.len());
            for [start, length] in page {
                rows.push(StageListRow { start, length });
            }
            pages.push(rows);
        }
        let mut entries = Vec::with_capacity(p.stages.len());
        for (stage_id, mode) in p.stages {
            entries.push(StageListEntry {
                stage: stage_id.parse_u8()?,
                mode,
            });
        }
        presets.push(StageListPreset {
            id: p.id,
            label: p.label,
            description: p.description,
            list: StageList {
                random: p.random,
                pages,
                stages: entries,
            },
        });
    }

    Ok(StageListDef {
        code_prefix: raw.code_prefix,
        code_salt: raw.code_salt,
        max_stages: raw.max_stages,
        max_pages,
        page_cells: raw.table.page_cells,
        columns: raw.table.columns,
        rows: raw.table.rows,
        random_stage: raw.table.random.parse_u8()?,
        blank_cell: raw.table.blank.parse_u8()?,
        table_offset,
        table_expect,
        pages_offset,
        pages_expect,
        modes_offset,
        modes_expect,
        grid_offset,
        grid_expect,
        shifts_offset,
        shifts_expect,
        stages,
        presets,
    })
}

/// Load bundled packs plus optional custom packs from `<config_dir>/game_options` and `<data_dir>/game_options`.
pub fn load_all_packs() -> Vec<GameOptionsPack> {
    let mut packs = Vec::new();
    let mut bundled_ids = BTreeSet::new();

    for (name, json) in BUNDLED_PACKS {
        match parse_pack_json(json, false) {
            Ok(pack) => {
                bundled_ids.insert(pack.id.clone());
                packs.push(pack);
            }
            Err(e) => {
                eprintln!("[game-options] failed to parse bundled pack '{name}': {e}");
            }
        }
    }

    let dirs = crate::ui::get_dirs();
    let search_dirs = [
        dirs.config_dir.join("game_options"),
        dirs.data_dir.join("game_options"),
    ];
    let mut seen_ids = bundled_ids;

    for dir in &search_dirs {
        load_packs_from_dir(dir, &mut seen_ids, &mut packs);
    }

    packs
}

fn load_packs_from_dir(
    dir: &Path,
    seen_ids: &mut BTreeSet<String>,
    out: &mut Vec<GameOptionsPack>,
) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<_> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        })
        .collect();
    paths.sort();

    for path in paths {
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        match parse_pack_json(&text, true) {
            Ok(pack) => {
                if seen_ids.contains(&pack.id) {
                    eprintln!(
                        "[game-options] skipping custom pack '{}' at {} (id already loaded)",
                        pack.id,
                        path.display()
                    );
                    continue;
                }
                seen_ids.insert(pack.id.clone());
                out.push(pack);
            }
            Err(e) => {
                eprintln!(
                    "[game-options] ignoring invalid pack {}: {e}",
                    path.display()
                );
            }
        }
    }
}

/// Find the first loaded GameOptions pack matching `rom_contents` (big-endian `.z64`) by MD5.
pub fn find_pack_for_rom(rom_contents: &[u8]) -> Option<GameOptionsPack> {
    let md5 = md5_hex_upper(rom_contents);
    load_all_packs()
        .into_iter()
        .find(|p| p.rom_md5.iter().any(|m| m == &md5))
}

impl GameOptionsPack {
    pub fn find_preset(&self, id_or_alias: &str) -> Option<&GamePreset> {
        let needle = id_or_alias.trim();
        self.presets.iter().find(|p| {
            p.id.eq_ignore_ascii_case(needle)
                || p.aliases.iter().any(|a| a.eq_ignore_ascii_case(needle))
        })
    }

    pub fn find_option(&self, id: &str) -> Option<&GameOption> {
        let needle = id.trim();
        self.options
            .iter()
            .find(|o| o.id.eq_ignore_ascii_case(needle))
    }

    fn resolve_option_token(
        &self,
        token: &str,
    ) -> Option<(&GameOption, Option<String>, Vec<String>)> {
        let needle = token.trim();
        if let Some(opt) = self
            .options
            .iter()
            .find(|o| o.id.eq_ignore_ascii_case(needle))
        {
            if opt.retired
                && let Some(rep_id) = &opt.replaced_by
                && let Some(rep) = self.find_option(rep_id)
            {
                return Some((rep, None, Vec::new()));
            }
            return Some((opt, None, Vec::new()));
        }
        for opt in &self.options {
            for alias in &opt.aliases {
                if alias.id.eq_ignore_ascii_case(needle) {
                    return Some((opt, alias.stage_list.clone(), alias.with.clone()));
                }
            }
        }
        None
    }

    /// Format a human-readable list of presets and options for CLI `--list-game-options`.
    pub fn format_listing(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("GameOptions pack: {} ({})\n", self.game, self.id));
        out.push_str(&format!("ROM MD5: {}\n\n", self.rom_md5.join(", ")));

        if !self.presets.is_empty() {
            out.push_str("Presets (--game-preset <id>):\n");
            for p in &self.presets {
                out.push_str(&format!("  {:<22} {} — {}\n", p.id, p.label, p.description));
            }
            out.push('\n');
        }

        out.push_str("Options (--game-option <id>):\n");
        for o in &self.options {
            if o.retired {
                continue;
            }
            let mut tags = Vec::new();
            if o.hidden {
                tags.push("hidden".to_string());
            }
            if o.extra_ram > 0 {
                tags.push(format!("extraRam=0x{:X}", o.extra_ram));
            }
            if o.blank_save {
                tags.push("blankSave".to_string());
            }
            if o.stage_list.is_some() {
                tags.push("stageList".to_string());
            }
            let tag_str = if tags.is_empty() {
                String::new()
            } else {
                format!(" [{}]", tags.join(", "))
            };
            out.push_str(&format!("  {:<22} {}{}\n", o.id, o.label, tag_str));
            if let Some(sl) = &o.stage_list
                && !sl.presets.is_empty()
            {
                let preset_ids: Vec<&str> = sl.presets.iter().map(|sp| sp.id.as_str()).collect();
                out.push_str(&format!(
                    "                         stage lists (--stage-list): {} (or RMG-K share code)\n",
                    preset_ids.join(", ")
                ));
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// StageList normalization, Crockford base32 share codes, and patch generation
// (Bit-identical to RMG-K's Source/RMG-Core/StageList.cpp)
// ---------------------------------------------------------------------------

impl StageListDef {
    pub fn stage(&self, id: u8) -> Option<&StageListStage> {
        self.stages.iter().find(|s| s.id == id)
    }

    pub fn preset(&self, id: &str) -> Option<&StageListPreset> {
        self.presets
            .iter()
            .find(|p| p.id.eq_ignore_ascii_case(id.trim()))
    }

    fn row_cells(list: &StageList, page_idx: usize, row_idx: usize) -> usize {
        let row = list.pages[page_idx][row_idx];
        let extra = usize::from(list.random && row_idx + 1 == list.pages[page_idx].len());
        row.length as usize + extra
    }

    fn shift_to_column0(list: &mut StageList) {
        let mut first: Option<u8> = None;
        for page in &list.pages {
            for row in page {
                first = Some(match first {
                    Some(cur) => cur.min(row.start),
                    None => row.start,
                });
            }
        }
        let Some(first) = first else {
            return;
        };
        if first == 0 {
            return;
        }
        for page in &mut list.pages {
            for row in page {
                row.start -= first;
            }
        }
    }

    fn rows_touch(list: &StageList) -> bool {
        for p in 0..list.pages.len() {
            for r in 1..list.pages[p].len() {
                let above = list.pages[p][r - 1];
                let row = list.pages[p][r];
                let above_end = above.start as usize + Self::row_cells(list, p, r - 1);
                let row_end = row.start as usize + Self::row_cells(list, p, r);
                if (row.start as usize) >= above_end || (above.start as usize) >= row_end {
                    return false;
                }
            }
        }
        true
    }

    pub fn normalize(&self, list: &mut StageList) -> Result<(), String> {
        if list.stages.is_empty() {
            return Err("stage list is empty".to_string());
        }
        if list.stages.len() > self.max_stages {
            return Err(format!(
                "stage list has {} stages (max {})",
                list.stages.len(),
                self.max_stages
            ));
        }

        let mut seen = BTreeSet::new();
        for entry in &mut list.stages {
            let Some(stage) = self.stage(entry.stage) else {
                return Err(format!("unknown stage id 0x{:02X}", entry.stage));
            };
            if !seen.insert(entry.stage) {
                return Err(format!("duplicate stage id 0x{:02X}", entry.stage));
            }
            let mask = (if stage.hazards {
                STAGE_MODE_HAZARDS_OFF
            } else {
                0
            }) | (if stage.movement {
                STAGE_MODE_MOVEMENT_OFF
            } else {
                0
            });
            entry.mode &= mask;
        }

        if list.pages.is_empty() || list.pages.len() > self.max_pages {
            return Err("stage list has invalid page count".to_string());
        }
        let mut total_stages = 0usize;
        for page in &list.pages {
            if page.is_empty() || page.len() > self.rows {
                return Err("stage list has invalid row count".to_string());
            }
            for row in page {
                if row.length == 0 {
                    return Err("stage list has empty row".to_string());
                }
                total_stages += row.length as usize;
            }
        }
        if total_stages != list.stages.len() || !Self::rows_touch(list) {
            return Err("stage list layout rows are inconsistent or disconnected".to_string());
        }

        Self::shift_to_column0(list);
        for p in 0..list.pages.len() {
            for r in 0..list.pages[p].len() {
                if list.pages[p][r].start as usize + Self::row_cells(list, p, r) > self.columns {
                    return Err("stage list row exceeds grid column limit".to_string());
                }
            }
        }
        Ok(())
    }

    pub fn grid_size(list: &StageList) -> (usize, usize) {
        let mut columns = 0usize;
        let mut rows = 0usize;
        for p in 0..list.pages.len() {
            rows = rows.max(list.pages[p].len());
            for r in 0..list.pages[p].len() {
                columns =
                    columns.max(list.pages[p][r].start as usize + Self::row_cells(list, p, r));
            }
        }
        (columns, rows)
    }

    fn page_shift(list: &StageList, page_idx: usize) -> (i32, i32) {
        if page_idx >= list.pages.len() || list.pages[page_idx].is_empty() {
            return (0, 0);
        }
        let (columns, rows) = Self::grid_size(list);
        let mut left = columns as i32;
        let mut right = 0i32;
        for r in 0..list.pages[page_idx].len() {
            let start = list.pages[page_idx][r].start as i32;
            let end = start + Self::row_cells(list, page_idx, r) as i32;
            left = left.min(start);
            right = right.max(end);
        }
        let half_columns = (columns as i32 - right) - left;
        let half_rows = rows as i32 - list.pages[page_idx].len() as i32;
        (half_columns, half_rows)
    }

    pub fn encode_code(&self, mut list: StageList) -> Result<String, String> {
        self.normalize(&mut list)?;
        if list.pages.len() > (1usize << PAGE_COUNT_BITS) || self.columns > SHAPE_COLUMNS {
            return Err("stage list dimensions exceed share code limits".to_string());
        }

        let mut bits = Vec::new();
        append_bits(&mut bits, CODE_VERSION, VERSION_BITS);
        append_bits(&mut bits, u32::from(list.random), RANDOM_BITS);
        append_bits(&mut bits, (list.pages.len() - 1) as u32, PAGE_COUNT_BITS);
        for page in &list.pages {
            if page.len() > (1usize << ROW_COUNT_BITS) {
                return Err("page row count exceeds share code limits".to_string());
            }
            append_bits(&mut bits, (page.len() - 1) as u32, ROW_COUNT_BITS);
            for row in page {
                append_bits(&mut bits, row_shape(*row), ROW_BITS);
            }
        }
        for entry in &list.stages {
            let stage = self
                .stage(entry.stage)
                .ok_or_else(|| format!("unknown stage id 0x{:02X}", entry.stage))?;
            append_bits(&mut bits, entry.stage as u32, STAGE_BITS);
            if stage.hazards {
                append_bits(
                    &mut bits,
                    u32::from((entry.mode & STAGE_MODE_HAZARDS_OFF) != 0),
                    1,
                );
            }
            if stage.movement {
                append_bits(
                    &mut bits,
                    u32::from((entry.mode & STAGE_MODE_MOVEMENT_OFF) != 0),
                    1,
                );
            }
        }

        let crc = stage_code_crc(&self.code_salt, &bits);
        append_bits(&mut bits, crc as u32, CRC_BITS);
        while !bits.len().is_multiple_of(5) {
            bits.push(0);
        }

        let mut out = String::with_capacity(bits.len() / 5);
        for chunk in bits.as_chunks::<5>().0 {
            let val = ((chunk[0] as usize) << 4)
                | ((chunk[1] as usize) << 3)
                | ((chunk[2] as usize) << 2)
                | ((chunk[3] as usize) << 1)
                | (chunk[4] as usize);
            out.push(CROCKFORD_ALPHABET[val] as char);
        }
        Ok(out)
    }

    pub fn decode_code(&self, code: &str) -> Result<StageList, String> {
        let mut text = String::new();
        for ch in code.chars() {
            if matches!(ch, ' ' | '-' | '\t' | '\r' | '\n') {
                continue;
            }
            text.push(ch.to_ascii_uppercase());
        }
        let prefix = self.code_prefix.to_ascii_uppercase();
        if !prefix.is_empty() && text.starts_with(&prefix) {
            text.drain(..prefix.len());
        }

        let mut bits = Vec::with_capacity(text.len() * 5);
        for mut ch in text.chars() {
            if ch == 'O' {
                ch = '0';
            } else if ch == 'I' || ch == 'L' {
                ch = '1';
            }
            let Some(val) = CROCKFORD_ALPHABET.iter().position(|&b| b as char == ch) else {
                return Err(format!("invalid character '{ch}' in stage list code"));
            };
            append_bits(&mut bits, val as u32, 5);
        }

        let min_bits = VERSION_BITS
            + RANDOM_BITS
            + PAGE_COUNT_BITS
            + ROW_COUNT_BITS
            + ROW_BITS
            + STAGE_BITS
            + CRC_BITS;
        if bits.len() < min_bits {
            return Err("stage list code is too short".to_string());
        }
        if read_bits(&bits, 0, VERSION_BITS) != CODE_VERSION {
            return Err("stage list code was created by a newer format version".to_string());
        }

        let mut pos = VERSION_BITS;
        let take = |pos: &mut usize, count: usize| -> Result<u32, String> {
            if bits.len() < *pos + count + CRC_BITS {
                return Err("truncated stage list code".to_string());
            }
            let v = read_bits(&bits, *pos, count);
            *pos += count;
            Ok(v)
        };

        let random = take(&mut pos, RANDOM_BITS)? != 0;
        let page_count = take(&mut pos, PAGE_COUNT_BITS)? as usize + 1;
        if page_count > self.max_pages {
            return Err("invalid page count in stage list code".to_string());
        }

        let mut pages = Vec::with_capacity(page_count);
        let mut stage_count = 0usize;
        for _ in 0..page_count {
            let row_count = take(&mut pos, ROW_COUNT_BITS)? as usize + 1;
            if row_count > self.rows {
                return Err("invalid row count in stage list code".to_string());
            }
            let mut rows = Vec::with_capacity(row_count);
            for _ in 0..row_count {
                let shape = take(&mut pos, ROW_BITS)? as usize;
                if shape >= ROW_SHAPES {
                    return Err("invalid row shape in stage list code".to_string());
                }
                let row = row_of_shape(shape);
                stage_count += row.length as usize;
                rows.push(row);
            }
            pages.push(rows);
        }

        if stage_count > self.max_stages {
            return Err("too many stages in stage list code".to_string());
        }

        let mut stages = Vec::with_capacity(stage_count);
        for _ in 0..stage_count {
            let id = take(&mut pos, STAGE_BITS)? as u8;
            let stage = self
                .stage(id)
                .ok_or_else(|| format!("unknown stage 0x{id:02X} in stage list code"))?;
            let mut mode = 0u8;
            if stage.hazards && take(&mut pos, 1)? != 0 {
                mode |= STAGE_MODE_HAZARDS_OFF;
            }
            if stage.movement && take(&mut pos, 1)? != 0 {
                mode |= STAGE_MODE_MOVEMENT_OFF;
            }
            stages.push(StageListEntry { stage: id, mode });
        }

        let padded = (pos + CRC_BITS).div_ceil(5) * 5;
        if bits.len() != padded || bits[pos + CRC_BITS..].iter().any(|&b| b != 0) {
            return Err("stage list code has invalid trailing padding".to_string());
        }
        let expected_crc = read_bits(&bits, pos, CRC_BITS) as u16;
        let actual_crc = stage_code_crc(&self.code_salt, &bits[..pos]);
        if expected_crc != actual_crc {
            return Err("stage list code checksum mismatch".to_string());
        }

        let mut list = StageList {
            random,
            pages: pages.clone(),
            stages,
        };
        self.normalize(&mut list)?;
        if list.pages != pages {
            return Err("stage list code is not canonical (leftmost column must be 0)".to_string());
        }
        Ok(list)
    }

    /// Resolve either a stage-list preset id (e.g. `competitive`, `dream-land`)
    /// or a Crockford base32 share code (e.g. `STG-40C3-3FMG-PTR3-0` / `40C33FMGPTR30`).
    pub fn resolve_list(&self, spec: &str) -> Result<(StageList, String), String> {
        if let Some(preset) = self.preset(spec) {
            let mut list = preset.list.clone();
            self.normalize(&mut list)?;
            let code = self.encode_code(list.clone())?;
            return Ok((list, code));
        }
        let list = self.decode_code(spec)?;
        let code = self.encode_code(list.clone())?;
        Ok((list, code))
    }

    pub fn build_patches(&self, list: &StageList) -> Vec<RomPatch> {
        let (columns, rows) = Self::grid_size(list);

        // 1. table
        let mut table_bytes = vec![self.blank_cell; self.table_expect.len()];
        let mut next = 0usize;
        for (p, page) in list.pages.iter().enumerate() {
            for (r, row) in page.iter().enumerate() {
                let first = p * self.page_cells + r * columns + row.start as usize;
                for k in 0..row.length as usize {
                    if next < list.stages.len() && first + k < table_bytes.len() {
                        table_bytes[first + k] = list.stages[next].stage;
                        next += 1;
                    }
                }
                if list.random && r + 1 == page.len() {
                    let at = first + row.length as usize;
                    if at < table_bytes.len() {
                        table_bytes[at] = self.random_stage;
                    }
                }
            }
        }

        // 2. pages (big-endian page count)
        let mut pages_bytes = vec![0u8; self.pages_expect.len()];
        let mut count = list.pages.len() as u32;
        for b in pages_bytes.iter_mut().rev() {
            *b = (count & 0xFF) as u8;
            count >>= 8;
        }

        // 3. modes (keep unpatched byte for stages not in list)
        let mut modes_bytes = self.modes_expect.clone();
        for entry in &list.stages {
            if (entry.stage as usize) < modes_bytes.len() {
                modes_bytes[entry.stage as usize] = entry.mode;
            }
        }

        // 4. grid block (60 bytes)
        let grid_bytes = build_grid_block(columns as i32, rows as i32);

        // 5. page shift table (8 bytes per page)
        let shifts_bytes = build_shift_table(list, self.shifts_expect.len() / 8);

        vec![
            RomPatch {
                offset: self.table_offset,
                expect: self.table_expect.clone(),
                bytes: table_bytes,
            },
            RomPatch {
                offset: self.pages_offset,
                expect: self.pages_expect.clone(),
                bytes: pages_bytes,
            },
            RomPatch {
                offset: self.modes_offset,
                expect: self.modes_expect.clone(),
                bytes: modes_bytes,
            },
            RomPatch {
                offset: self.grid_offset,
                expect: self.grid_expect.clone(),
                bytes: grid_bytes,
            },
            RomPatch {
                offset: self.shifts_offset,
                expect: self.shifts_expect.clone(),
                bytes: shifts_bytes,
            },
        ]
    }
}

fn row_shape(row: StageListRow) -> u32 {
    let mut index = 0usize;
    for start in 0..row.start as usize {
        index += SHAPE_COLUMNS - start;
    }
    (index + row.length as usize - 1) as u32
}

fn row_of_shape(mut index: usize) -> StageListRow {
    let mut start = 0usize;
    while index >= SHAPE_COLUMNS - start {
        index -= SHAPE_COLUMNS - start;
        start += 1;
    }
    StageListRow {
        start: start as u8,
        length: (index + 1) as u8,
    }
}

fn append_bits(bits: &mut Vec<u8>, value: u32, count: usize) {
    for i in (0..count).rev() {
        bits.push(((value >> i) & 1) as u8);
    }
}

fn read_bits(bits: &[u8], at: usize, count: usize) -> u32 {
    let mut value = 0u32;
    for i in 0..count {
        value = (value << 1) | (bits[at + i] as u32);
    }
    value
}

fn stage_code_crc(salt: &str, bits: &[u8]) -> u16 {
    let mut crc: u32 = 0xFFFF;
    let mut feed = |byte: u8| {
        crc ^= (byte as u32) << 8;
        for _ in 0..8 {
            crc = if (crc & 0x8000) != 0 {
                ((crc << 1) ^ 0x1021) & 0xFFFF
            } else {
                (crc << 1) & 0xFFFF
            };
        }
    };
    for &b in salt.as_bytes() {
        feed(b);
    }
    for i in (0..bits.len()).step_by(8) {
        let mut byte = 0u8;
        for k in 0..8 {
            let bit = if i + k < bits.len() { bits[i + k] } else { 0 };
            byte = (byte << 1) | bit;
        }
        feed(byte);
    }
    crc as u16
}

fn grid_icons(columns: i32, rows: i32) -> (i32, i32) {
    const CAPS: [i32; 3] = [80, 48, 40];
    let columns = columns.clamp(1, 6);
    let rows = rows.clamp(1, 3);
    let mut w = CAPS[(rows - 1) as usize];
    let mut gap = 0;
    while w > 4 {
        gap = (w as f64 / 20.0).round() as i32;
        let gw = columns * w + (columns - 1) * gap;
        let gh = rows * (w * 3 / 4) + (rows - 1) * gap;
        if gw <= GRID_AREA_W && gh <= GRID_AREA_H {
            break;
        }
        w -= 4;
    }
    (w, gap)
}

fn put_be_f32(out: &mut Vec<u8>, v: f64) {
    let f = v as f32;
    out.extend_from_slice(&f.to_bits().to_be_bytes());
}

fn build_grid_block(columns: i32, rows: i32) -> Vec<u8> {
    const ICON_W: i32 = 40;
    let columns = columns.clamp(1, 6);
    let rows = rows.clamp(1, 3);
    let (w, gap) = grid_icons(columns, rows);
    let gw = columns * w + (columns - 1) * gap;
    let gh = rows * (w * 3 / 4) + (rows - 1) * gap;
    let x0 = GRID_AREA_X + (GRID_AREA_W - gw) / 4 * 2;
    let y0 = GRID_AREA_Y + (GRID_AREA_H - gh) / 4 * 2;

    let mut block = Vec::with_capacity(60);
    block.push(columns as u8);
    block.push(rows as u8);
    block.push((columns * rows) as u8);
    block.push(0);
    let flags: u32 = if w == ICON_W {
        0x0220_0000
    } else {
        0x0200_0000
    };
    block.extend_from_slice(&flags.to_be_bytes());
    put_be_f32(&mut block, w as f64 / ICON_W as f64);
    put_be_f32(&mut block, (w as f64 + 3.2) / 51.2);
    put_be_f32(&mut block, -(w / 8 + 1) as f64);
    put_be_f32(&mut block, -(w / 8 + 1) as f64);
    for c in 0..6 {
        put_be_f32(&mut block, (x0 + c * (w + gap)) as f64);
    }
    for r in 0..3 {
        put_be_f32(&mut block, (y0 + r * (w * 3 / 4 + gap)) as f64);
    }
    block
}

fn build_shift_table(list: &StageList, total_pages: usize) -> Vec<u8> {
    let (columns, rows) = StageListDef::grid_size(list);
    let (w, gap) = grid_icons(columns as i32, rows as i32);
    let mut xs = vec![0i32; total_pages];
    let mut ys = vec![0i32; total_pages];
    for p in 0..total_pages.min(list.pages.len()) {
        let (half_cols, half_rows) = StageListDef::page_shift(list, p);
        xs[p] = ((half_cols * (w + gap)) as f64 / 2.0).floor() as i32;
        ys[p] = ((half_rows * (w * 3 / 4 + gap)) as f64 / 2.0).floor() as i32;
    }
    let mut table = Vec::with_capacity(total_pages * 8);
    for v in xs {
        put_be_f32(&mut table, v as f64);
    }
    for v in ys {
        put_be_f32(&mut table, v as f64);
    }
    table
}

// ---------------------------------------------------------------------------
// Resolution & Atomic Patch Application
// ---------------------------------------------------------------------------

/// 64-bit FNV-1a hash matching RMG-K's per-option manifest hash:
/// patches sorted by offset, feeding `(offset u32 LE, len u32 LE, bytes)`,
/// followed by `extra_ram u32 LE` when `extra_ram > 0`.
pub fn option_fnv1a_hash(patches: &[RomPatch], extra_ram: u32) -> u64 {
    let mut sorted: Vec<&RomPatch> = patches.iter().collect();
    sorted.sort_by_key(|p| p.offset);

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let feed = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
    };
    for p in sorted {
        feed(&mut hash, &p.offset.to_le_bytes());
        feed(&mut hash, &(p.bytes.len() as u32).to_le_bytes());
        feed(&mut hash, &p.bytes);
    }
    if extra_ram > 0 {
        feed(&mut hash, &extra_ram.to_le_bytes());
    }
    hash
}

/// Apply the requested GameOptions selection to `rom` in-memory.
///
/// Returns `Ok(None)` if `selection` is empty.
/// Returns `Err(...)` without modifying a single byte of `rom` if no matching pack exists,
/// an unknown/conflicting option or preset is requested, or any `expect` check fails.
/// Aggregated metadata across all loaded packs for populating dynamic UI selectors.
#[derive(Clone, Debug, Default)]
pub struct GameOptionsCatalog {
    /// `(preset_id, display_label)` in pack discovery order (excluding "Default").
    pub presets: Vec<(String, String)>,
    /// Optional enhancement toggles `(option_id, display_label)` such as `extraRam` audio packs.
    pub extra_options: Vec<(String, String)>,
}

/// Build a deduplicated catalog of presets and enhancement options across all loaded packs.
pub fn build_catalog() -> GameOptionsCatalog {
    let mut catalog = GameOptionsCatalog::default();
    let mut seen_presets = BTreeSet::new();
    let mut seen_extra = BTreeSet::new();
    for pack in load_all_packs() {
        for preset in pack.presets {
            if seen_presets.insert(preset.id.clone()) {
                let label = if pack.is_custom {
                    format!("{} (custom)", preset.label)
                } else {
                    preset.label
                };
                catalog.presets.push((preset.id, label));
            }
        }
        for opt in pack.options {
            if !opt.hidden && !opt.retired && opt.extra_ram > 0 && seen_extra.insert(opt.id.clone())
            {
                let label = if pack.is_custom {
                    format!("{} (custom)", opt.label)
                } else {
                    opt.label
                };
                catalog.extra_options.push((opt.id, label));
            }
        }
    }
    catalog
}

pub fn apply_game_options(
    rom: &mut [u8],
    selection: &GameOptionsSelection,
    player_count: usize,
) -> Result<Option<AppliedGameOptions>, String> {
    if selection.is_empty() {
        return Ok(None);
    }

    let md5 = md5_hex_upper(rom);
    let Some(pack) = find_pack_for_rom(rom) else {
        return Err(format!("no GameOptions pack matches this ROM (MD5 {md5})"));
    };

    apply_pack_selection(rom, &pack, selection, player_count).map(Some)
}

/// Best-effort variant for GUI-persisted selections: silently returns `Ok(None)` when the
/// launched ROM has no matching pack or none of the selected IDs belong to that pack,
/// while still validating patches atomically whenever any option matches.
pub fn apply_game_options_optional(
    rom: &mut [u8],
    selection: &GameOptionsSelection,
    player_count: usize,
) -> Result<Option<AppliedGameOptions>, String> {
    if selection.is_empty() {
        return Ok(None);
    }
    let Some(pack) = find_pack_for_rom(rom) else {
        return Ok(None);
    };
    let filtered = GameOptionsSelection {
        preset: selection
            .preset
            .as_ref()
            .filter(|id| pack.find_preset(id).is_some())
            .cloned(),
        options: selection
            .options
            .iter()
            .filter(|id| pack.resolve_option_token(id).is_some())
            .cloned()
            .collect(),
        stage_list: selection
            .stage_list
            .as_ref()
            .filter(|_| pack.options.iter().any(|o| o.stage_list.is_some()))
            .cloned(),
    };
    if filtered.is_empty() {
        return Ok(None);
    }
    apply_pack_selection(rom, &pack, &filtered, player_count).map(Some)
}

pub fn apply_pack_selection(
    rom: &mut [u8],
    pack: &GameOptionsPack,
    selection: &GameOptionsSelection,
    player_count: usize,
) -> Result<AppliedGameOptions, String> {
    let mut selected_ids: BTreeSet<String> = BTreeSet::new();
    let mut stage_list_specs: BTreeMap<String, String> = BTreeMap::new();
    let mut preset_id = None;
    let mut preset_label = None;

    if let Some(preset_name) = &selection.preset {
        let Some(preset) = pack.find_preset(preset_name) else {
            let available: Vec<&str> = pack.presets.iter().map(|p| p.id.as_str()).collect();
            return Err(format!(
                "unknown preset '{}' for {} (available: {})",
                preset_name,
                pack.game,
                available.join(", ")
            ));
        };
        preset_id = Some(preset.id.clone());
        preset_label = Some(preset.label.clone());
        for opt_id in &preset.options {
            selected_ids.insert(opt_id.clone());
        }
        for (opt_id, list_id) in &preset.stage_lists {
            stage_list_specs.insert(opt_id.clone(), list_id.clone());
        }
        for wp in &preset.with_players {
            if player_count >= wp.min_players {
                for opt_id in &wp.options {
                    selected_ids.insert(opt_id.clone());
                }
            }
        }
    }

    for token in &selection.options {
        let Some((opt, alias_list, alias_with)) = pack.resolve_option_token(token) else {
            let available: Vec<&str> = pack
                .options
                .iter()
                .filter(|o| !o.retired)
                .map(|o| o.id.as_str())
                .collect();
            return Err(format!(
                "unknown game option '{}' for {} (available: {})",
                token,
                pack.game,
                available.join(", ")
            ));
        };
        selected_ids.insert(opt.id.clone());
        if let Some(list_id) = alias_list {
            stage_list_specs.insert(opt.id.clone(), list_id);
        }
        for extra in alias_with {
            selected_ids.insert(extra);
        }
    }

    // If `--stage-list` was explicitly supplied, bind it to the pack's stage-list option
    // and automatically turn that option on.
    if let Some(spec) = &selection.stage_list {
        let Some(sl_opt) = pack.options.iter().find(|o| o.stage_list.is_some()) else {
            return Err(format!(
                "pack '{}' has no configurable stageList option",
                pack.id
            ));
        };
        selected_ids.insert(sl_opt.id.clone());
        stage_list_specs.insert(sl_opt.id.clone(), spec.clone());
    }

    if selected_ids.is_empty() {
        return Err("GameOptions selection resolved to zero options".to_string());
    }

    // Transitive `requires` closure.
    let mut queue: Vec<String> = selected_ids.iter().cloned().collect();
    while let Some(id) = queue.pop() {
        let Some(opt) = pack.find_option(&id) else {
            return Err(format!(
                "referenced option '{}' not found in pack '{}'",
                id, pack.id
            ));
        };
        for req in &opt.requires {
            if selected_ids.insert(req.clone()) {
                queue.push(req.clone());
            }
        }
    }

    // Check conflicts across all active options.
    for id in &selected_ids {
        let opt = pack.find_option(id).unwrap();
        for conflict in &opt.conflicts {
            if selected_ids.contains(conflict) {
                return Err(format!(
                    "conflicting game options '{}' and '{}' cannot be enabled together",
                    opt.id, conflict
                ));
            }
        }
    }

    // Build all concrete patches in pack option order, validating everything before touching `rom`.
    let mut all_patches: Vec<(String, RomPatch)> = Vec::new();
    let mut summaries: Vec<AppliedOptionSummary> = Vec::new();
    let mut max_extra_ram = 0u32;
    let mut requires_blank_save = false;

    for opt in &pack.options {
        if !selected_ids.contains(&opt.id) {
            continue;
        }
        let mut opt_patches = opt.patches.clone();
        let mut stage_list_code = None;
        if let Some(sl_def) = &opt.stage_list {
            let spec = stage_list_specs
                .get(&opt.id)
                .map(String::as_str)
                .or_else(|| sl_def.presets.first().map(|p| p.id.as_str()))
                .ok_or_else(|| {
                    format!(
                        "option '{}' requires a --stage-list preset id or share code",
                        opt.id
                    )
                })?;
            let (list, code) = sl_def.resolve_list(spec)?;
            opt_patches.extend(sl_def.build_patches(&list));
            stage_list_code = Some(code);
        }

        let fnv1a_hash = option_fnv1a_hash(&opt_patches, opt.extra_ram);
        max_extra_ram = max_extra_ram.max(opt.extra_ram);
        requires_blank_save |= opt.blank_save;

        summaries.push(AppliedOptionSummary {
            id: opt.id.clone(),
            label: opt.label.clone(),
            stage_list_code,
            fnv1a_hash,
            patch_count: opt_patches.len(),
            extra_ram: opt.extra_ram,
        });
        for patch in opt_patches {
            all_patches.push((opt.id.clone(), patch));
        }
    }

    // Check bounds and non-overlapping ranges across all collected patches.
    let mut intervals: Vec<(usize, usize, &str)> = Vec::with_capacity(all_patches.len());
    for (opt_id, patch) in &all_patches {
        let start = patch.offset as usize;
        let end = start
            .checked_add(patch.bytes.len())
            .ok_or_else(|| format!("patch offset overflow in option '{opt_id}'"))?;
        if end > rom.len() {
            return Err(format!(
                "option '{opt_id}' patch at 0x{:X}..0x{:X} exceeds ROM size 0x{:X}",
                start,
                end,
                rom.len()
            ));
        }
        if rom[start..end] != patch.expect[..] {
            return Err(format!(
                "option '{opt_id}' expect mismatch at ROM 0x{:X} ({} bytes): ROM does not match expected unpatched bytes",
                start,
                patch.expect.len()
            ));
        }
        intervals.push((start, end, opt_id.as_str()));
    }
    intervals.sort_by_key(|&(s, e, _)| (s, e));
    for win in intervals.windows(2) {
        let (s0, e0, id0) = win[0];
        let (s1, _e1, id1) = win[1];
        if s1 < e0 {
            return Err(format!(
                "overlapping patches between '{}' (0x{:X}..0x{:X}) and '{}' (at 0x{:X})",
                id0, s0, e0, id1, s1
            ));
        }
    }

    // Atomic apply: every check above succeeded, now mutate `rom` in place.
    let mut total_bytes_patched = 0usize;
    for (_opt_id, patch) in &all_patches {
        let start = patch.offset as usize;
        let end = start + patch.bytes.len();
        rom[start..end].copy_from_slice(&patch.bytes);
        total_bytes_patched += patch.bytes.len();
    }

    Ok(AppliedGameOptions {
        pack_id: pack.id.clone(),
        game: pack.game.clone(),
        preset_id,
        preset_label,
        options: summaries,
        extra_ram: max_extra_ram,
        requires_blank_save,
        total_patches: all_patches.len(),
        total_bytes_patched,
    })
}

// ---------------------------------------------------------------------------
// Zero-dependency RFC 1321 MD5 (for matching RMG-K `romMd5`)
// ---------------------------------------------------------------------------

pub fn md5_digest(input: &[u8]) -> [u8; 16] {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76a_a478,
        0xe8c7_b756,
        0x2420_70db,
        0xc1bd_ceee,
        0xf57c_0faf,
        0x4787_c62a,
        0xa830_4613,
        0xfd46_9501,
        0x6980_98d8,
        0x8b44_f7af,
        0xffff_5bb1,
        0x895c_d7be,
        0x6b90_1122,
        0xfd98_7193,
        0xa679_438e,
        0x49b4_0821,
        0xf61e_2562,
        0xc040_b340,
        0x265e_5a51,
        0xe9b6_c7aa,
        0xd62f_105d,
        0x0244_1453,
        0xd8a1_e681,
        0xe7d3_fbc8,
        0x21e1_cde6,
        0xc337_07d6,
        0xf4d5_0d87,
        0x455a_14ed,
        0xa9e3_e905,
        0xfcef_a3f8,
        0x676f_02d9,
        0x8d2a_4c8a,
        0xfffa_3942,
        0x8771_f681,
        0x6d9d_6122,
        0xfde5_380c,
        0xa4be_ea44,
        0x4bde_cfa9,
        0xf6bb_4b60,
        0xbebf_bc70,
        0x289b_7ec6,
        0xeaa1_27fa,
        0xd4ef_3085,
        0x0488_1d05,
        0xd9d4_d039,
        0xe6db_99e5,
        0x1fa2_7cf8,
        0xc4ac_5665,
        0xf429_2244,
        0x432a_ff97,
        0xab94_23a7,
        0xfc93_a039,
        0x655b_59c3,
        0x8f0c_cc92,
        0xffef_f47d,
        0x8584_5dd1,
        0x6fa8_7e4f,
        0xfe2c_e6e0,
        0xa301_4314,
        0x4e08_11a1,
        0xf753_7e82,
        0xbd3a_f235,
        0x2ad7_d2bb,
        0xeb86_d391,
    ];

    let mut state: [u32; 4] = [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];

    let process_block = |state: &mut [u32; 4], block: &[u8; 64]| {
        let mut m = [0u32; 16];
        for i in 0..16 {
            m[i] = u32::from_le_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        let [mut a, mut b, mut c, mut d] = *state;
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            b = b.wrapping_add(
                a.wrapping_add(f)
                    .wrapping_add(K[i])
                    .wrapping_add(m[g])
                    .rotate_left(S[i]),
            );
            a = temp;
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
    };

    let (blocks, rem) = input.as_chunks::<64>();
    for block in blocks {
        process_block(&mut state, block);
    }

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let total_tail = if rem.len() < 56 { 64 } else { 128 };
    tail[total_tail - 8..total_tail].copy_from_slice(&bit_len.to_le_bytes());

    let first: &[u8; 64] = tail[..64].try_into().unwrap();
    process_block(&mut state, first);
    if total_tail == 128 {
        let second: &[u8; 64] = tail[64..128].try_into().unwrap();
        process_block(&mut state, second);
    }

    let mut out = [0u8; 16];
    for i in 0..4 {
        out[i * 4..i * 4 + 4].copy_from_slice(&state[i].to_le_bytes());
    }
    out
}

pub fn md5_hex_upper(input: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let digest = md5_digest(input);
    let mut s = String::with_capacity(32);
    for b in digest {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xF) as usize] as char);
    }
    s
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn md5_matches_rfc1321_vectors() {
        assert_eq!(md5_hex_upper(b""), "D41D8CD98F00B204E9800998ECF8427E");
        assert_eq!(md5_hex_upper(b"a"), "0CC175B9C0F1B6A831C399E269772661");
        assert_eq!(md5_hex_upper(b"abc"), "900150983CD24FB0D6963F7D28E17F72");
        assert_eq!(
            md5_hex_upper(b"message digest"),
            "F96B697D7CB7938D525A2F31AAF161D0"
        );
        assert_eq!(
            md5_hex_upper(b"abcdefghijklmnopqrstuvwxyz"),
            "C3FCD3D76192E4007DFB496CCA67E13B"
        );
    }

    #[test]
    fn bundled_smash_remix_pack_parses_and_matches_golden_stage_code() {
        let pack = parse_pack_json(BUNDLED_PACKS[0].1, false).expect("bundled pack parses");
        assert_eq!(pack.id, "smash-remix-2.0.1");
        assert_eq!(pack.rom_md5, vec!["2B2D6B295106C54216B7FC7A2F14346E"]);
        assert_eq!(pack.presets.len(), 2);
        assert_eq!(pack.options.len(), 12);

        let sl_opt = pack.find_option("stage-list").expect("stage-list option");
        let sl = sl_opt.stage_list.as_ref().expect("stageList block");

        // RMG-K README golden share code: `40C33FMGPTR30` is Competitive stages.
        let (comp_list, comp_code) = sl.resolve_list("competitive").expect("competitive preset");
        assert_eq!(comp_code, "40C33FMGPTR30");

        // Decoding both formatted and bare codes round-trips identically.
        let decoded = sl
            .decode_code("STG-40C3-3FMG-PTR3-0")
            .expect("decode formatted code");
        assert_eq!(decoded, comp_list);

        // Dream Land only should be 8 Crockford base32 chars per RMG-K README.
        let (dl_list, dl_code) = sl.resolve_list("dream-land").expect("dream-land preset");
        assert_eq!(dl_code.len(), 8);
        assert_eq!(sl.decode_code(&dl_code).unwrap(), dl_list);

        // Dream Land variants (multi-page) should round-trip cleanly too.
        let (dlv_list, dlv_code) = sl
            .resolve_list("dream-land-variants")
            .expect("dream-land-variants preset");
        assert_eq!(sl.decode_code(&dlv_code).unwrap(), dlv_list);
    }

    #[test]
    fn grid_block_matches_remix_6x3_and_vanilla_5x2_metrics() {
        // 6x3: W=40, scale=1.0, flags=0x02200000, cursor_scale=0.84375, offset=-6.0
        let g6x3 = build_grid_block(6, 3);
        assert_eq!(g6x3.len(), 60);
        assert_eq!(&g6x3[0..4], &[6, 3, 18, 0]);
        assert_eq!(
            u32::from_be_bytes(g6x3[4..8].try_into().unwrap()),
            0x0220_0000
        );
        let icon_scale = f32::from_bits(u32::from_be_bytes(g6x3[8..12].try_into().unwrap()));
        let cursor_scale = f32::from_bits(u32::from_be_bytes(g6x3[12..16].try_into().unwrap()));
        let cursor_off = f32::from_bits(u32::from_be_bytes(g6x3[16..20].try_into().unwrap()));
        assert!((icon_scale - 1.0).abs() < 1e-6);
        assert!((cursor_scale - 0.84375).abs() < 1e-6);
        assert!((cursor_off - (-6.0)).abs() < 1e-6);

        // 5x2: W=48, scale=1.2, flags=0x02000000, cursor_scale=1.0, offset=-7.0
        let g5x2 = build_grid_block(5, 2);
        assert_eq!(&g5x2[0..4], &[5, 2, 10, 0]);
        assert_eq!(
            u32::from_be_bytes(g5x2[4..8].try_into().unwrap()),
            0x0200_0000
        );
        let icon_scale = f32::from_bits(u32::from_be_bytes(g5x2[8..12].try_into().unwrap()));
        let cursor_scale = f32::from_bits(u32::from_be_bytes(g5x2[12..16].try_into().unwrap()));
        let cursor_off = f32::from_bits(u32::from_be_bytes(g5x2[16..20].try_into().unwrap()));
        assert!((icon_scale - 1.2).abs() < 1e-6);
        assert!((cursor_scale - 1.0).abs() < 1e-6);
        assert!((cursor_off - (-7.0)).abs() < 1e-6);
    }

    #[test]
    fn preset_resolution_conflicts_requires_and_atomic_expect_rejection() {
        let pack = parse_pack_json(BUNDLED_PACKS[0].1, false).unwrap();

        // Build a synthetic ROM seeded with every `expect` byte in the pack so patches match.
        let mut rom = vec![0u8; 0x0300_0000];
        for opt in &pack.options {
            for p in &opt.patches {
                let s = p.offset as usize;
                rom[s..s + p.expect.len()].copy_from_slice(&p.expect);
            }
            if let Some(sl) = &opt.stage_list {
                for (off, exp) in [
                    (sl.table_offset, &sl.table_expect),
                    (sl.pages_offset, &sl.pages_expect),
                    (sl.modes_offset, &sl.modes_expect),
                    (sl.grid_offset, &sl.grid_expect),
                    (sl.shifts_offset, &sl.shifts_expect),
                ] {
                    let s = off as usize;
                    rom[s..s + exp.len()].copy_from_slice(exp);
                }
            }
        }

        // 1. Conflicting options fail cleanly without mutating ROM.
        let orig = rom.clone();
        let err = apply_pack_selection(
            &mut rom,
            &pack,
            &GameOptionsSelection {
                preset: Some("vanilla-tournament".into()),
                options: vec!["stage-list".into()],
                stage_list: None,
            },
            2,
        )
        .unwrap_err();
        assert!(err.contains("conflicting"));
        assert_eq!(rom, orig);

        // 2. Expect mismatch is atomic (no partial patches written).
        let mut broken = orig.clone();
        let skip_patch = &pack.find_option("skip-to-css").unwrap().patches[0];
        broken[skip_patch.offset as usize] ^= 0xFF;
        let broken_snapshot = broken.clone();
        let err = apply_pack_selection(
            &mut broken,
            &pack,
            &GameOptionsSelection {
                preset: Some("remix-tournament".into()),
                options: vec![],
                stage_list: None,
            },
            2,
        )
        .unwrap_err();
        assert!(err.contains("expect mismatch"));
        assert_eq!(broken, broken_snapshot);

        // 3. Remix Tournament + audio-enhancements with 4 players activates teams-default & extraRam.
        let mut patched = orig.clone();
        let applied = apply_pack_selection(
            &mut patched,
            &pack,
            &GameOptionsSelection {
                preset: Some("remix-tournament".into()),
                options: vec!["audio-enhancements".into()],
                stage_list: None,
            },
            4,
        )
        .expect("remix-tournament + audio-enhancements applies");
        assert_eq!(applied.extra_ram, 0x11000);
        assert!(applied.requires_blank_save);
        let ids: Vec<&str> = applied.options.iter().map(|o| o.id.as_str()).collect();
        assert!(ids.contains(&"stage-list"));
        assert!(ids.contains(&"skip-to-css"));
        assert!(ids.contains(&"tournament-profile"));
        assert!(ids.contains(&"teams-default"));
        assert!(ids.contains(&"audio-enhancements"));
        assert_ne!(patched, orig);

        // 4. `j-variants` transitively pulls in `vanilla-css` and `j-gameplay`.
        let mut jv = orig.clone();
        let applied = apply_pack_selection(
            &mut jv,
            &pack,
            &GameOptionsSelection {
                preset: None,
                options: vec!["j-variants".into()],
                stage_list: None,
            },
            2,
        )
        .expect("j-variants applies");
        let ids: Vec<&str> = applied.options.iter().map(|o| o.id.as_str()).collect();
        assert!(ids.contains(&"vanilla-css"));
        assert!(ids.contains(&"j-gameplay"));
        assert!(ids.contains(&"j-variants"));
    }
}
