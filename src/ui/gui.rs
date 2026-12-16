use crate::device;
use crate::retroachievements;
use crate::ui;
#[cfg(target_os = "android")]
use crate::ui::android;
use slint::Model;
#[cfg(not(target_os = "android"))]
use slint::winit_030::WinitWindowAccessor;

slint::include_modules!();

#[cfg(not(target_os = "android"))]
pub const N64_EXTENSIONS: [&str; 12] = [
    "n64", "v64", "z64", "7z", "zip", "bin", "N64", "V64", "Z64", "7Z", "ZIP", "BIN",
];

#[derive(serde::Deserialize)]
struct GithubData {
    tag_name: String,
}

pub struct NetplayDevice {
    pub server_addr: String,
    pub player_number: usize,
    pub number_of_players: usize,
    pub input_delay: usize,
}

fn check_latest_version(weak: slint::Weak<AppWindow>) {
    let task = ui::WEB_CLIENT
        .get("https://api.github.com/repos/gopher64/gopher64/releases/latest")
        .send();
    tokio::spawn(async move {
        let response = task.await;
        if let Ok(response) = response {
            let data: Result<GithubData, reqwest::Error> = response.json().await;

            let latest_version = match data {
                Ok(data) => match semver::Version::parse(&data.tag_name[1..]) {
                    Ok(github_version) => github_version,
                    Err(e) => {
                        eprintln!("Error parsing latest version from GitHub: {}", e);
                        semver::Version::parse(env!("CARGO_PKG_VERSION")).unwrap()
                    }
                },
                Err(e) => {
                    eprintln!("Error getting latest version from GitHub: {}", e);
                    semver::Version::parse(env!("CARGO_PKG_VERSION")).unwrap()
                }
            };
            let current_version = semver::Version::parse(env!("CARGO_PKG_VERSION")).unwrap();
            if current_version < latest_version {
                weak.upgrade_in_event_loop(move |handle| handle.set_has_update(true))
                    .unwrap();
            }
        }
    });
}

pub fn open_uri(path: impl AsRef<std::ffi::OsStr>) {
    #[cfg(target_os = "android")]
    return ui::android::open_uri(path.as_ref().to_str().unwrap());

    #[cfg(not(target_os = "android"))]
    if let Err(e) = open::that_detached(path) {
        eprintln!("Error opening path: {}", e);
    }
}

fn game_preset_id_from_index(idx: i32) -> Option<String> {
    match idx {
        1 => Some("remix-tournament".to_string()),
        2 => Some("vanilla-tournament".to_string()),
        _ => None,
    }
}

fn game_preset_index_from_id(id: &str) -> i32 {
    match id {
        "remix-tournament" => 1,
        "vanilla-tournament" => 2,
        _ => 0,
    }
}

fn gui_game_options(app: &AppWindow) -> crate::game_options::GameOptionsSelection {
    let mut options = Vec::new();
    if app.get_audio_enhancements() {
        options.push("audio-enhancements".to_string());
    }
    crate::game_options::GameOptionsSelection {
        preset: game_preset_id_from_index(app.get_game_preset_index()),
        options,
        stage_list: None,
    }
}

fn filter_selection_for_rom(
    rom_contents: &[u8],
    selection: &crate::game_options::GameOptionsSelection,
) -> Option<crate::game_options::GameOptionsSelection> {
    if selection.is_empty() {
        return None;
    }
    let pack = crate::game_options::find_pack_for_rom(rom_contents)?;
    let preset = selection
        .preset
        .as_ref()
        .filter(|id| pack.find_preset(id).is_some())
        .cloned();
    let options: Vec<String> = selection
        .options
        .iter()
        .filter(|id| pack.find_option(id).is_some())
        .cloned()
        .collect();
    let filtered = crate::game_options::GameOptionsSelection {
        preset,
        options,
        stage_list: selection.stage_list.clone(),
    };
    if filtered.is_empty() {
        None
    } else {
        Some(filtered)
    }
}

fn run_with_path(weak: slint::Weak<AppWindow>, path: std::path::PathBuf) {
    let weak2 = weak.clone();
    weak.upgrade_in_event_loop(move |handle| {
        if handle.get_game_running() {
            return;
        }
        save_settings(&handle);

        run_rom(
            path,
            ui::GameSettings {
                overclock: handle.get_overclock_n64_cpu(),
                disable_expansion_pak: handle.get_disable_expansion_pak(),
                cheats: rustc_hash::FxHashMap::default(), // will be filled in later
                load_savestate_slot: None,
                rng_seed: None,
                blank_save: false,
                game_options: gui_game_options(&handle),
            },
            None,
            weak2,
        );
    })
    .unwrap();
}

#[cfg(not(target_os = "android"))]
fn file_dropped(app: &AppWindow) {
    let weak = app.as_weak();
    app.window()
        .on_winit_window_event(move |_winit_window, event| {
            if let slint::winit_030::winit::event::WindowEvent::DroppedFile(path) = event {
                run_with_path(weak.clone(), path.to_path_buf());
            }
            slint::winit_030::EventResult::Propagate
        });
}

fn rom_exists(path: &str) -> bool {
    #[cfg(not(target_os = "android"))]
    return std::fs::exists(path).unwrap_or(false);
    #[cfg(target_os = "android")]
    return android::rom_exists(path);
}

fn local_game_window(app: &AppWindow, config: &ui::config::Config) {
    app.set_recent_roms(slint::ModelRc::from(std::rc::Rc::new(
        slint::VecModel::from(
            config
                .ui
                .recent_roms
                .iter()
                .filter(|x| rom_exists(x))
                .map(|x| {
                    (
                        x.into(),
                        std::path::Path::new(&decode_path(x))
                            .file_name()
                            .unwrap()
                            .to_str()
                            .unwrap()
                            .into(),
                    )
                })
                .collect::<Vec<(slint::SharedString, slint::SharedString)>>(),
        ),
    )));

    let weak = app.as_weak();
    app.on_open_rom_button_clicked(move || {
        weak.upgrade_in_event_loop(move |handle| {
            save_settings(&handle);
            open_rom(&handle)
        })
        .unwrap();
    });

    let weak = app.as_weak();
    app.on_recent_rom_button_clicked(move |rom| {
        weak.upgrade_in_event_loop(move |handle| {
            run_with_path(handle.as_weak(), std::path::PathBuf::from(rom.to_string()));
        })
        .unwrap();
    });

    #[cfg(not(target_os = "android"))]
    {
        let saves_path = ui::get_dirs().data_dir.join("saves");
        app.on_saves_folder_button_clicked(move || {
            open_uri(&saves_path);
        });

        file_dropped(app);
    }
}

fn input_profiles(config: &ui::config::Config) -> Vec<String> {
    let mut profiles = vec![];
    for key in config.input.input_profiles.keys() {
        profiles.push(key.clone())
    }

    // make sure default profile is always first, followed by gamecube if present
    if let Some(pos) = profiles.iter().position(|x| x == "gamecube") {
        let gc_profile = profiles.remove(pos);
        profiles.insert(0, gc_profile);
    }
    if let Some(pos) = profiles.iter().position(|x| x == "default") {
        let default_profile = profiles.remove(pos);
        profiles.insert(0, default_profile);
    }
    profiles
}

fn settings_window(app: &AppWindow, config: &ui::config::Config) {
    app.set_integer_scaling(config.video.integer_scaling);
    app.set_ssaa(config.video.ssaa);
    app.set_fullscreen(config.video.fullscreen);
    app.set_widescreen(config.video.widescreen);
    app.set_vsync(config.video.vsync);
    app.set_apply_crt_shader(config.video.crt);
    app.set_theme(config.ui.theme);
    app.set_overclock_n64_cpu(config.emulation.overclock);
    app.set_disable_expansion_pak(config.emulation.disable_expansion_pak);
    app.set_emulate_usb(config.emulation.usb);
    app.set_rewind(config.emulation.rewind);
    app.set_game_preset_index(game_preset_index_from_id(&config.emulation.game_preset));
    app.set_audio_enhancements(config.emulation.audio_enhancements);
    let combobox_value = match config.video.upscale {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        _ => 0,
    };
    app.set_resolution(combobox_value);

    if let Some(rom_dir_str) = config.ui.rom_dir.to_str() {
        app.set_rom_dir(rom_dir_str.into());
    }
}

pub(super) fn update_input_profiles(app: &AppWindow, config: &ui::config::Config) {
    let profiles = input_profiles(config);
    let previous_profiles = app.get_input_profiles();
    let profile_bindings = slint::VecModel::default();
    for (i, input_profile_binding) in app.get_selected_profile_binding().iter().enumerate() {
        let currently_selected = previous_profiles
            .row_data(input_profile_binding as usize)
            .unwrap_or_else(|| config.input.input_profile_binding[i].as_str().into());
        let position = profiles
            .iter()
            .position(|profile| profile == currently_selected.as_str());
        profile_bindings.push(position.unwrap_or(0) as i32);
    }

    app.set_input_profiles(slint::ModelRc::from(std::rc::Rc::new(
        slint::VecModel::from(
            profiles
                .iter()
                .map(|x| x.into())
                .collect::<Vec<slint::SharedString>>(),
        ),
    )));
    app.set_selected_profile_binding(slint::ModelRc::from(std::rc::Rc::new(profile_bindings)));
}

fn clear_gb_paths(weak: &slint::Weak<AppWindow>, player: i32) {
    weak.upgrade_in_event_loop(move |handle| {
        let rom_paths = handle.get_gb_rom_paths();
        let ram_paths = handle.get_gb_ram_paths();
        rom_paths.set_row_data(player as usize, String::new().into());
        ram_paths.set_row_data(player as usize, String::new().into());
        handle.set_gb_rom_paths(rom_paths);
        handle.set_gb_ram_paths(ram_paths);
    })
    .unwrap();
}

fn controller_window(app: &AppWindow, config: &ui::config::Config) {
    #[cfg(not(target_os = "android"))]
    ui::sdl_init(sdl3_sys::init::SDL_INIT_GAMEPAD);

    app.set_emulate_vru(config.input.emulate_vru);

    app.set_controller_enabled(slint::ModelRc::from(std::rc::Rc::new(
        slint::VecModel::from(config.input.controller_enabled.to_vec()),
    )));

    app.set_transferpak(slint::ModelRc::from(std::rc::Rc::new(
        slint::VecModel::from(config.input.transfer_pak.to_vec()),
    )));

    app.set_gb_rom_paths(slint::ModelRc::from(std::rc::Rc::new(
        slint::VecModel::from(
            config
                .input
                .gb_rom_path
                .iter()
                .map(|x| x.into())
                .collect::<Vec<slint::SharedString>>(),
        ),
    )));

    app.set_gb_ram_paths(slint::ModelRc::from(std::rc::Rc::new(
        slint::VecModel::from(
            config
                .input
                .gb_ram_path
                .iter()
                .map(|x| x.into())
                .collect::<Vec<slint::SharedString>>(),
        ),
    )));

    update_input_profiles(app, config);

    app.set_controller_changed(slint::ModelRc::from(std::rc::Rc::new(
        slint::VecModel::from(vec![false, false, false, false]),
    )));

    let config_controller_assignment = config.input.controller_assignment.clone();
    let weak_app = app.as_weak();
    app.on_controller_window_created(move || {
        let controller_assignment = config_controller_assignment.clone();
        weak_app
            .upgrade_in_event_loop(move |handle| {
                let mut current_selected_paths = vec![None; 4];
                for (i, selected_controller) in handle.get_selected_controller().iter().enumerate()
                {
                    current_selected_paths[i] = handle
                        .get_controller_paths()
                        .row_data(selected_controller as usize);
                }

                let controller_names = ui::input::get_controller_names();
                handle.set_controller_names(slint::ModelRc::from(std::rc::Rc::new(
                    slint::VecModel::from(
                        controller_names
                            .iter()
                            .map(|x| x.into())
                            .collect::<Vec<slint::SharedString>>(),
                    ),
                )));

                let controller_paths = ui::input::get_controller_paths();
                handle.set_controller_paths(slint::ModelRc::from(std::rc::Rc::new(
                    slint::VecModel::from(
                        controller_paths
                            .iter()
                            .map(|x| x.into())
                            .collect::<Vec<slint::SharedString>>(),
                    ),
                )));

                let selected_controllers = slint::VecModel::default();
                for i in 0..4 {
                    let assigned_path =
                        if let Some(current_selected_path) = &current_selected_paths[i] {
                            current_selected_path.to_string()
                        } else if let Some(config_assigned_path) = &controller_assignment[i] {
                            config_assigned_path.to_string()
                        } else {
                            String::new()
                        };
                    let selected_index = controller_paths
                        .iter()
                        .position(|controller_path| assigned_path == *controller_path)
                        .unwrap_or(0) as i32;
                    selected_controllers.push(selected_index);
                }
                handle.set_selected_controller(slint::ModelRc::from(std::rc::Rc::new(
                    selected_controllers,
                )));
            })
            .unwrap();
    });

    let weak_app = app.as_weak();
    app.on_input_profile_button_clicked(move || {
        let handle = weak_app.unwrap();
        handle.set_input_deadzone(ui::input_profile::DEADZONE_DEFAULT as f32);
        handle.set_input_stick_range(ui::input_profile::STICK_RANGE_DEFAULT as f32);
        handle.set_input_profile_name("".into());
        handle.set_input_profile_index(-1);
        handle.set_input_dinput(false);
        handle.set_show_input_profile(true);
    });

    let weak_app = app.as_weak();
    app.on_input_profile_selected(move |name| {
        let handle = weak_app.unwrap();
        let Some(index) = handle.get_input_profiles().iter().position(|p| p == name) else {
            return -1;
        };
        let config = ui::config::Config::load();
        if let Some(profile) = config.input.input_profiles.get(name.as_str()) {
            handle.set_input_deadzone(profile.deadzone as f32);
            handle.set_input_stick_range(profile.stick_range as f32);
            handle.set_input_dinput(profile.dinput);
        }
        index as i32
    });

    let weak_app = app.as_weak();
    app.on_input_profile_deleted(move |name| {
        let handle = weak_app.unwrap();
        if name.is_empty() || name == "default" || handle.get_game_running() {
            return;
        }

        let mut config = ui::config::Config::load();
        if config.input.input_profiles.remove(name.as_str()).is_some() {
            for binding in &mut config.input.input_profile_binding {
                if binding == name.as_str() {
                    *binding = "default".to_string();
                }
            }
            if let Err(e) = config.save() {
                eprintln!("Error deleting input profile: {}", e);
                return;
            }
        }
        handle.set_input_profile_name("".into());
        handle.set_input_deadzone(ui::input_profile::DEADZONE_DEFAULT as f32);
        handle.set_input_stick_range(ui::input_profile::STICK_RANGE_DEFAULT as f32);
        handle.set_input_dinput(false);
        update_input_profiles(&handle, &config);
    });

    let weak_app = app.as_weak();
    app.on_input_profile_creation_button_clicked(move || {
        let handle = weak_app.unwrap();
        let profile_name = handle.get_input_profile_name();
        let dinput = handle.get_input_dinput();
        let deadzone = handle.get_input_deadzone() as i32;
        let stick_range = (handle.get_input_stick_range().round() as i32).clamp(
            ui::input_profile::STICK_RANGE_MIN,
            ui::input_profile::STICK_RANGE_MAX,
        );
        handle.set_show_input_profile(false);

        #[cfg(target_os = "android")]
        ui::android::spawn_configure_input_profile(profile_name, dinput, deadzone, stick_range);

        #[cfg(not(target_os = "android"))]
        {
            handle.set_input_profile_wizard_running(true);
            let weak_app = weak_app.clone();
            tokio::spawn(async move {
                let exe = std::env::current_exe().unwrap();
                let cli_path = exe
                    .parent()
                    .unwrap()
                    .join(format!("{}-cli", env!("CARGO_PKG_NAME")));
                let cmd_path = if cfg!(target_os = "macos") && cli_path.exists() {
                    cli_path
                } else {
                    exe
                };
                let mut command = tokio::process::Command::new(cmd_path);
                command.args([
                    &format!("--configure-input-profile={profile_name}"),
                    "--deadzone",
                    &deadzone.to_string(),
                    "--stick-range",
                    &stick_range.to_string(),
                ]);
                if dinput {
                    command.arg("--use-dinput");
                }
                if !command.status().await.is_ok_and(|status| status.success()) {
                    eprintln!("Failed to configure input profile");
                }
                weak_app
                    .upgrade_in_event_loop(move |handle| {
                        update_input_profiles(&handle, &ui::config::Config::load());
                        handle.set_input_profile_wizard_running(false);
                    })
                    .unwrap();
            });
        }
    });

    let weak_app2 = app.as_weak();
    app.on_transferpak_toggled(move |player, enabled| {
        if enabled {
            let select_gb_rom = select_gb_rom(player);

            let weak_app3 = weak_app2.clone();
            tokio::spawn(async move {
                if let Some(gb_rom) = select_gb_rom.await {
                    let weak_app4 = weak_app3.clone();
                    weak_app3
                        .upgrade_in_event_loop(move |_handle| {
                            let select_gb_ram = select_gb_ram(player);

                            tokio::spawn(async move {
                                if let Some(gb_ram) = select_gb_ram.await {
                                    weak_app4
                                        .upgrade_in_event_loop(move |handle| {
                                            let rom_paths = handle.get_gb_rom_paths();
                                            let ram_paths = handle.get_gb_ram_paths();
                                            rom_paths.set_row_data(
                                                player as usize,
                                                gb_rom.to_str().unwrap().into(),
                                            );
                                            ram_paths.set_row_data(
                                                player as usize,
                                                gb_ram.to_str().unwrap().into(),
                                            );
                                            handle.set_gb_rom_paths(rom_paths);
                                            handle.set_gb_ram_paths(ram_paths);
                                        })
                                        .unwrap();
                                } else {
                                    clear_gb_paths(&weak_app4, player);
                                }
                            });
                        })
                        .unwrap();
                } else {
                    clear_gb_paths(&weak_app3, player);
                }
            });
        }
    });
}

pub fn save_settings(app: &AppWindow) {
    let mut config = ui::config::Config::new();
    config.ui.rom_dir = app.get_rom_dir().to_string().into();
    config.video.integer_scaling = app.get_integer_scaling();
    config.video.ssaa = app.get_ssaa();
    config.video.fullscreen = app.get_fullscreen();
    config.video.widescreen = app.get_widescreen();
    config.video.vsync = app.get_vsync();
    config.video.crt = app.get_apply_crt_shader();
    config.ui.theme = app.get_theme();
    config.emulation.overclock = app.get_overclock_n64_cpu();
    config.emulation.disable_expansion_pak = app.get_disable_expansion_pak();
    config.emulation.usb = app.get_emulate_usb();
    config.emulation.rewind = app.get_rewind();
    config.emulation.game_preset =
        game_preset_id_from_index(app.get_game_preset_index()).unwrap_or_default();
    config.emulation.audio_enhancements = app.get_audio_enhancements();
    let upscale_values = [1, 2, 4, 8];
    config.video.upscale = upscale_values[app.get_resolution() as usize];

    config.input.emulate_vru = app.get_emulate_vru();
    for (i, controller_enabled) in app.get_controller_enabled().iter().enumerate() {
        config.input.controller_enabled[i] = controller_enabled;
    }
    for (i, transferpak_enabled) in app.get_transferpak().iter().enumerate() {
        config.input.transfer_pak[i] = transferpak_enabled;
        config.input.gb_rom_path[i] = app.get_gb_rom_paths().row_data(i).unwrap().to_string();
        config.input.gb_ram_path[i] = app.get_gb_ram_paths().row_data(i).unwrap().to_string();
    }
    for (i, input_profile_binding) in app.get_selected_profile_binding().iter().enumerate() {
        config.input.input_profile_binding[i] = app
            .get_input_profiles()
            .row_data(input_profile_binding as usize)
            .unwrap()
            .to_string();
    }

    for (i, selected_controller) in app.get_selected_controller().iter().enumerate() {
        if app.get_controller_changed().row_data(i).unwrap_or(false) {
            let controller_path = app
                .get_controller_paths()
                .row_data(selected_controller as usize)
                .unwrap()
                .to_string();
            if controller_path.is_empty() {
                config.input.controller_assignment[i] = None;
            } else {
                config.input.controller_assignment[i] = Some(controller_path);
            }
        }
    }
}

fn about_window(app: &AppWindow) {
    app.on_wiki_button_clicked(move || {
        open_uri("https://github.com/gopher64/gopher64/wiki");
    });
    app.on_discord_button_clicked(move || {
        open_uri("https://discord.gg/9RGXq8W8JQ");
    });
    app.on_patreon_button_clicked(move || {
        open_uri("https://patreon.com/loganmc10");
    });
    app.on_github_sponsors_button_clicked(move || {
        open_uri("https://github.com/sponsors/loganmc10");
    });
    app.on_source_code_button_clicked(move || {
        open_uri("https://github.com/gopher64/gopher64");
    });
    app.on_newversion_button_clicked(move || {
        open_uri("https://github.com/gopher64/gopher64/releases/latest");
    });
    app.set_version(format!("Version: {}", env!("GIT_DESCRIBE")).into());

    //flatpak, itch.io, and android have their own update checking mechanism
    if std::env::var("FLATPAK_ID").is_err()
        && std::env::var("ITCHIO_APP").is_err()
        && cfg!(not(target_os = "android"))
    {
        check_latest_version(app.as_weak());
    }
}

pub fn app_window(
    app: &AppWindow,
    is_android: bool,
    no_intro_map: std::sync::Arc<tokio::sync::Mutex<rustc_hash::FxHashMap<String, String>>>,
) {
    let no_intro_map_clone = no_intro_map.clone();
    tokio::spawn(async move {
        load_no_intro(no_intro_map_clone).await;
    });

    retroachievements::init_client(false, false, false);
    app.set_is_android(is_android);
    about_window(app);
    ui::retroachievements::ra_window(app);
    {
        let config = ui::config::Config::new();
        settings_window(app, &config);
        controller_window(app, &config);
        local_game_window(app, &config);
        brawlonline_window(app, &config);
    }
    let lobby_tasks = ui::netplay::netplay_window(app, no_intro_map.clone());
    ui::cheats::cheats_window(app, no_intro_map);

    #[cfg(target_os = "android")]
    if let Some(path) = ui::android::get_launch_rom() {
        run_with_path(app.as_weak(), path);
    }

    // Launch ROMs opened via Finder or `open -a` (macOS "open documents" Apple Event)
    #[cfg(target_os = "macos")]
    {
        let weak = app.as_weak();
        ui::macos::register_open_documents_handler(move |path| run_with_path(weak.clone(), path));
    }

    app.run().unwrap();
    #[cfg(not(target_os = "android"))]
    save_settings(app);

    // Android can destroy the drawing surface while the file picker is open.
    app.invoke_netplay_close();
    let mut lobby_tasks = std::mem::take(&mut *lobby_tasks.lock().unwrap());
    if !lobby_tasks.is_empty() {
        tokio::runtime::Handle::current().block_on(async {
            if tokio::time::timeout(std::time::Duration::from_secs(2), async {
                while lobby_tasks.join_next().await.is_some() {}
            })
            .await
            .is_err()
            {
                lobby_tasks.shutdown().await;
            }
        });
    }
    retroachievements::shutdown_client();
}

fn brawlonline_window(app: &AppWindow, config: &ui::config::Config) {
    if let Some(first_rom) = config.ui.recent_roms.iter().find(|p| rom_exists(p)) {
        app.set_bo_rom_path(first_rom.into());
        let decoded = decode_path(first_rom);
        let name = std::path::Path::new(&decoded)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(first_rom.as_str());
        app.set_bo_rom_name(name.into());
    }

    let weak = app.as_weak();
    app.on_brawlonline_select_rom(move || {
        let Some(handle) = weak.upgrade() else {
            return;
        };
        let rom_dir = handle.get_rom_dir();
        let weak2 = weak.clone();
        tokio::spawn(async move {
            if let Some(file) = select_rom(rom_dir).await {
                let path_str = file.to_string_lossy().into_owned();
                let name_str = file
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(&path_str)
                    .to_string();
                let _ = weak2.upgrade_in_event_loop(move |h| {
                    h.set_bo_rom_path(path_str.into());
                    h.set_bo_rom_name(name_str.into());
                    h.set_bo_status("".into());
                });
            }
        });
    });

    let launch = |weak: slint::Weak<AppWindow>, is_host: bool| {
        let Some(handle) = weak.upgrade() else {
            return;
        };
        if handle.get_game_running() {
            return;
        }
        save_settings(&handle);
        let rom_path = std::path::PathBuf::from(handle.get_bo_rom_path().to_string());
        let rom_name = handle.get_bo_rom_name().to_string();
        let room_code = handle.get_bo_room_code().trim().to_string();
        let delay = handle.get_bo_input_delay().clamp(0, 9) as u8;
        let is_public = handle.get_bo_public();
        let overclock = handle.get_overclock_n64_cpu();
        let disable_expansion_pak = handle.get_disable_expansion_pak();
        let game_options = gui_game_options(&handle);

        if !is_host && room_code.is_empty() {
            handle.set_bo_status("Enter a room code to join.".into());
            return;
        }

        handle.set_bo_status("".into());
        run_brawlonline_rom(
            rom_path,
            rom_name,
            is_host,
            room_code,
            delay,
            is_public,
            overclock,
            disable_expansion_pak,
            game_options,
            weak,
        );
    };

    let weak_host = app.as_weak();
    app.on_brawlonline_host_room(move || launch(weak_host.clone(), true));

    let weak_join = app.as_weak();
    app.on_brawlonline_join_room(move || launch(weak_join.clone(), false));
}

#[allow(clippy::too_many_arguments)]
fn run_brawlonline_rom(
    file_path: std::path::PathBuf,
    rom_name: String,
    is_host: bool,
    room_code: String,
    delay: u8,
    is_public: bool,
    overclock: bool,
    disable_expansion_pak: bool,
    game_options: crate::game_options::GameOptionsSelection,
    weak: slint::Weak<AppWindow>,
) {
    #[cfg(target_os = "android")]
    {
        let _ = (
            file_path,
            rom_name,
            is_host,
            room_code,
            delay,
            is_public,
            overclock,
            disable_expansion_pak,
            game_options,
            weak,
        );
    }

    #[cfg(not(target_os = "android"))]
    tokio::spawn(async move {
        let _ = weak.upgrade_in_event_loop(move |h| h.set_game_running(true));

        let Some(mut rom_contents) = device::get_rom_contents(&file_path) else {
            let _ = weak.upgrade_in_event_loop(move |h| {
                h.set_bo_status("Failed to read selected ROM.".into());
                h.set_game_running(false);
            });
            return;
        };

        let active_options = filter_selection_for_rom(&rom_contents, &game_options);
        let mut extra_ram = 0u32;
        if let Some(sel) = &active_options {
            match crate::game_options::apply_game_options(&mut rom_contents, sel, 2) {
                Ok(Some(applied)) => {
                    if applied.extra_ram > 0 && disable_expansion_pak {
                        let _ = weak.upgrade_in_event_loop(move |h| {
                            h.set_bo_status(
                                "32-Voice Audio requires Expansion Pak enabled.".into(),
                            );
                            h.set_game_running(false);
                        });
                        return;
                    }
                    extra_ram = applied.extra_ram;
                }
                Ok(None) => {}
                Err(e) => {
                    let msg = format!("GameOptions error: {e}");
                    let _ = weak.upgrade_in_event_loop(move |h| {
                        h.set_bo_status(msg.into());
                        h.set_game_running(false);
                    });
                    return;
                }
            }
        }

        use sha2::Digest;
        let sha: [u8; 32] = sha2::Sha256::digest(&rom_contents).into();
        let rdram_size: u32 = if disable_expansion_pak {
            0x40_0000
        } else {
            0x80_0000
        };
        let build_hash = crate::rollback::bridge::compute_content_build_hash(
            &sha,
            rdram_size.saturating_add(extra_ram),
            overclock,
        );
        let mods_room = if is_host {
            serde_json::json!({
                "host": true,
                "public": is_public,
                "delay": delay,
                "controller": "n64",
                "build": { "hash": build_hash, "name": rom_name },
            })
        } else {
            serde_json::json!({
                "join": room_code,
                "delay": delay,
                "controller": "n64",
                "build": { "hash": build_hash, "name": rom_name },
            })
        };

        let cli_path = std::env::current_exe()
            .unwrap()
            .parent()
            .unwrap()
            .join(format!("{}-cli", env!("CARGO_PKG_NAME")));
        let cmd_path = if cfg!(target_os = "macos") && cli_path.exists() {
            cli_path
        } else {
            std::env::current_exe().unwrap()
        };
        let mut command = tokio::process::Command::new(cmd_path);
        command.args([
            "--overclock",
            &overclock.to_string(),
            "--disable-expansion-pak",
            &disable_expansion_pak.to_string(),
            "--mods-room",
            &mods_room.to_string(),
            "--input-delay",
            &delay.to_string(),
        ]);
        if let Some(sel) = &active_options {
            if let Some(preset) = &sel.preset {
                command.args(["--game-preset", preset]);
            }
            for opt in &sel.options {
                command.args(["--game-option", opt]);
            }
            if let Some(sl) = &sel.stage_list {
                command.args(["--stage-list", sl]);
            }
        }
        command.arg(file_path.to_str().unwrap());

        let success = command.status().await.is_ok_and(|s| s.success());
        let _ = weak.upgrade_in_event_loop(move |handle| {
            if let Some(rom_dir) = file_path.parent().and_then(|p| p.to_str()) {
                handle.set_rom_dir(rom_dir.into());
            }
            if success {
                update_recent_roms(&handle, file_path);
            }
            handle.set_game_running(false);
        });
    });
}

pub fn run_rom(
    file_path: std::path::PathBuf,
    game_settings: ui::GameSettings,
    netplay: Option<NetplayDevice>,
    weak: slint::Weak<AppWindow>,
) {
    #[cfg(target_os = "android")]
    ui::android::run_rom(file_path, game_settings, netplay, weak);

    #[cfg(not(target_os = "android"))]
    tokio::spawn(async move {
        weak.upgrade_in_event_loop(move |handle| handle.set_game_running(true))
            .unwrap();

        let cli_path = std::env::current_exe()
            .unwrap()
            .parent()
            .unwrap()
            .join(format!("{}-cli", env!("CARGO_PKG_NAME")));
        let cmd_path = if cfg!(target_os = "macos") && cli_path.exists() {
            cli_path
        } else {
            std::env::current_exe().unwrap()
        };
        let mut command = tokio::process::Command::new(cmd_path);
        command.args([
            "--overclock",
            &game_settings.overclock.to_string(),
            "--disable-expansion-pak",
            &game_settings.disable_expansion_pak.to_string(),
        ]);
        if netplay.is_none()
            && !game_settings.game_options.is_empty()
            && let Some(rom_contents) = device::get_rom_contents(&file_path)
            && let Some(sel) = filter_selection_for_rom(&rom_contents, &game_settings.game_options)
        {
            if let Some(preset) = &sel.preset {
                command.args(["--game-preset", preset]);
            }
            for opt in &sel.options {
                command.args(["--game-option", opt]);
            }
            if let Some(sl) = &sel.stage_list {
                command.args(["--stage-list", sl]);
            }
        }
        let cheats_path = ui::get_dirs().cache_dir.join("cheats.json");
        if let Some(netplay_device) = netplay {
            let f = std::fs::File::create(&cheats_path).unwrap();
            serde_json::to_writer_pretty(f, &game_settings.cheats).unwrap();

            command.args([
                "--netplay-server-addr",
                &netplay_device.server_addr,
                "--netplay-player-number",
                &netplay_device.player_number.to_string(),
                "--netplay-number-of-players",
                &netplay_device.number_of_players.to_string(),
                "--netplay-input-delay",
                &netplay_device.input_delay.to_string(),
                "--cheats",
                cheats_path.to_str().unwrap(),
            ]);
        }

        let success = command
            .arg(file_path.to_str().unwrap())
            .status()
            .await
            .unwrap()
            .success();

        if !success {
            eprintln!("Failed to run game");
        }

        let _ = std::fs::remove_file(cheats_path);

        weak.upgrade_in_event_loop(move |handle| {
            if let Some(rom_dir) = file_path.parent().unwrap().to_str() {
                handle.set_rom_dir(rom_dir.into());
            }
            if success {
                update_recent_roms(&handle, file_path);
            }
            handle.set_game_running(false);
        })
        .unwrap();
    });
}

fn decode_path(path: &str) -> String {
    #[cfg(target_os = "android")]
    return ui::android::decode_path(path);
    #[cfg(not(target_os = "android"))]
    return path.to_string();
}

pub fn update_recent_roms(app: &AppWindow, file_path: std::path::PathBuf) {
    let recent_roms = slint::VecModel::default();
    recent_roms.push((
        file_path.to_str().unwrap().into(),
        std::path::Path::new(&decode_path(file_path.to_str().unwrap()))
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .into(),
    ));

    for rom in app.get_recent_roms().iter() {
        if rom.0 != file_path.to_str().unwrap() && recent_roms.row_count() < 5 && rom_exists(&rom.0)
        {
            recent_roms.push(rom);
        }
    }
    app.set_recent_roms(slint::ModelRc::from(std::rc::Rc::new(recent_roms)));
}

pub async fn get_nointro_name(
    rom: &[u8],
    no_intro_map: std::sync::Arc<tokio::sync::Mutex<rustc_hash::FxHashMap<String, String>>>,
) -> String {
    let hash = device::cart::rom::calculate_hash(rom).to_lowercase();
    if let Some(name) = no_intro_map.lock().await.get(&hash) {
        name.clone()
    } else {
        ui::storage::get_game_name(rom)
    }
}

async fn load_no_intro(
    no_intro_map: std::sync::Arc<tokio::sync::Mutex<rustc_hash::FxHashMap<String, String>>>,
) {
    let mut reader = quick_xml::Reader::from_str(include_str!(
        "../../data/ui/Nintendo - Nintendo 64 (DB Export) (20260609-194259).xml"
    ));
    let mut current_game = String::new();
    let mut map = no_intro_map.lock().await;
    let mut xml_version = quick_xml::XmlVersion::Implicit1_0;
    loop {
        match reader.read_event() {
            Ok(quick_xml::events::Event::Decl(e)) => {
                if let Ok(version) = e.xml_version() {
                    xml_version = version;
                }
            }
            Ok(quick_xml::events::Event::Start(e)) => {
                if e.name().as_ref() == "game"
                    && let Ok(Some(name_attribute)) = e.try_get_attribute("name")
                    && let Ok(normalized_value) = name_attribute.normalized_value(xml_version)
                {
                    current_game = normalized_value.into_owned();
                }
            }
            Ok(quick_xml::events::Event::End(e)) => {
                if e.name().as_ref() == "game" {
                    current_game.clear();
                }
            }
            Ok(quick_xml::events::Event::Empty(e)) => {
                if e.name().as_ref() == "file"
                    && let Ok(Some(format_attribute)) = e.try_get_attribute("format")
                    && let Ok(normalized_value) = format_attribute.normalized_value(xml_version)
                    && normalized_value.as_ref() == "BigEndian"
                    && let Ok(Some(sha256_attribute)) = e.try_get_attribute("sha256")
                    && let Ok(normalized_sha256) = sha256_attribute.normalized_value(xml_version)
                    && !current_game.is_empty()
                {
                    map.insert(normalized_sha256.to_lowercase(), current_game.clone());
                }
            }
            Err(e) => panic!("Error at position {}: {:?}", reader.error_position(), e),
            Ok(quick_xml::events::Event::Eof) => break,
            _ => (),
        }
    }
}

pub async fn select_rom(rom_dir: slint::SharedString) -> Option<std::path::PathBuf> {
    #[cfg(target_os = "android")]
    return ui::android::select_rom(rom_dir).await;

    #[cfg(not(target_os = "android"))]
    {
        if !rom_dir.is_empty() && std::fs::exists(&rom_dir).unwrap_or(false) {
            rfd::AsyncFileDialog::new().set_directory(rom_dir)
        } else {
            rfd::AsyncFileDialog::new()
        }
        .set_title("Select ROM")
        .add_filter("ROM files", &N64_EXTENSIONS)
        .pick_file()
        .await
        .map(|file| file.path().to_path_buf())
    }
}

pub async fn select_gb_rom(player: i32) -> Option<std::path::PathBuf> {
    #[cfg(target_os = "android")]
    return ui::android::select_gb_rom(player).await;

    #[cfg(not(target_os = "android"))]
    {
        rfd::AsyncFileDialog::new()
            .set_title(format!("GB ROM P{}", player + 1))
            .add_filter("GB ROM files", &["gb", "gbc", "GB", "GBC"])
            .pick_file()
            .await
            .map(|file| file.path().to_path_buf())
    }
}

pub async fn select_gb_ram(player: i32) -> Option<std::path::PathBuf> {
    #[cfg(target_os = "android")]
    return ui::android::select_gb_ram(player).await;

    #[cfg(not(target_os = "android"))]
    {
        rfd::AsyncFileDialog::new()
            .set_title(format!("GB RAM P{}", player + 1))
            .add_filter("GB RAM files", &["sav", "ram", "srm", "SAV", "RAM", "SRM"])
            .pick_file()
            .await
            .map(|file| file.path().to_path_buf())
    }
}

fn open_rom(app: &AppWindow) {
    let select_rom = select_rom(app.get_rom_dir());

    let overclock = app.get_overclock_n64_cpu();
    let disable_expansion_pak = app.get_disable_expansion_pak();
    let game_options = gui_game_options(app);

    let weak = app.as_weak();
    tokio::spawn(async move {
        if let Some(file) = select_rom.await {
            run_rom(
                file,
                ui::GameSettings {
                    overclock,
                    disable_expansion_pak,
                    cheats: rustc_hash::FxHashMap::default(), // will be filled in later
                    load_savestate_slot: None,
                    rng_seed: None,
                    blank_save: false,
                    game_options,
                },
                None,
                weak,
            );
        }
    });
}
