fn main() {
    println!("cargo::rerun-if-changed=parallel-rdp");
    println!("cargo::rerun-if-changed=retroachievements");
    println!("cargo::rerun-if-changed=third_party");
    println!("cargo::rerun-if-changed=src/compat");
    println!("cargo::rerun-if-changed=data/translations");
    println!("cargo::rerun-if-changed=data/ui");

    #[cfg(feature = "gui")]
    {
        // Mirror upstream `gopher64.po` translations to `greedent64.po` in OUT_DIR so
        // `data/translations/` stays 100% untouched for clean upstream merges.
        let out_translations =
            std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("translations");
        if let Ok(entries) = std::fs::read_dir("data/translations") {
            for entry in entries.flatten() {
                let src = entry.path().join("LC_MESSAGES").join("gopher64.po");
                if src.is_file() {
                    let dst_dir = out_translations.join(entry.file_name()).join("LC_MESSAGES");
                    std::fs::create_dir_all(&dst_dir).unwrap();
                    std::fs::copy(&src, dst_dir.join("greedent64.po")).unwrap();
                }
            }
        }
        let slint_config = slint_build::CompilerConfiguration::new()
            .with_bundled_translations(&out_translations)
            .with_edition((1, 19));
        slint_build::compile_with_config("src/ui/gui/appwindow.slint", slint_config).unwrap();
    }

    let mut simd_build = cc::Build::new();
    let mut volk_build = cc::Build::new();
    volk_build
        .std("c17")
        .include("parallel-rdp/parallel-rdp-standalone/vulkan-headers/include")
        .file("parallel-rdp/parallel-rdp-standalone/volk/volk.c");
    let mut rdp_build = cc::Build::new();
    rdp_build
        .cpp(true)
        .std("c++20")
        .flag("-Wno-unused-parameter")
        .flag("-Wno-missing-field-initializers")
        .flag("-Wno-unused-function")
        .file("parallel-rdp/parallel-rdp-standalone/parallel-rdp/command_ring.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/parallel-rdp/rdp_device.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/parallel-rdp/rdp_dump_write.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/parallel-rdp/rdp_renderer.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/parallel-rdp/video_interface.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/breadcrumbs.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/buffer.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/buffer_pool.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/command_buffer.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/command_pool.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/context.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/cookie.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/descriptor_set.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/device.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/event_manager.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/fence.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/fence_manager.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/image.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/indirect_layout.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/memory_allocator.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/pipeline_cache.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/pipeline_event.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/query_pool.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/render_pass.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/rtas.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/sampler.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/semaphore.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/semaphore_manager.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/shader.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/texture/texture_format.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/wsi.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/vulkan/wsi_pacer.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/util/arena_allocator.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/util/logging.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/util/thread_id.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/util/aligned_alloc.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/util/timer.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/util/timeline_trace_file.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/util/environment.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/util/thread_name.cpp")
        .file("parallel-rdp/parallel-rdp-standalone/util/slab_allocator.cpp")
        .file("parallel-rdp/interface.cpp")
        .file("parallel-rdp/wsi_platform.cpp")
        .include("parallel-rdp/parallel-rdp-standalone/parallel-rdp")
        .include("parallel-rdp/parallel-rdp-standalone/volk")
        .include("parallel-rdp/parallel-rdp-standalone/vulkan")
        .include("parallel-rdp/parallel-rdp-standalone/vulkan-headers/include")
        .include("parallel-rdp/parallel-rdp-standalone/util")
        .include(
            std::path::PathBuf::from(std::env::var("DEP_SDL3_OUT_DIR").unwrap()).join("include"),
        )
        .include(
            std::path::PathBuf::from(std::env::var("DEP_SDL3_TTF_OUT_DIR").unwrap())
                .join("include"),
        );

    let mut retroachievements_build = cc::Build::new();
    retroachievements_build
        .flag("-Wno-unused-parameter")
        .include("retroachievements/rcheevos/include")
        .flag("-DRC_CLIENT_SUPPORTS_HASH")
        .file("retroachievements/rcheevos/src/rc_client.c")
        .file("retroachievements/rcheevos/src/rc_compat.c")
        .file("retroachievements/rcheevos/src/rc_util.c")
        .file("retroachievements/rcheevos/src/rcheevos/alloc.c")
        .file("retroachievements/rcheevos/src/rcheevos/condition.c")
        .file("retroachievements/rcheevos/src/rcheevos/condset.c")
        .file("retroachievements/rcheevos/src/rcheevos/consoleinfo.c")
        .file("retroachievements/rcheevos/src/rcheevos/format.c")
        .file("retroachievements/rcheevos/src/rcheevos/lboard.c")
        .file("retroachievements/rcheevos/src/rcheevos/memref.c")
        .file("retroachievements/rcheevos/src/rcheevos/operand.c")
        .file("retroachievements/rcheevos/src/rcheevos/richpresence.c")
        .file("retroachievements/rcheevos/src/rcheevos/runtime.c")
        .file("retroachievements/rcheevos/src/rcheevos/runtime_progress.c")
        .file("retroachievements/rcheevos/src/rcheevos/trigger.c")
        .file("retroachievements/rcheevos/src/rcheevos/value.c")
        .file("retroachievements/rcheevos/src/rapi/rc_api_common.c")
        .file("retroachievements/rcheevos/src/rapi/rc_api_info.c")
        .file("retroachievements/rcheevos/src/rapi/rc_api_runtime.c")
        .file("retroachievements/rcheevos/src/rapi/rc_api_user.c")
        .file("retroachievements/rcheevos/src/rhash/aes.c")
        .file("retroachievements/rcheevos/src/rhash/cdreader.c")
        .file("retroachievements/rcheevos/src/rhash/md5.c")
        .file("retroachievements/rcheevos/src/rhash/hash.c")
        .file("retroachievements/rcheevos/src/rhash/hash_disc.c")
        .file("retroachievements/rcheevos/src/rhash/hash_encrypted.c")
        .file("retroachievements/rcheevos/src/rhash/hash_rom.c")
        .file("retroachievements/rcheevos/src/rhash/hash_zip.c")
        .file("retroachievements/retroachievements.c");

    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap();
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let opt_flag = if arch == "x86_64" {
        "-march=x86-64-v3"
    } else if arch == "aarch64" && os == "macos" {
        "-march=armv8.4-a"
    } else if arch == "aarch64" && os != "macos" {
        "-march=armv8.2-a"
    } else {
        panic!("unknown arch")
    };

    volk_build.flag(opt_flag);
    rdp_build.flag(opt_flag);
    simd_build.flag(opt_flag);
    retroachievements_build.flag(opt_flag);

    if os == "windows" {
        volk_build.flag("-DVK_USE_PLATFORM_WIN32_KHR");
        rdp_build.flag("-DVK_USE_PLATFORM_WIN32_KHR");

        winresource::WindowsResource::new()
            .set_icon("data/icon/icon.ico")
            .compile()
            .unwrap();
    } else if os == "macos" {
        let output = std::process::Command::new("clang")
            .args(["--print-runtime-dir"])
            .output()
            .unwrap();

        let runtime_dir = String::from_utf8_lossy(&output.stdout).trim().to_string();

        println!("cargo:rustc-link-search=native={}", runtime_dir);
        println!("cargo:rustc-link-lib=static=clang_rt.osx");
    }

    volk_build.flag("-flto=thin");
    rdp_build.flag("-flto=thin");
    simd_build.flag("-flto=thin");
    retroachievements_build.flag("-flto=thin");

    volk_build.compile("volk");
    rdp_build.compile("parallel-rdp");
    retroachievements_build.compile("retroachievements");

    // Vendored BrawlOnline GekkoNet (static, no-ASIO, C++20)
    let mut gekko_build = cc::Build::new();
    gekko_build
        .cpp(true)
        .std("c++20")
        .warnings(false)
        .define("GEKKONET_STATIC", None)
        .define("GEKKONET_NO_ASIO", None)
        .include("third_party/gekkonet/GekkoLib/include")
        .include("third_party/gekkonet/GekkoLib/include/private")
        .include("third_party/gekkonet/GekkoLib/thirdparty")
        .file("third_party/gekkonet/GekkoLib/src/backend.cpp")
        .file("third_party/gekkonet/GekkoLib/src/event.cpp")
        .file("third_party/gekkonet/GekkoLib/src/game_session.cpp")
        .file("third_party/gekkonet/GekkoLib/src/gekkonet.cpp")
        .file("third_party/gekkonet/GekkoLib/src/input.cpp")
        .file("third_party/gekkonet/GekkoLib/src/net.cpp")
        .file("third_party/gekkonet/GekkoLib/src/player.cpp")
        .file("third_party/gekkonet/GekkoLib/src/replay.cpp")
        .file("third_party/gekkonet/GekkoLib/src/replay_session.cpp")
        .file("third_party/gekkonet/GekkoLib/src/spectator_session.cpp")
        .file("third_party/gekkonet/GekkoLib/src/storage.cpp")
        .file("third_party/gekkonet/GekkoLib/src/stress_session.cpp")
        .file("third_party/gekkonet/GekkoLib/src/sync.cpp")
        .flag(opt_flag)
        .flag("-flto=thin");
    gekko_build.compile("gekkonet");

    // Vendored BrawlOnline ENet 1.3 + IPv6 (ENET_BRAWL_IPV6=1)
    let mut enet_build = cc::Build::new();
    let mut enet_v4_build = cc::Build::new();
    for b in [&mut enet_build, &mut enet_v4_build] {
        b.warnings(false)
            .define("ENET_BRAWL_IPV6", Some("1"))
            .include("third_party/brawlonline/enet/enet/include")
            .include("third_party/brawlonline/enet/ipv6")
            .flag(opt_flag)
            .flag("-flto=thin");
        if os != "windows" {
            b.define("HAS_FCNTL", Some("1"))
                .define("HAS_POLL", Some("1"))
                .define("HAS_GETADDRINFO", Some("1"))
                .define("HAS_GETNAMEINFO", Some("1"))
                .define("HAS_INET_PTON", Some("1"))
                .define("HAS_INET_NTOP", Some("1"))
                .define("HAS_MSGHDR_FLAGS", Some("1"))
                .define("HAS_SOCKLEN_T", Some("1"));
            if os == "linux" {
                b.define("HAS_GETHOSTBYNAME_R", Some("1"))
                    .define("HAS_GETHOSTBYADDR_R", Some("1"));
            }
        }
    }
    enet_build
        .file("third_party/brawlonline/enet/enet/callbacks.c")
        .file("third_party/brawlonline/enet/enet/compress.c")
        .file("third_party/brawlonline/enet/enet/host.c")
        .file("third_party/brawlonline/enet/enet/list.c")
        .file("third_party/brawlonline/enet/enet/packet.c")
        .file("third_party/brawlonline/enet/enet/peer.c")
        .file("third_party/brawlonline/enet/enet/protocol.c")
        .file("third_party/brawlonline/enet/ipv6/enet_ipv6.c");
    for (orig, renamed) in [
        ("enet_socket_create", "enet_v4_socket_create"),
        ("enet_socket_bind", "enet_v4_socket_bind"),
        ("enet_socket_get_address", "enet_v4_socket_get_address"),
        ("enet_socket_connect", "enet_v4_socket_connect"),
        ("enet_socket_send", "enet_v4_socket_send"),
        ("enet_socket_receive", "enet_v4_socket_receive"),
        ("enet_socket_destroy", "enet_v4_socket_destroy"),
        ("enet_address_set_host_ip", "enet_v4_address_set_host_ip"),
        ("enet_address_set_host", "enet_v4_address_set_host"),
        ("enet_address_get_host_ip", "enet_v4_address_get_host_ip"),
        ("enet_address_get_host", "enet_v4_address_get_host"),
    ] {
        enet_v4_build.define(orig, Some(renamed));
    }
    if os == "windows" {
        enet_v4_build.file("third_party/brawlonline/enet/enet/win32.c");
        println!("cargo:rustc-link-lib=ws2_32");
        println!("cargo:rustc-link-lib=winmm");
    } else {
        enet_v4_build.file("third_party/brawlonline/enet/enet/unix.c");
    }
    // Compile `enet` before `enet_v4` so link order resolves enet_ipv6 -> enet_v4_*.
    enet_build.compile("enet");
    enet_v4_build.compile("enet_v4");

    let out_path = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap());

    let mut retroachievements_builder = bindgen::Builder::default()
        .header("retroachievements/retroachievements.h")
        .allowlist_function("ra_init_client")
        .allowlist_function("ra_welcome")
        .allowlist_function("ra_shutdown_client")
        .allowlist_function("ra_get_hardcore")
        .allowlist_function("ra_load_game")
        .allowlist_function("ra_unload_game")
        .allowlist_function("ra_set_rdram")
        .allowlist_function("ra_do_frame")
        .allowlist_function("ra_do_idle")
        .allowlist_function("ra_http_callback")
        .allowlist_function("ra_login_user")
        .allowlist_function("ra_login_token_user")
        .allowlist_function("ra_state_size")
        .allowlist_function("ra_save_state")
        .allowlist_function("ra_load_state")
        .allowlist_function("ra_get_rich_presence");

    if cfg!(feature = "gui") {
        retroachievements_builder = retroachievements_builder
            .allowlist_function("ra_logout_user")
            .allowlist_function("ra_get_username");
    }

    let retroachievements_bindings = retroachievements_builder
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("Unable to generate bindings");

    retroachievements_bindings
        .write_to_file(out_path.join("retroachievements_bindings.rs"))
        .expect("Couldn't write bindings!");

    let parallel_bindings = bindgen::Builder::default()
        .header("parallel-rdp/interface.hpp")
        .allowlist_function("rdp_init")
        .allowlist_function("rdp_close")
        .allowlist_function("rdp_set_vi_register")
        .allowlist_function("rdp_update_screen")
        .allowlist_function("rdp_render_frame")
        .allowlist_function("rdp_process_commands")
        .allowlist_function("rdp_translate_busy_until")
        .allowlist_function("rdp_onscreen_message")
        .allowlist_function("rdp_check_callback")
        .allowlist_function("rdp_check_rdram")
        .allowlist_function("rdp_state_size")
        .allowlist_function("rdp_save_state")
        .allowlist_function("rdp_load_state")
        .allowlist_function("rdp_idle")
        .allowlist_function("rdp_set_fps")
        .allowlist_function("rdp_set_rollback_hud")
        .allowlist_function("rdp_set_initial_pipeline_cache")
        .allowlist_function("rdp_get_pipeline_cache_size")
        .allowlist_function("rdp_get_pipeline_cache_data")
        .allowlist_function("rdp_set_resimulating")
        .allowlist_function("rdp_save_timing_state")
        .allowlist_function("rdp_load_timing_state")
        .allowlist_function("get_joystick_event")
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("Unable to generate bindings");

    parallel_bindings
        .write_to_file(out_path.join("parallel_bindings.rs"))
        .expect("Couldn't write bindings!");

    let gekkonet_bindings = bindgen::Builder::default()
        .header("third_party/gekkonet/GekkoLib/include/gekkonet.h")
        .clang_arg("-DGEKKONET_STATIC")
        .clang_arg("-DGEKKONET_NO_ASIO")
        .allowlist_function("gekko_.*")
        .allowlist_type("Gekko.*")
        .prepend_enum_name(false)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("Unable to generate gekkonet bindings");
    gekkonet_bindings
        .write_to_file(out_path.join("gekkonet_bindings.rs"))
        .expect("Couldn't write gekkonet bindings!");

    let enet_bindings = bindgen::Builder::default()
        .header("third_party/brawlonline/enet/ipv6/enet_ipv6.h")
        .clang_arg("-Ithird_party/brawlonline/enet/enet/include")
        .clang_arg("-Ithird_party/brawlonline/enet/ipv6")
        .clang_arg("-DENET_BRAWL_IPV6=1")
        .allowlist_function("enet_.*")
        .allowlist_type("ENet.*")
        .allowlist_var("ENET_.*")
        .prepend_enum_name(false)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("Unable to generate enet bindings");
    enet_bindings
        .write_to_file(out_path.join("enet_bindings.rs"))
        .expect("Couldn't write enet bindings!");

    if arch == "aarch64" {
        let simd_bindings = bindgen::Builder::default()
            .header("src/compat/sse2neon/sse2neon.h")
            .allowlist_function("_mm_setzero_si128")
            .allowlist_function("_mm_set_epi8")
            .allowlist_function("_mm_movemask_epi8")
            .allowlist_function("_mm_shuffle_epi8")
            .allowlist_function("_mm_packs_epi16")
            .allowlist_function("_mm_set_epi16")
            .allowlist_function("_mm_cmpeq_epi8")
            .allowlist_function("_mm_and_si128")
            .allowlist_function("_mm_set1_epi8")
            .allowlist_function("_mm_mullo_epi16")
            .allowlist_function("_mm_cmpeq_epi16")
            .allowlist_function("_mm_add_epi16")
            .allowlist_function("_mm_slli_epi16")
            .allowlist_function("_mm_mulhi_epi16")
            .allowlist_function("_mm_srai_epi16")
            .allowlist_function("_mm_andnot_si128")
            .allowlist_function("_mm_or_si128")
            .allowlist_function("_mm_mulhi_epu16")
            .allowlist_function("_mm_sub_epi16")
            .allowlist_function("_mm_unpacklo_epi16")
            .allowlist_function("_mm_unpackhi_epi16")
            .allowlist_function("_mm_packs_epi32")
            .allowlist_function("_mm_adds_epu16")
            .allowlist_function("_mm_cmpgt_epi16")
            .allowlist_function("_mm_blendv_epi8")
            .allowlist_function("_mm_min_epi16")
            .allowlist_function("_mm_max_epi16")
            .allowlist_function("_mm_subs_epi16")
            .allowlist_function("_mm_adds_epi16")
            .allowlist_function("_mm_xor_si128")
            .allowlist_function("_mm_cmplt_epi16")
            .allowlist_function("_mm_subs_epu16")
            .allowlist_function("_mm_set1_epi32")
            .allowlist_function("_mm_set1_epi16")
            .blocklist_type("__m128i")
            .blocklist_type("int64x2_t")
            .wrap_static_fns(true)
            .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
            .generate()
            .expect("Unable to generate bindings");

        simd_bindings
            .write_to_file(out_path.join("simd_bindings.rs"))
            .expect("Couldn't write bindings!");

        simd_build
            .std("c17")
            .flag("-D_POSIX_C_SOURCE=200112L")
            .flag("-DSSE2NEON_SUPPRESS_WARNINGS")
            .file("src/compat/aarch64.c")
            .file(std::env::temp_dir().join("bindgen").join("extern.c"))
            .include(".")
            .compile("simd");
    }

    let mut git_output = std::process::Command::new("git");
    git_output.args(["describe", "--dirty"]);

    let git_describe = if let Ok(git_output) = git_output.output()
        && git_output.status.success()
    {
        String::from_utf8(git_output.stdout).unwrap()
    } else if let Ok(git_output) = git_output.args(["--always"]).output()
        && git_output.status.success()
    {
        format!(
            "v{}-{}",
            env!("CARGO_PKG_VERSION"),
            String::from_utf8(git_output.stdout).unwrap()
        )
    } else {
        panic!("Failed to get git describe");
    };
    println!("cargo:rustc-env=GIT_DESCRIBE={git_describe}");

    println!("cargo:rerun-if-env-changed=NETPLAY_ID");
    let netplay_id = std::env::var("NETPLAY_ID").unwrap_or("gopher64".to_string());
    println!("cargo:rustc-env=NETPLAY_ID={netplay_id}");

    println!("cargo:rerun-if-env-changed=RA_HARDCORE");
    println!("cargo:rustc-check-cfg=cfg(ra_hardcore_enabled)");
    if let Ok(ra_hardcore) = std::env::var("RA_HARDCORE")
        && ra_hardcore.to_lowercase() == "true"
    {
        println!("cargo:rustc-cfg=ra_hardcore_enabled");
    }
}
