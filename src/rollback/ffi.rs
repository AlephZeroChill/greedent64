//! Raw FFI bindings to vendored BrawlOnline `GekkoLib` and `ENet` (with `ENET_BRAWL_IPV6=1`).

#[allow(
    dead_code,
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    clippy::all
)]
pub mod gekko {
    include!(concat!(env!("OUT_DIR"), "/gekkonet_bindings.rs"));
}

#[allow(
    dead_code,
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    clippy::all
)]
pub mod enet {
    include!(concat!(env!("OUT_DIR"), "/enet_bindings.rs"));
}
