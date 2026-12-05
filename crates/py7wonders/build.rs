//! Lets plain `cargo build`/`clippy --workspace` link the cdylib on macOS
//! (`-undefined dynamic_lookup`); maturin handles this on its own.
fn main() {
    pyo3_build_config::add_extension_module_link_args();
}
