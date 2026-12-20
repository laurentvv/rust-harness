//! Build script: embeds the application icon into the Windows executable so
//! Explorer, the taskbar and shortcuts show it without runtime work.

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let ico = std::path::Path::new("assets").join("app_icon.ico");
        println!("cargo:rerun-if-changed={}", ico.display());
        if let Err(e) = winresource::WindowsResource::new()
            .set_icon(&ico.to_string_lossy())
            .compile()
        {
            // Never fail the build over cosmetics: report and continue.
            println!("cargo:warning=icon embedding skipped: {e}");
        }
    }
}
