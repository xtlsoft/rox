//! Records the build profile and target triple for `rox --version`.

fn main() {
    let profile = std::env::var("PROFILE").unwrap_or_else(|_| "unknown".into());
    let target = std::env::var("TARGET").unwrap_or_else(|_| "unknown".into());
    println!("cargo:rustc-env=ROX_BUILD_PROFILE={profile}");
    println!("cargo:rustc-env=ROX_BUILD_TARGET={target}");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=ROX_BUILD_ID");
    if let Ok(id) = std::env::var("ROX_BUILD_ID")
        && !id.is_empty()
    {
        println!("cargo:rustc-env=ROX_BUILD_ID={id}");
    }
}
