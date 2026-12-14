pub mod bake;
pub mod check;
pub mod daemon;
pub mod dual_contour;
pub mod gl_raw;
pub mod glb;
pub mod gpu;
#[cfg(windows)]
pub mod wgl;
pub mod mesh_types;
pub mod multiproj;
pub mod preview;
pub mod remesh;
pub mod shaders;

/// `fs::canonicalize` without the `\\?\` prefix Windows adds to drive paths,
/// so printed paths and paths passed to Blender stay plain.
pub fn canonical(p: &std::path::Path) -> std::io::Result<std::path::PathBuf> {
    let c = std::fs::canonicalize(p)?;
    #[cfg(windows)]
    if let Some(s) = c.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        if s.as_bytes().get(1) == Some(&b':') {
            return Ok(std::path::PathBuf::from(s));
        }
    }
    Ok(c)
}
