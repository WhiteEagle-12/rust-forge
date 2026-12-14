//! Forge v2 (Rust): ultra-fast GPU SDF modeling, checking, previewing, and adaptive game-ready GLB export.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use forge::daemon::{execute_request, send_to_daemon, serve_daemon, AtlasMode, Quality, Request};
use forge::gpu::GpuEngine;
use std::path::{Path, PathBuf};
use std::process;

#[derive(Parser)]
#[command(name = "forge", version, about = "Write a 3D model as one GLSL file, then preview, check and export it on the GPU.")]
struct Cli {
    /// Disable persistent GPU daemon and run in-process
    #[arg(long, global = true)]
    no_daemon: bool,

    /// Path to lib/ folder containing crane_sdf.glsl and forge.glsl
    #[arg(long, global = true)]
    lib: Option<PathBuf>,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Compile the model and run geometry checks (prints text only)
    Check {
        model: PathBuf,
        #[arg(long, default_value_t = 192)]
        res: usize,
        /// Grid size of the mesh used to count separate pieces (0 = skip the mesh test)
        #[arg(long, default_value_t = 512)]
        mesh_res: usize,
    },
    /// Check the model, render a labelled 9-view sheet, and save the round
    Preview {
        model: PathBuf,
        #[arg(long, default_value_t = 800)]
        size: u32,
        #[arg(long, default_value_t = 4)]
        samples: u32,
        /// Extra close-up centred on X,Y,Z,RADIUS[,AZ,EL]; repeat for more (supports negative values!)
        #[arg(long, allow_hyphen_values = true)]
        close: Vec<String>,
    },
    /// Render one image
    View {
        model: PathBuf,
        /// Output PNG path (writes directly to this path if provided, else rounds/NNN/view.png)
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = 35.0, allow_hyphen_values = true)]
        az: f32,
        #[arg(long, default_value_t = 18.0, allow_hyphen_values = true)]
        el: f32,
        #[arg(long, allow_hyphen_values = true)]
        at: Option<String>,
        #[arg(long, default_value = "beauty")]
        mode: String,
        #[arg(long, default_value_t = 1000)]
        size: u32,
        /// Non-square resolution WxH (e.g. 1024x768), overrides --size
        #[arg(long)]
        res: Option<String>,
        /// Vertical field of view in degrees (default 30)
        #[arg(long, default_value_t = 30.0)]
        fov: f32,
        /// 35mm-sensor focal length in mm (e.g. 50), overrides --fov with exact Blender sensor fit
        #[arg(long)]
        lens: Option<f32>,
        /// Framing sphere distance multiplier (default 1.12; 0.80 matches tight rig framing)
        #[arg(long, default_value_t = 1.12)]
        margin: f32,
        #[arg(long, default_value_t = 6)]
        samples: u32,
        #[arg(long, default_value = "z")]
        axis: String,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        offset: f32,
        /// Lighting preset: studio (default 5-softbox) or outdoor (warm sun + blue sky + ground)
        #[arg(long, default_value = "studio")]
        light: String,
        /// Outdoor sun direction AZ,EL in degrees (default 75,40)
        #[arg(long, allow_hyphen_values = true)]
        sun: Option<String>,
        /// Outdoor linear ground albedo R,G,B (default 0.07,0.075,0.065)
        #[arg(long)]
        ground_color: Option<String>,
        /// Tone map: standard, filmic, or agx (default: standard in studio, agx in outdoor)
        #[arg(long)]
        tonemap: Option<String>,
        /// Optional reference PNG: also writes a side-by-side <stem>_cmp.png comparison image
        #[arg(long)]
        compare: Option<PathBuf>,
    },
    /// Export an adaptive, part-preserving low-poly GLB with MikkTSpace UVs and baked PBR textures
    Game {
        model: PathBuf,
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Exact triangle count (0 = keep the full mesh). Without it, --quality sets the count
        #[arg(long)]
        tris: Option<usize>,
        /// Shape detail for how close the model is seen. Picks the triangle count from the model's size and shape
        #[arg(long, value_enum, default_value_t = Quality::Prop)]
        quality: Quality,
        /// Baked PBR texture resolution (2048 or 4096)
        #[arg(long, default_value_t = 2048)]
        tex: u32,
        /// Sparse dual-contouring source grid resolution (default: 640 for hero, 512 otherwise)
        #[arg(long)]
        res: Option<usize>,
        /// Also save PNG texture maps next to the GLB
        #[arg(long)]
        maps: bool,
        /// Hard-edge normal split angle in degrees
        #[arg(long, default_value_t = 40.0)]
        split_angle: f32,
        /// Comma-separated LOD triangle budgets (e.g. 60000,20000,5000 -> writes _lod0/1/2.glb)
        #[arg(long, value_delimiter = ',')]
        lods: Vec<usize>,
        /// Also export a quad-dominant .obj + .mtl + PBR maps alongside the GLB
        #[arg(long)]
        quads: bool,
        /// Bind external PNG/JPEG decal/heightmap slot (e.g. --decal 0=crest.png); repeat up to 12
        #[arg(long)]
        decal: Vec<String>,
        /// Largest shape error in mm, in place of --quality. Forge uses as few triangles as this allows, up to --tris
        #[arg(long, default_value_t = 0.0)]
        max_error: f32,
        /// UV atlas layout: auto (per-part on large multi-part assets), single, or part
        #[arg(long, value_enum, default_value_t = AtlasMode::Auto)]
        atlas: AtlasMode,
        /// True geometric silhouette displacement from bump() before decimation (scale multiplier, e.g. 1.0)
        #[arg(long, default_value_t = 0.0)]
        displace: f32,
        /// Multiply analytic ambient occlusion into base_color (0.0..1.0) for renderers that ignore glTF occlusionTexture
        #[arg(long, default_value_t = 0.0)]
        bake_ao: f32,
        /// Export glass with alphaMode=BLEND RGBA fallback instead of KHR_materials_transmission
        #[arg(long)]
        alpha_glass: bool,
    },
    /// Export clean mesh + PBR maps and save a rigging-ready Blender .blend file in one command
    Handoff {
        model: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        /// Exact triangle count (0 = keep the full mesh). Without it, --quality sets the count
        #[arg(long)]
        tris: Option<usize>,
        /// Shape detail for how close the model is seen. Picks the triangle count from the model's size and shape
        #[arg(long, value_enum, default_value_t = Quality::Prop)]
        quality: Quality,
        #[arg(long, default_value_t = 2048)]
        tex: u32,
        #[arg(long)]
        res: Option<usize>,
        /// Use quad-dominant pairing (.obj) when importing into Blender
        #[arg(long)]
        quads: bool,
        /// Optional Blender Quadriflow target quad face count (0 = skip Quadriflow)
        #[arg(long, default_value_t = 0)]
        quadriflow: usize,
        #[arg(long)]
        decal: Vec<String>,
        /// Largest shape error in mm, in place of --quality. Forge uses as few triangles as this allows, up to --tris
        #[arg(long, default_value_t = 0.0)]
        max_error: f32,
        /// UV atlas layout: auto, single, or part
        #[arg(long, value_enum, default_value_t = AtlasMode::Auto)]
        atlas: AtlasMode,
        /// True geometric silhouette displacement from bump() before decimation
        #[arg(long, default_value_t = 0.0)]
        displace: f32,
        /// Multiply analytic ambient occlusion into base_color (0.0..1.0)
        #[arg(long, default_value_t = 0.0)]
        bake_ao: f32,
        /// Export glass with alphaMode=BLEND RGBA fallback
        #[arg(long)]
        alpha_glass: bool,
    },
    /// Query exact surface coordinates, normals, distances and part IDs (~10 ms, zero guesswork!)
    Probe {
        model: PathBuf,
        /// Drop a vertical ray from above at X,Z -> returns exact surface (x,y,z), normal and part
        #[arg(long, allow_hyphen_values = true)]
        drop: Vec<String>,
        /// Cast a ray X,Y,Z,DX,DY,DZ -> returns exact surface hit, distance t, normal and part
        #[arg(long, allow_hyphen_values = true)]
        ray: Vec<String>,
        /// Query signed distance, nearest surface point, normal and part at X,Y,Z
        #[arg(long, allow_hyphen_values = true)]
        point: Vec<String>,
    },
    /// Like `game`, with hero quality and 4096 maps
    Mesh {
        model: PathBuf,
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Exact triangle count (0 = keep the full mesh). Without it, --quality sets the count
        #[arg(long)]
        tris: Option<usize>,
        /// Shape detail for how close the model is seen. Picks the triangle count from the model's size and shape
        #[arg(long, value_enum, default_value_t = Quality::Hero)]
        quality: Quality,
        #[arg(long, default_value_t = 4096)]
        tex: u32,
        #[arg(long)]
        res: Option<usize>,
        #[arg(long)]
        maps: bool,
        /// Largest shape error in mm, in place of --quality. Forge uses as few triangles as this allows, up to --tris
        #[arg(long, default_value_t = 0.0)]
        max_error: f32,
        /// UV atlas layout: auto, single, or part
        #[arg(long, value_enum, default_value_t = AtlasMode::Auto)]
        atlas: AtlasMode,
        /// True geometric silhouette displacement from bump() before decimation
        #[arg(long, default_value_t = 0.0)]
        displace: f32,
        /// Multiply analytic ambient occlusion into base_color (0.0..1.0)
        #[arg(long, default_value_t = 0.0)]
        bake_ao: f32,
        /// Export glass with alphaMode=BLEND RGBA fallback
        #[arg(long)]
        alpha_glass: bool,
    },
    /// Render multi-angle solid clay views + float32 depth maps + AI painting grid (from .glsl, .glb, .obj, or .blend)
    ProjectCapture {
        /// Input model (.glsl runs `forge game` first; .glb/.gltf/.obj/.blend runs Blender capture directly)
        input: PathBuf,
        /// Output rig directory (writes rig.json, grid_solid.png, grid_labeled.png, views/)
        #[arg(short, long)]
        out_dir: PathBuf,
        /// Camera rig preset: 5side, 6side, 4side, iso8, or scene
        #[arg(long, default_value = "5side")]
        rig: String,
        /// Per-view solid reference resolution (square pixels)
        #[arg(long, default_value_t = 1024)]
        view_res: u32,
        /// Per-view float32 depth map resolution for Soft-PCF self-occlusion
        #[arg(long, default_value_t = 2048)]
        depth_res: u32,
        /// Framing margin around the silhouette
        #[arg(long, default_value_t = 0.08)]
        margin: f32,
        /// UV preparation mode: preserve, shared, or per-object
        #[arg(long, default_value = "preserve")]
        uv_mode: String,
        /// Limit to meshes inside this Blender collection
        #[arg(long)]
        collection: Option<String>,
        /// Limit to this parent object and mesh descendants
        #[arg(long)]
        root: Option<String>,
        /// Comma-separated mesh object names
        #[arg(long)]
        objects: Option<String>,
        /// Mesh quality when input is .glsl
        #[arg(long, value_enum, default_value_t = Quality::Prop)]
        quality: Quality,
        /// Exact triangle budget when input is .glsl
        #[arg(long)]
        tris: Option<usize>,
        /// UV atlas layout when input is .glsl
        #[arg(long, value_enum, default_value_t = AtlasMode::Single)]
        atlas: AtlasMode,
    },
    /// Project painted multi-angle AI maps (Color, Normal, Roughness, Metallic, Height, Emission) into 4K/8K PBR GLB/Blend
    ProjectBake {
        /// Rig directory created by `forge project-capture`
        rig_dir: PathBuf,
        /// Painted albedo grid PNG or directory of per-view PNGs
        #[arg(long)]
        albedo: PathBuf,
        /// Painted camera-space normal grid PNG or directory
        #[arg(long)]
        normal: Option<PathBuf>,
        /// Painted roughness grid PNG or directory
        #[arg(long)]
        roughness: Option<PathBuf>,
        /// Painted metallic grid PNG or directory
        #[arg(long)]
        metallic: Option<PathBuf>,
        /// Painted height/depth grid PNG or directory
        #[arg(long)]
        height: Option<PathBuf>,
        /// Painted emission grid PNG or directory
        #[arg(long)]
        emission: Option<PathBuf>,
        /// Compositing mode: cosine (studio blend) or sequential (Porter-Duff UNDER, zero ghosting)
        #[arg(long, default_value = "cosine")]
        mode: String,
        /// Optional comma-separated view priority order for sequential mode
        #[arg(long)]
        view_order: Option<String>,
        /// Cosine falloff exponent (cosine mode)
        #[arg(long, default_value_t = 5.0)]
        sharpness: f32,
        /// Output UV texture resolution (e.g. 2048, 4096)
        #[arg(long, default_value_t = 2048)]
        tex: u32,
        /// Supersampling: 2 (2x2 Rotated-Grid SSAA) or 1 (fast)
        #[arg(long, default_value_t = 2)]
        ssaa: u32,
        /// Normal conversion mode: detail (zero-macro-tilt) or direct
        #[arg(long, default_value = "detail")]
        normal_mode: String,
        /// Optional physical roughness remap LO,HI (e.g. 0.25,0.85)
        #[arg(long)]
        rough_range: Option<String>,
        /// Tile alignment: auto or none
        #[arg(long, default_value = "auto")]
        align: String,
        /// Atlas mode: auto, shared, or per-object
        #[arg(long, default_value = "auto")]
        atlas: String,
        /// Output directory for baked PBR PNG maps
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Output textured .glb path
        #[arg(long)]
        out_glb: Option<PathBuf>,
        /// Output wired .blend path
        #[arg(long)]
        out_blend: Option<PathBuf>,
        /// Optional 4-view studio verification PNG
        #[arg(long)]
        preview: Option<PathBuf>,
    },
    /// Run the persistent GPU daemon in the foreground (normally auto-started)
    Daemon,
    /// Stop the running GPU daemon
    Stop,
    /// Ping the GPU daemon and show active GPU
    Status,
}

fn find_lib_dir(cli_lib: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = cli_lib {
        return Ok(forge::canonical(p).unwrap_or_else(|_| p.to_path_buf()));
    }
    if let Ok(env_lib) = std::env::var("FORGE_LIB") {
        let p = PathBuf::from(env_lib);
        if p.join("crane_sdf.glsl").exists() {
            return Ok(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors() {
            let cand = anc.join("lib");
            if cand.join("crane_sdf.glsl").exists() {
                return Ok(cand);
            }
        }
    }
    let cwd_lib = std::env::current_dir()?.join("lib");
    if cwd_lib.join("crane_sdf.glsl").exists() {
        return Ok(cwd_lib);
    }
    anyhow::bail!("Could not locate `lib/crane_sdf.glsl`. Pass --lib PATH or set FORGE_LIB.")
}

fn abs_path(p: &Path) -> Result<PathBuf> {
    if p.is_absolute() {
        Ok(p.to_path_buf())
    } else {
        Ok(std::env::current_dir()?.join(p))
    }
}

fn parse_decals(specs: &[String]) -> Result<Vec<(usize, PathBuf)>> {
    let mut out = Vec::new();
    for s in specs {
        let (k, v) = s
            .split_once('=')
            .ok_or_else(|| anyhow::anyhow!("Invalid --decal `{s}` (expected SLOT=PATH, e.g. 0=crest.png)"))?;
        let slot: usize = k.trim().parse().context("Decal slot must be 0..11")?;
        if slot >= 12 {
            anyhow::bail!("Decal slot {slot} out of range (0..11)");
        }
        out.push((slot, abs_path(Path::new(v.trim()))?));
    }
    Ok(out)
}

fn forced_gpu_from_env() -> Option<usize> {
    std::env::var("FORGE_GPU").ok().and_then(|s| s.parse().ok())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("[ERROR] {e}");
        process::exit(1);
    }
}

fn find_multiproj_script(lib_dir: &Path) -> Result<PathBuf> {
    let script = lib_dir
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("tools")
        .join("multiproj.py");
    if !script.exists() {
        anyhow::bail!("Missing MultiProj script at {}", script.display());
    }
    Ok(script)
}

fn run_blender_multiproj(script: &Path, args: &[String]) -> Result<()> {
    let blender = std::env::var("FORGE_BLENDER").unwrap_or_else(|_| "blender".into());
    let status = process::Command::new(&blender)
        .args(["--background", "--factory-startup", "--python"])
        .arg(script)
        .arg("--")
        .args(args)
        .status()
        .with_context(|| format!("Failed to launch {blender} for MultiProj"))?;
    if !status.success() {
        anyhow::bail!("MultiProj Blender command failed with exit status {status}");
    }
    Ok(())
}

fn dispatch_request(cli_no_daemon: bool, forced_gpu: Option<usize>, req: Request) -> Result<forge::daemon::Response> {
    if cli_no_daemon || std::env::var("FORGE_NO_DAEMON").is_ok() {
        let mut eng = GpuEngine::new(forced_gpu).context("Failed to initialize GPU engine")?;
        Ok(execute_request(&mut eng, req))
    } else {
        match send_to_daemon(forced_gpu, &req, true) {
            Ok(r) => Ok(r),
            Err(_) => {
                let mut eng = GpuEngine::new(forced_gpu)?;
                Ok(execute_request(&mut eng, req))
            }
        }
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let forced_gpu = forced_gpu_from_env();

    match cli.cmd {
        Cmd::Daemon => return serve_daemon(forced_gpu),
        Cmd::Stop => {
            if let Ok(r) = send_to_daemon(forced_gpu, &Request::Shutdown, false) {
                print!("{}", r.stdout);
            } else {
                println!("Daemon is not running.");
            }
            return Ok(());
        }
        Cmd::Status => {
            let r = send_to_daemon(forced_gpu, &Request::Ping, true)?;
            print!("{}", r.stdout);
            process::exit(r.exit_code);
        }
        _ => {}
    }

    let lib_dir = find_lib_dir(cli.lib.as_deref())?;
    match cli.cmd {
        Cmd::ProjectCapture {
            input,
            out_dir,
            rig,
            view_res,
            depth_res,
            margin,
            uv_mode,
            collection,
            root,
            objects,
            quality,
            tris,
            atlas,
        } => {
            let input_abs = abs_path(&input)?;
            let out_abs = abs_path(&out_dir)?;
            std::fs::create_dir_all(&out_abs)?;
            let mesh_input = if input_abs.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("glsl")) {
                let glb = out_abs.join("forge_source.glb");
                let req = Request::Game {
                    model: input_abs,
                    lib_dir: lib_dir.clone(),
                    out: Some(glb.clone()),
                    tris,
                    quality,
                    tex: 512,
                    res: quality.default_res(),
                    maps: false,
                    split_angle: 40.0,
                    lods: Vec::new(),
                    quads: false,
                    decals: Vec::new(),
                    max_error: 0.0,
                    atlas,
                    displace: 0.0,
                    bake_ao: 0.0,
                    alpha_glass: false,
                };
                let resp = dispatch_request(cli.no_daemon, forced_gpu, req)?;
                print!("{}", resp.stdout);
                if resp.exit_code != 0 {
                    process::exit(resp.exit_code);
                }
                glb
            } else {
                input_abs
            };
            let script = find_multiproj_script(&lib_dir)?;
            let mut bargs = vec![
                "capture".into(),
                "--in".into(),
                mesh_input.display().to_string(),
                "--out-dir".into(),
                out_abs.display().to_string(),
                "--rig".into(),
                rig,
                "--view-res".into(),
                view_res.to_string(),
                "--depth-res".into(),
                depth_res.to_string(),
                "--margin".into(),
                margin.to_string(),
                "--uv-mode".into(),
                uv_mode,
            ];
            if let Some(c) = collection {
                bargs.extend(["--collection".into(), c]);
            }
            if let Some(r) = root {
                bargs.extend(["--root".into(), r]);
            }
            if let Some(o) = objects {
                bargs.extend(["--objects".into(), o]);
            }
            return run_blender_multiproj(&script, &bargs);
        }
        Cmd::ProjectBake {
            rig_dir,
            albedo,
            normal,
            roughness,
            metallic,
            height,
            emission,
            mode,
            view_order,
            sharpness,
            tex,
            ssaa,
            normal_mode,
            rough_range,
            align,
            atlas,
            out_dir,
            out_glb,
            out_blend,
            preview,
        } => {
            let rig_abs = abs_path(&rig_dir)?;
            let parsed_rough = if let Some(ref rr) = rough_range {
                let (lo, hi) = rr
                    .split_once(',')
                    .ok_or_else(|| anyhow::anyhow!("Invalid --rough-range `{rr}` (expected LO,HI)"))?;
                Some((lo.trim().parse::<f32>()?, hi.trim().parse::<f32>()?))
            } else {
                None
            };

            // Use the native parallel Rust baker by default whenever mesh_cache.bin is present.
            if rig_abs.join("mesh_cache.bin").exists() {
                let cfg = forge::multiproj::BakeConfig {
                    rig_dir: rig_abs.clone(),
                    albedo: abs_path(&albedo)?,
                    normal: normal.as_deref().map(abs_path).transpose()?,
                    roughness: roughness.as_deref().map(abs_path).transpose()?,
                    metallic: metallic.as_deref().map(abs_path).transpose()?,
                    height: height.as_deref().map(abs_path).transpose()?,
                    emission: emission.as_deref().map(abs_path).transpose()?,
                    mode,
                    view_order,
                    sharpness,
                    tex: tex as usize,
                    ssaa: ssaa as usize,
                    pcf_radius: 1.5,
                    depth_bias: 0.004,
                    normal_mode,
                    normal_detail_sigma: 14.0,
                    rough_range: parsed_rough,
                    align,
                    atlas,
                    dilate: 16,
                    out_dir: out_dir.as_deref().map(abs_path).transpose()?,
                };
                let manifest = forge::multiproj::run_bake(&cfg)?;
                if out_glb.is_some() || out_blend.is_some() || preview.is_some() {
                    let script = find_multiproj_script(&lib_dir)?;
                    let mut pargs = vec![
                        "pack".into(),
                        "--rig-dir".into(),
                        rig_abs.display().to_string(),
                        "--manifest".into(),
                        manifest.display().to_string(),
                    ];
                    if let Some(p) = out_glb {
                        pargs.extend(["--out-glb".into(), abs_path(&p)?.display().to_string()]);
                    }
                    if let Some(p) = out_blend {
                        pargs.extend(["--out-blend".into(), abs_path(&p)?.display().to_string()]);
                    }
                    if let Some(p) = preview {
                        pargs.extend(["--preview".into(), abs_path(&p)?.display().to_string()]);
                    }
                    run_blender_multiproj(&script, &pargs)?;
                }
                return Ok(());
            }

            // Fallback to Python baker for legacy rig directories without mesh_cache.bin.
            let script = find_multiproj_script(&lib_dir)?;
            let mut bargs = vec![
                "bake".into(),
                "--rig-dir".into(),
                rig_abs.display().to_string(),
                "--albedo".into(),
                abs_path(&albedo)?.display().to_string(),
                "--mode".into(),
                mode,
                "--sharpness".into(),
                sharpness.to_string(),
                "--tex".into(),
                tex.to_string(),
                "--ssaa".into(),
                ssaa.to_string(),
                "--normal-mode".into(),
                normal_mode,
                "--align".into(),
                align,
                "--atlas".into(),
                atlas,
            ];
            if let Some(p) = normal {
                bargs.extend(["--normal".into(), abs_path(&p)?.display().to_string()]);
            }
            if let Some(p) = roughness {
                bargs.extend(["--roughness".into(), abs_path(&p)?.display().to_string()]);
            }
            if let Some(p) = metallic {
                bargs.extend(["--metallic".into(), abs_path(&p)?.display().to_string()]);
            }
            if let Some(p) = height {
                bargs.extend(["--height".into(), abs_path(&p)?.display().to_string()]);
            }
            if let Some(p) = emission {
                bargs.extend(["--emission".into(), abs_path(&p)?.display().to_string()]);
            }
            if let Some(vo) = view_order {
                bargs.extend(["--view-order".into(), vo]);
            }
            if let Some((lo, hi)) = parsed_rough {
                bargs.extend(["--rough-range".into(), lo.to_string(), hi.to_string()]);
            }
            if let Some(p) = out_dir {
                bargs.extend(["--out-dir".into(), abs_path(&p)?.display().to_string()]);
            }
            if let Some(p) = out_glb {
                bargs.extend(["--out-glb".into(), abs_path(&p)?.display().to_string()]);
            }
            if let Some(p) = out_blend {
                bargs.extend(["--out-blend".into(), abs_path(&p)?.display().to_string()]);
            }
            if let Some(p) = preview {
                bargs.extend(["--preview".into(), abs_path(&p)?.display().to_string()]);
            }
            return run_blender_multiproj(&script, &bargs);
        }
        _ => {}
    }

    let req = match cli.cmd {
        Cmd::Check { model, res, mesh_res } => Request::Check {
            model: abs_path(&model)?,
            lib_dir,
            res,
            mesh_res,
        },
        Cmd::Preview { model, size, samples, close } => Request::Preview {
            model: abs_path(&model)?,
            lib_dir,
            size,
            samples,
            close,
        },
        Cmd::View { model, out, az, el, at, mode, size, res, fov, lens, margin, samples, axis, offset, light, sun, ground_color, tonemap, compare } => {
            let (width, height) = if let Some(ref rs) = res {
                let (ws, hs) = rs
                    .split_once('x')
                    .or_else(|| rs.split_once('X'))
                    .ok_or_else(|| anyhow::anyhow!("Invalid --res `{rs}` (expected WxH, e.g. 1024x768)"))?;
                (ws.trim().parse::<u32>()?, hs.trim().parse::<u32>()?)
            } else {
                (size, size)
            };
            Request::View {
                model: abs_path(&model)?,
                lib_dir,
                out: out.as_deref().map(abs_path).transpose()?,
                az,
                el,
                at,
                mode,
                width,
                height,
                fov,
                lens,
                margin,
                samples,
                axis,
                offset,
                light,
                sun,
                ground_color,
                tonemap,
                compare: compare.as_deref().map(abs_path).transpose()?,
            }
        }
        Cmd::Game { model, out, tris, quality, tex, res, maps, split_angle, lods, quads, decal, max_error, atlas, displace, bake_ao, alpha_glass } => Request::Game {
            model: abs_path(&model)?,
            lib_dir,
            out: out.as_deref().map(abs_path).transpose()?,
            tris,
            quality,
            tex,
            res: res.unwrap_or_else(|| quality.default_res()),
            maps,
            split_angle,
            lods,
            quads,
            decals: parse_decals(&decal)?,
            max_error,
            atlas,
            displace,
            bake_ao,
            alpha_glass,
        },
        Cmd::Mesh { model, out, tris, quality, tex, res, maps, max_error, atlas, displace, bake_ao, alpha_glass } => Request::Game {
            model: abs_path(&model)?,
            lib_dir,
            out: out.as_deref().map(abs_path).transpose()?,
            tris,
            quality,
            tex,
            res: res.unwrap_or_else(|| quality.default_res()),
            maps,
            split_angle: 40.0,
            lods: Vec::new(),
            quads: false,
            decals: Vec::new(),
            max_error,
            atlas,
            displace,
            bake_ao,
            alpha_glass,
        },
        Cmd::Handoff { model, out, tris, quality, tex, res, quads, quadriflow, decal, max_error, atlas, displace, bake_ao, alpha_glass } => Request::Handoff {
            model: abs_path(&model)?,
            lib_dir,
            out: abs_path(&out)?,
            tris,
            quality,
            tex,
            res: res.unwrap_or_else(|| quality.default_res()),
            quads,
            quadriflow,
            decals: parse_decals(&decal)?,
            max_error,
            atlas,
            displace,
            bake_ao,
            alpha_glass,
        },
        Cmd::Probe { model, drop, ray, point } => Request::Probe {
            model: abs_path(&model)?,
            lib_dir,
            drops: drop,
            rays: ray,
            points: point,
        },
        Cmd::Daemon | Cmd::Stop | Cmd::Status | Cmd::ProjectCapture { .. } | Cmd::ProjectBake { .. } => unreachable!(),
    };

    let resp = dispatch_request(cli.no_daemon, forced_gpu, req)?;

    print!("{}", resp.stdout);
    process::exit(resp.exit_code);
}
