# Rust Forge

Rust Forge makes 3D models from code, on the GPU, and is built for AI agents.

An agent writes a model as one GLSL signed-distance file. Forge then does the rest:

- Renders a 9-view preview sheet in under a second.
- Checks the geometry.
- Returns exact surface points for placing parts.
- Exports game-ready `.glb` files with baked PBR textures.
- Hands the model to Blender for rigging when needed.

The goal is static modeling and texturing as good as Blender, or better, with much faster iteration.

![Helmet: Forge (left) and Blender (right), same agent and brief](docs/images/helmet_vs_blender.png)

| | Forge | Blender, driven by the same agent |
|---|---|---|
| One preview round | 0.25 to 0.75 s | 33 to 214 s |
| Helmet quality, 2 blind judges | 32.0 / 45 | 31.5 / 45 |

These numbers come from single runs. Read [docs/BLENDER_GAPS.md](docs/BLENDER_GAPS.md) for what Forge cannot do yet.

## Requirements

- A GPU and driver with OpenGL 4.6. A recent NVIDIA, AMD or Intel driver works.
- Linux, or Windows 10 or 11. macOS is not supported.
- Rust 1.85 or later, to build from source.
- Blender (tested with 5.2), only for `forge handoff`.

The Windows build is tested only under Wine so far.

## Build

```sh
git clone https://github.com/WhiteEagle-12/rust-forge
cd rust-forge/forge-rs
cargo build --release
```

Prebuilt Linux and Windows binaries are on the [Releases](https://github.com/WhiteEagle-12/rust-forge/releases) page. Put the binary in `forge-rs/target/release/`, so that it finds `lib/` by itself.

## Try it

```sh
F=forge-rs/target/release/forge
$F check examples/raygun/model.glsl                     # compile and check (free, < 2 s)
$F preview examples/raygun/model.glsl                   # 9-view sheet in examples/raygun/rounds/001/
$F probe examples/raygun/model.glsl --drop 0,0          # exact surface point under (x, z)
$F game examples/raygun/model.glsl -o raygun.glb             # triangle count set by the shape
$F handoff examples/raygun/model.glsl -o raygun.blend   # needs Blender
```

The first command starts a GPU daemon in the background, which keeps the shaders loaded. It stops itself after 30 minutes with no use. Use `forge stop` to stop it now. Use `--no-daemon` to run each command in its own process.

| Setting | Effect |
|---|---|
| `FORGE_LIB` | Uses another GLSL library folder |
| `FORGE_GPU=N` | Picks the EGL device (Linux only) |
| `FORGE_BLENDER` | Sets the path to the Blender program |

## Write a model

```glsl
// @part 1 body
const vec3 BOUNDS_MIN = vec3(-0.1, -0.01, -0.1);
const vec3 BOUNDS_MAX = vec3( 0.1,  0.20,  0.1);

Field map(vec3 p) {
    Material steel = withPart(mSteel(), 1.0);
    float d = sdRoundBox(p - vec3(0.0, 0.09, 0.0), vec3(0.06, 0.08, 0.06), 0.01);
    return F(d, steel);
}
```

Y is up, +Z is the front, and units are metres. Read these:

- [docs/GUIDE.md](docs/GUIDE.md): commands, the model file, and how to get a good model.
- [docs/REFERENCE.md](docs/REFERENCE.md): every shape, operator, material and bump helper.
- [examples/](examples/): a ray gun, a diving helmet, a fox, glass and finish tests.

## Use it with an agent

[skill/rust-forge/SKILL.md](skill/rust-forge/SKILL.md) is an agent skill. To install it:

1. Copy it to your agent's skills folder. For Claude Code, the folder is `~/.claude/skills/rust-forge/`.
2. Replace `FORGE_ROOT` with the absolute path of this repo.

## What Blender still does better

Read [docs/BLENDER_GAPS.md](docs/BLENDER_GAPS.md). It covers the following:

- Gaps in modeling and texturing, ordered by priority.
- Quality risks, each labelled measured, seen once or expected.
- A plan to close them.

## License

MIT. See [NOTICE.md](NOTICE.md) for third-party code.
