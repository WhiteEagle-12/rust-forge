#!/usr/bin/env python3
"""MultiProj — Headless Blender 5.x Multi-Angle AI Texture Projection & Perception Baker.

Designed for Nano Banana 3, Rust Forge, Forge-PBR, and Splatbox pipelines.

Usage:
  1) Render solid clay reference views + exact float32 depth maps + packed multi-view grid:
     blender --background --factory-startup --python tools/multiproj.py -- capture \
       --in model.glb --out-dir work/proj --rig 5side --view-res 1024 --depth-res 2048

  2) Paint grid_solid.png (or individual views) with Nano Banana 3 for Albedo, Camera-Space Normal,
     Roughness (plus optional Metallic, Height, Emission).

  3) Project and bake unified 4K/8K PBR maps + textured GLB + wired .blend:
     blender --background --factory-startup --python tools/multiproj.py -- bake \
       --rig-dir work/proj --albedo grid_albedo.png \
       [--normal grid_normal.png] [--roughness grid_rough.png] \
       [--mode cosine|sequential] [--tex 4096] \
       --out-glb textured.glb --out-blend textured.blend --preview preview.png
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import bpy
import bmesh
import numpy as np
import OpenEXR
from mathutils import Matrix, Vector
from PIL import Image, ImageDraw, ImageFilter

# 2x2 Rotated-Grid Supersampling (RGSS) sub-texel offsets in texel space.
RGSS_OFFSETS = (
    (-0.375, -0.125),
    (0.125, -0.375),
    (0.375, 0.125),
    (-0.125, 0.375),
)

# 5-tap rotated Soft-PCF offsets in depth-map pixel space.
PCF_OFFSETS = (
    (0.0, 0.0),
    (-0.85, -0.35),
    (0.35, -0.85),
    (0.85, 0.35),
    (-0.35, 0.85),
)

BG_RGB = (30, 34, 41)  # Neutral dark slate #1E2229 for clean AI silhouette separation.


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="multiproj.py")
    sub = ap.add_subparsers(dest="cmd", required=True)

    cap = sub.add_parser("capture", help="Render multi-angle solid views, depth maps, and packed AI grid")
    cap.add_argument("--in", dest="inp", type=Path, required=True, help="Input .glb, .gltf, .obj, or .blend")
    cap.add_argument("--out-dir", type=Path, required=True, help="Output project folder for rig.json and views")
    cap.add_argument("--rig", choices=["5side", "6side", "4side", "iso8", "scene"], default="5side")
    cap.add_argument("--view-res", type=int, default=1024, help="Per-view reference render resolution (square)")
    cap.add_argument("--depth-res", type=int, default=2048, help="Per-view float32 depth map resolution for Soft-PCF")
    cap.add_argument("--margin", type=float, default=0.08, help="Framing margin fraction around silhouette")
    cap.add_argument("--samples", type=int, default=16, help="Cycles samples for solid clay cavity reference")
    cap.add_argument("--uv-mode", choices=["preserve", "shared", "per-object"], default="preserve")
    cap.add_argument("--collection", type=str, default=None, help="Limit to meshes in this collection")
    cap.add_argument("--root", type=str, default=None, help="Limit to this parent object and descendants")
    cap.add_argument("--objects", type=str, default=None, help="Comma-separated mesh object names")

    bk = sub.add_parser("bake", help="Project painted multi-angle maps onto UV atlas and export PBR GLB/Blend")
    bk.add_argument("--rig-dir", type=Path, required=True, help="Directory produced by `capture` (contains rig.json)")
    bk.add_argument("--albedo", type=Path, required=True, help="Painted grid PNG or directory of per-view PNGs")
    bk.add_argument("--normal", type=Path, default=None, help="Camera-space normal grid PNG or directory")
    bk.add_argument("--roughness", type=Path, default=None, help="Roughness grid PNG or directory")
    bk.add_argument("--metallic", type=Path, default=None, help="Metallic grid PNG or directory")
    bk.add_argument("--height", type=Path, default=None, help="Height/depth grid PNG or directory")
    bk.add_argument("--emission", type=Path, default=None, help="Emission grid PNG or directory")
    bk.add_argument("--mode", choices=["cosine", "sequential"], default="cosine",
                    help="cosine = smooth studio blend; sequential = Porter-Duff UNDER (zero ghosting)")
    bk.add_argument("--view-order", type=str, default=None,
                    help="Optional comma-separated camera priority order for sequential mode")
    bk.add_argument("--sharpness", type=float, default=5.0, help="Cosine falloff exponent (default 5.0)")
    bk.add_argument("--tex", type=int, default=2048, help="Baked UV atlas resolution (e.g. 2048, 4096)")
    bk.add_argument("--ssaa", type=int, choices=[1, 2], default=2, help="2 = 2x2 Rotated-Grid SSAA, 1 = fast")
    bk.add_argument("--pcf-radius", type=float, default=1.5, help="Soft-PCF depth kernel radius in depth pixels")
    bk.add_argument("--depth-bias", type=float, default=0.004, help="Self-occlusion depth bias fraction of bbox diag")
    bk.add_argument("--normal-mode", choices=["detail", "direct"], default="detail",
                    help="detail = zero-macro-tilt detail transfer; direct = raw camera-space normal")
    bk.add_argument("--normal-detail-sigma", type=float, default=14.0,
                    help="Gaussian blur radius (px) for zero-macro-tilt detail extraction")
    bk.add_argument("--rough-range", nargs=2, type=float, default=None, metavar=("LO", "HI"),
                    help="Optional physical roughness remap [lo, hi]")
    bk.add_argument("--align", choices=["auto", "none"], default="auto",
                    help="Silhouette bounding-box alignment to absorb minor AI tile drift")
    bk.add_argument("--atlas", choices=["auto", "shared", "per-object"], default="auto",
                    help="Bake one shared UV atlas or separate atlases per object")
    bk.add_argument("--dilate", type=int, default=16, help="UV island bleed margin in pixels")
    bk.add_argument("--out-dir", type=Path, default=None, help="Directory for baked PNG maps (default <rig-dir>/baked)")
    bk.add_argument("--out-glb", type=Path, default=None, help="Output textured .glb path")
    bk.add_argument("--out-blend", type=Path, default=None, help="Output wired .blend path")
    bk.add_argument("--preview", type=Path, default=None, help="Optional 4-view studio verification render PNG")

    pk = sub.add_parser("pack", help="Attach baked PBR PNGs from bake_manifest.json and export GLB/Blend/Preview")
    pk.add_argument("--rig-dir", type=Path, required=True, help="Directory containing source.blend")
    pk.add_argument("--manifest", type=Path, required=True, help="Path to bake_manifest.json written by Rust baker")
    pk.add_argument("--out-glb", type=Path, default=None, help="Output textured .glb path")
    pk.add_argument("--out-blend", type=Path, default=None, help="Output wired .blend path")
    pk.add_argument("--preview", type=Path, default=None, help="Optional 4-view studio verification render PNG")
    return ap.parse_args(argv)


# ------------------------------------------------------------------ scene & UV helpers

def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def load_input(path: Path) -> None:
    ext = path.suffix.lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(path))
    elif ext in (".glb", ".gltf"):
        clear_scene()
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".obj":
        clear_scene()
        bpy.ops.wm.obj_import(filepath=str(path))
    else:
        raise SystemExit(f"Unsupported input format: {path}")


def collect_target_meshes(
    collection: str | None = None,
    root: str | None = None,
    objects_csv: str | None = None,
) -> list[bpy.types.Object]:
    if objects_csv:
        wanted = [n.strip() for n in objects_csv.split(",") if n.strip()]
        objs = [bpy.data.objects[n] for n in wanted if n in bpy.data.objects and bpy.data.objects[n].type == "MESH"]
        if not objs:
            raise SystemExit(f"No mesh objects matched --objects {objects_csv}")
        return objs
    if collection:
        coll = bpy.data.collections.get(collection)
        if coll is None:
            raise SystemExit(f"Collection not found: {collection}")
        out: list[bpy.types.Object] = []

        def walk_coll(c: bpy.types.Collection) -> None:
            for o in c.objects:
                if o.type == "MESH" and not o.hide_render:
                    out.append(o)
            for child in c.children:
                walk_coll(child)

        walk_coll(coll)
        if not out:
            raise SystemExit(f"No renderable mesh objects in collection {collection}")
        return out
    if root:
        parent = bpy.data.objects.get(root)
        if parent is None:
            raise SystemExit(f"Root object not found: {root}")
        out = []

        def walk_obj(o: bpy.types.Object) -> None:
            if o.type == "MESH" and not o.hide_render:
                out.append(o)
            for ch in o.children:
                walk_obj(ch)

        walk_obj(parent)
        if not out:
            raise SystemExit(f"No mesh descendants under {root}")
        return out

    objs = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]
    if not objs:
        raise SystemExit("Scene contains no visible mesh objects")
    return sorted(objs, key=lambda o: o.name)


def world_bounds(objs: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    bmin = Vector((1e30, 1e30, 1e30))
    bmax = Vector((-1e30, -1e30, -1e30))
    deps = bpy.context.evaluated_depsgraph_get()
    for obj in objs:
        eo = obj.evaluated_get(deps)
        mesh = eo.to_mesh()
        mat = obj.matrix_world
        for v in mesh.vertices:
            p = mat @ v.co
            bmin.x = min(bmin.x, p.x)
            bmin.y = min(bmin.y, p.y)
            bmin.z = min(bmin.z, p.z)
            bmax.x = max(bmax.x, p.x)
            bmax.y = max(bmax.y, p.y)
            bmax.z = max(bmax.z, p.z)
        eo.to_mesh_clear()
    return bmin, bmax


def has_valid_uvs(obj: bpy.types.Object) -> bool:
    mesh = obj.data
    if not mesh.uv_layers:
        return False
    uv_layer = mesh.uv_layers.active or mesh.uv_layers[0]
    if len(uv_layer.data) == 0:
        return False
    arr = np.empty(len(uv_layer.data) * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", arr)
    uvs = arr.reshape(-1, 2)
    lo = uvs.min(axis=0)
    hi = uvs.max(axis=0)
    span = hi - lo
    return bool(lo[0] >= -0.02 and lo[1] >= -0.02 and hi[0] <= 1.02 and hi[1] <= 1.02 and span[0] > 0.05 and span[1] > 0.05)


def unwrap_objects(objs: list[bpy.types.Object], mode: str) -> None:
    if mode == "preserve":
        need = [o for o in objs if not has_valid_uvs(o)]
        if not need:
            return
        targets = [[o] for o in need]
    elif mode == "shared":
        targets = [objs]
    else:  # per-object
        targets = [[o] for o in objs]

    bpy.ops.object.select_all(action="DESELECT")
    for group in targets:
        bpy.ops.object.select_all(action="DESELECT")
        for o in group:
            if not o.data.uv_layers:
                o.data.uv_layers.new(name="UVMap")
            o.select_set(True)
        bpy.context.view_layer.objects.active = group[0]
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.008, scale_to_bounds=False)
        bpy.ops.uv.pack_islands(margin=0.008)
        bpy.ops.object.mode_set(mode="OBJECT")


# ------------------------------------------------------------------ camera rigs

def look_at_matrix(eye: Vector, target: Vector, up_hint: Vector) -> Matrix:
    fwd = (target - eye).normalized()
    right = fwd.cross(up_hint)
    if right.length < 1e-6:
        right = fwd.cross(Vector((0.0, 1.0, 0.0)))
    right.normalize()
    up = right.cross(fwd).normalized()
    # Blender camera looks along -Z, +X right, +Y up.
    m = Matrix((
        (right.x, up.x, -fwd.x, eye.x),
        (right.y, up.y, -fwd.y, eye.y),
        (right.z, up.z, -fwd.z, eye.z),
        (0.0, 0.0, 0.0, 1.0),
    ))
    return m


def ortho_bounds_scale(objs: list[bpy.types.Object], cam_mat: Matrix, margin: float) -> tuple[float, float, float]:
    inv = cam_mat.inverted()
    deps = bpy.context.evaluated_depsgraph_get()
    xs, ys, zs = [], [], []
    for obj in objs:
        eo = obj.evaluated_get(deps)
        mesh = eo.to_mesh()
        m = inv @ obj.matrix_world
        for v in mesh.vertices:
            p = m @ v.co
            xs.append(p.x)
            ys.append(p.y)
            zs.append(-p.z)
        eo.to_mesh_clear()
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    cx = 0.5 * (max(xs) + min(xs))
    cy = 0.5 * (max(ys) + min(ys))
    scale = max(span_x, span_y, 1e-4) * (1.0 + 2.0 * margin)
    return scale, cx, cy


def build_rig_cameras(
    objs: list[bpy.types.Object],
    rig: str,
    bmin: Vector,
    bmax: Vector,
    margin: float,
) -> list[dict[str, Any]]:
    if rig == "scene":
        cams = [o for o in bpy.context.scene.objects if o.type == "CAMERA"]
        if not cams:
            raise SystemExit("--rig scene requested, but no CAMERA objects exist in scene")
        specs = []
        for c in sorted(cams, key=lambda o: o.name):
            specs.append({"name": c.name, "obj": c, "owned": False})
        return specs

    center = 0.5 * (bmin + bmax)
    diag = max((bmax - bmin).length, 1e-3)
    dist = diag * 2.5

    # Blender Z-up, glTF +Z front maps to -Y.
    cardinal = [
        ("front", Vector((0.0, -1.0, 0.0)), Vector((0.0, 0.0, 1.0))),
        ("right", Vector((1.0, 0.0, 0.0)), Vector((0.0, 0.0, 1.0))),
        ("back", Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0))),
        ("left", Vector((-1.0, 0.0, 0.0)), Vector((0.0, 0.0, 1.0))),
        ("top", Vector((0.0, 0.0, 1.0)), Vector((0.0, 1.0, 0.0))),
        ("bottom", Vector((0.0, 0.0, -1.0)), Vector((0.0, -1.0, 0.0))),
    ]
    if rig == "4side":
        views = cardinal[:4]
    elif rig == "5side":
        views = cardinal[:5]
    elif rig == "6side":
        views = cardinal[:6]
    elif rig == "iso8":
        el = math.radians(22.0)
        ce, se = math.cos(el), math.sin(el)
        names = ["front", "front_right", "right", "back_right", "back", "back_left", "left", "front_left"]
        views = []
        for i, name in enumerate(names):
            az = math.radians(i * 45.0)
            # az=0 -> (0, -1) front, az=90 -> (+1, 0) right
            d = Vector((math.sin(az) * ce, -math.cos(az) * ce, se)).normalized()
            views.append((name, d, Vector((0.0, 0.0, 1.0))))
    else:
        raise SystemExit(f"Unknown rig: {rig}")

    specs = []
    for name, dir_vec, up_vec in views:
        eye = center + dir_vec * dist
        mat = look_at_matrix(eye, center, up_vec)
        scale, off_x, off_y = ortho_bounds_scale(objs, mat, margin)
        # Re-center camera cleanly onto projected silhouette midpoint.
        right = Vector((mat[0][0], mat[1][0], mat[2][0]))
        up = Vector((mat[0][1], mat[1][1], mat[2][1]))
        eye_centered = eye + right * off_x + up * off_y
        mat = look_at_matrix(eye_centered, center + right * off_x + up * off_y, up_vec)

        cam_data = bpy.data.cameras.new(f"MP_{name}")
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = scale
        cam_data.clip_start = max(dist * 0.05, 1e-3)
        cam_data.clip_end = dist * 4.0
        cam_obj = bpy.data.objects.new(f"MP_{name}", cam_data)
        bpy.context.scene.collection.objects.link(cam_obj)
        cam_obj.matrix_world = mat
        specs.append({"name": name, "obj": cam_obj, "owned": True})
    return specs


# ------------------------------------------------------------------ rendering solid + depth

def setup_clay_material(diag: float) -> bpy.types.Material:
    mat = bpy.data.materials.new("MultiProj_Clay")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.62
    bsdf.inputs["Specular IOR Level"].default_value = 0.30

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.inputs["Distance"].default_value = max(diag * 0.14, 0.05)
    ao.inputs["Color"].default_value = (0.48, 0.49, 0.51, 1.0)

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.15
    ramp.color_ramp.elements[0].color = (0.14, 0.15, 0.17, 1.0)
    ramp.color_ramp.elements[1].position = 0.92
    ramp.color_ramp.elements[1].color = (0.50, 0.51, 0.53, 1.0)

    nt.links.new(ao.outputs["AO"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def setup_depth_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("MultiProj_Depth")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    cam = nt.nodes.new("ShaderNodeCameraData")
    nt.links.new(cam.outputs["View Z Depth"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def setup_studio_world() -> bpy.types.World:
    w = bpy.data.worlds.new("MultiProj_Studio")
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.28, 0.30, 0.34, 1.0)
    bg.inputs["Strength"].default_value = 0.55
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return w


def add_clay_lights(center: Vector, diag: float) -> list[bpy.types.Object]:
    lights = []
    # Camera-independent neutral studio lights so every side has readable form & cavity without clipping highlights.
    configs = [
        ("MP_Key", (0.7, -0.8, 1.1), 1.3, 2.2),
        ("MP_Fill", (-0.9, -0.5, 0.6), 0.75, 2.6),
        ("MP_Back", (0.3, 1.0, 0.8), 0.95, 2.4),
        ("MP_Under", (-0.3, 0.2, -1.0), 0.4, 3.0),
    ]
    for name, d, energy_scale, size_mul in configs:
        ld = bpy.data.lights.new(name, type="AREA")
        ld.size = diag * size_mul * 0.45
        ld.energy = (diag * diag) * 14.0 * energy_scale
        lo = bpy.data.objects.new(name, ld)
        bpy.context.scene.collection.objects.link(lo)
        eye = center + Vector(d).normalized() * (diag * 1.9)
        lo.matrix_world = look_at_matrix(eye, center, Vector((0.0, 0.0, 1.0)))
        lights.append(lo)
    return lights


_CYCLES_GPU_READY: bool | None = None


def enable_cycles_gpu() -> bool:
    """Enable Cycles OPTIX or CUDA GPU rendering when available, falling back to CPU cleanly."""
    global _CYCLES_GPU_READY
    if _CYCLES_GPU_READY is not None:
        return _CYCLES_GPU_READY
    if os.environ.get("FORGE_MULTIPROJ_CPU") == "1":
        _CYCLES_GPU_READY = False
        return False
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                gpu_devs = [d for d in prefs.devices if d.type == backend]
                if gpu_devs:
                    for d in prefs.devices:
                        d.use = (d.type == backend)
                    _CYCLES_GPU_READY = True
                    return True
            except Exception:
                continue
    except Exception:
        pass
    _CYCLES_GPU_READY = False
    return False


def configure_cycles(scene: bpy.types.Scene, samples: int, res: int, transparent: bool = True, allow_gpu: bool = True) -> None:
    scene.render.engine = "CYCLES"
    use_gpu = allow_gpu and enable_cycles_gpu()
    scene.cycles.device = "GPU" if use_gpu else "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 1
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = transparent


def export_mesh_cache(objs: list[bpy.types.Object], path: Path) -> None:
    """Export MikkTSpace-triangulated per-object mesh geometry to compact MPM1 binary for native Rust baker."""
    buf = bytearray(b"MPM1")
    buf.extend(struct.pack("<I", len(objs)))
    for obj in objs:
        name_b = obj.name.encode("utf-8")
        tris = extract_mesh_triangles([obj])
        n_tris = int(tris["uv"].shape[0])
        buf.extend(struct.pack("<II", len(name_b), n_tris))
        buf.extend(name_b)
        if n_tris > 0:
            packed = np.concatenate([
                tris["uv"].reshape(n_tris, 6),
                tris["pos"].reshape(n_tris, 9),
                tris["nor"].reshape(n_tris, 9),
                tris["tan"].reshape(n_tris, 9),
                tris["bit"].reshape(n_tris, 9),
            ], axis=1).astype("<f4", copy=False)
            buf.extend(packed.tobytes())
    path.write_bytes(buf)


def write_depth_bin(path: Path, depth: np.ndarray, mask: np.ndarray) -> None:
    """Write raw float32 depth + u8 mask (MPD1) for instant zero-decompression loading in Rust."""
    h, w = depth.shape
    with open(path, "wb") as f:
        f.write(b"MPD1")
        f.write(struct.pack("<II", w, h))
        f.write(np.ascontiguousarray(depth, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(mask, dtype=np.uint8).tobytes())


def cmd_capture(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = args.out_dir.resolve()
    views_dir = out_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)

    load_input(args.inp.resolve())
    objs = collect_target_meshes(args.collection, args.root, args.objects)
    unwrap_objects(objs, args.uv_mode)

    # Save prepared source scene BEFORE adding temporary clay lights/materials so bake gets clean source.
    source_blend = out_dir / "source.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(source_blend))

    # Export MikkTSpace mesh cache for the native Rust baker.
    mesh_cache_path = out_dir / "mesh_cache.bin"
    export_mesh_cache(objs, mesh_cache_path)

    bmin, bmax = world_bounds(objs)
    center = 0.5 * (bmin + bmax)
    diag = max((bmax - bmin).length, 1e-3)

    # Hide non-target meshes so depth & solid views reflect the requested selection cleanly.
    target_set = set(objs)
    for o in bpy.context.scene.objects:
        if o.type == "MESH" and o not in target_set:
            o.hide_render = True

    cam_specs = build_rig_cameras(objs, args.rig, bmin, bmax, args.margin)
    scene = bpy.context.scene
    scene.world = setup_studio_world()
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    add_clay_lights(center, diag)

    clay_mat = setup_clay_material(diag)
    depth_mat = setup_depth_material()

    # Grid layout
    n = len(cam_specs)
    cols = 2 if n <= 4 else (3 if n <= 6 else 4)
    rows = math.ceil(n / cols)
    tile_w = args.view_res
    tile_h = args.view_res
    grid_w = cols * tile_w
    grid_h = rows * tile_h
    grid_img = Image.new("RGB", (grid_w, grid_h), BG_RGB)
    labeled_img = Image.new("RGB", (grid_w, grid_h), BG_RGB)

    cam_records: list[dict[str, Any]] = []
    tmp_exr = views_dir / "_tmp_depth.exr"

    for idx, spec in enumerate(cam_specs):
        name = spec["name"]
        cam_obj = spec["obj"]
        cam_data = cam_obj.data
        scene.camera = cam_obj

        # 1) Render solid clay reference PNG (transparent -> composited onto flat BG_RGB).
        configure_cycles(scene, args.samples, args.view_res, transparent=True)
        scene.cycles.pixel_filter_type = "BLACKMAN_HARRIS"
        scene.cycles.filter_width = 1.5
        bpy.context.view_layer.material_override = clay_mat
        img_set = scene.render.image_settings
        img_set.media_type = "IMAGE"
        img_set.file_format = "PNG"
        img_set.color_mode = "RGBA"
        img_set.color_depth = "8"
        solid_raw = views_dir / f"{name}_solid_rgba.png"
        scene.render.filepath = str(solid_raw)
        bpy.ops.render.render(write_still=True)

        rgba = Image.open(solid_raw).convert("RGBA")
        bg_tile = Image.new("RGBA", rgba.size, (*BG_RGB, 255))
        flat_tile = Image.alpha_composite(bg_tile, rgba).convert("RGB")
        solid_path = views_dir / f"{name}_solid.png"
        flat_tile.save(solid_path)
        solid_raw.unlink(missing_ok=True)

        # Place in grid
        gx = (idx % cols) * tile_w
        gy = (idx // cols) * tile_h
        grid_img.paste(flat_tile, (gx, gy))
        labeled_img.paste(flat_tile, (gx, gy))

        # 2) Render exact float32 depth + binary mask at depth_res (1 sample, box filter).
        configure_cycles(scene, 1, args.depth_res, transparent=True)
        scene.cycles.pixel_filter_type = "BOX"
        scene.cycles.filter_width = 0.01
        bpy.context.view_layer.material_override = depth_mat
        img_set.media_type = "IMAGE"
        img_set.file_format = "OPEN_EXR"
        img_set.color_mode = "RGBA"
        img_set.color_depth = "32"
        scene.render.filepath = str(tmp_exr)
        bpy.ops.render.render(write_still=True)

        with OpenEXR.File(str(tmp_exr)) as exr:
            px = list(exr.channels().values())[0].pixels
            depth = np.asarray(px[..., 0], dtype=np.float32)
            mask = np.asarray(px[..., 3] > 0.5, dtype=np.uint8)
        tmp_exr.unlink(missing_ok=True)

        depth_bin_path = views_dir / f"{name}_depth.bin"
        write_depth_bin(depth_bin_path, depth, mask)

        mat_w = cam_obj.matrix_world
        mat_inv = mat_w.inverted()
        cam_records.append({
            "name": name,
            "type": cam_data.type,
            "matrix_world": [list(row) for row in mat_w],
            "matrix_world_inv": [list(row) for row in mat_inv],
            "ortho_scale": float(cam_data.ortho_scale),
            "lens": float(cam_data.lens),
            "sensor_width": float(cam_data.sensor_width),
            "sensor_height": float(cam_data.sensor_height),
            "sensor_fit": cam_data.sensor_fit,
            "view_res": [args.view_res, args.view_res],
            "depth_res": [args.depth_res, args.depth_res],
            "grid_rect": [gx / grid_w, gy / grid_h, (gx + tile_w) / grid_w, (gy + tile_h) / grid_h],
            "solid_path": str(solid_path),
            "depth_path": str(depth_bin_path),
        })

    # Add labels only on labeled inspection sheet (keep grid_solid.png text-free for AI).
    draw = ImageDraw.Draw(labeled_img)
    for idx, rec in enumerate(cam_records):
        gx = (idx % cols) * tile_w
        gy = (idx // cols) * tile_h
        draw.rectangle([gx + 8, gy + 8, gx + 140, gy + 36], fill=(15, 18, 22))
        draw.text((gx + 16, gy + 16), f"{idx + 1}: {rec['name']}", fill=(230, 240, 250))

    grid_path = out_dir / "grid_solid.png"
    labeled_path = out_dir / "grid_labeled.png"
    grid_img.save(grid_path)
    labeled_img.save(labeled_path)

    rig_json = {
        "version": 2,
        "source_input": str(args.inp.resolve()),
        "source_blend": str(source_blend),
        "mesh_cache": str(mesh_cache_path),
        "uv_mode": args.uv_mode,
        "objects": [o.name for o in objs],
        "bounds_min": list(bmin),
        "bounds_max": list(bmax),
        "bounds_diag": float(diag),
        "grid_layout": {"cols": cols, "rows": rows, "tile_w": tile_w, "tile_h": tile_h, "width": grid_w, "height": grid_h},
        "grid_solid": str(grid_path),
        "grid_labeled": str(labeled_path),
        "cameras": cam_records,
    }
    rig_path = out_dir / "rig.json"
    rig_path.write_text(json.dumps(rig_json, indent=2))
    print(f"[MultiProj capture] {len(cam_records)} views ({args.rig}) -> {grid_path} ({grid_w}x{grid_h}) in {time.time() - t0:.2f}s")
    print(f"  Rig manifest : {rig_path}")
    print(f"  Solid grid   : {grid_path}")
    print(f"  Labeled grid : {labeled_path}")


# ------------------------------------------------------------------ image sampling & math

def catmull_rom_weights(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t2 = t * t
    t3 = t2 * t
    w0 = 0.5 * (-t + 2.0 * t2 - t3)
    w1 = 0.5 * (2.0 - 5.0 * t2 + 3.0 * t3)
    w2 = 0.5 * (t + 4.0 * t2 - 3.0 * t3)
    w3 = 0.5 * (-t2 + t3)
    return w0, w1, w2, w3


def sample_catmull_rom_clamped(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Clamped 16-tap Catmull-Rom sampler (eliminates ringing around ink lines & halftones).

    img: (H, W, C) float32; u, v: (N,) in [0, 1].
    """
    h, w, c = img.shape
    x = u * w - 0.5
    y = v * h - 0.5
    ix = np.floor(x).astype(np.int32)
    iy = np.floor(y).astype(np.int32)
    fx = (x - ix).astype(np.float32)
    fy = (y - iy).astype(np.float32)

    wx = catmull_rom_weights(fx)
    wy = catmull_rom_weights(fy)

    xs = [np.clip(ix + dx, 0, w - 1) for dx in (-1, 0, 1, 2)]
    ys = [np.clip(iy + dy, 0, h - 1) for dy in (-1, 0, 1, 2)]

    out = np.zeros((u.shape[0], c), dtype=np.float32)
    # Track inner 2x2 min/max for exact ringing clamp.
    lo = np.full((u.shape[0], c), np.inf, dtype=np.float32)
    hi = np.full((u.shape[0], c), -np.inf, dtype=np.float32)

    for j in range(4):
        row_acc = np.zeros((u.shape[0], c), dtype=np.float32)
        yj = ys[j]
        for i in range(4):
            s = img[yj, xs[i]]
            row_acc += wx[i][:, None] * s
            if j in (1, 2) and i in (1, 2):
                lo = np.minimum(lo, s)
                hi = np.maximum(hi, s)
        out += wy[j][:, None] * row_acc

    return np.clip(out, lo, hi)


def sample_bilinear_1ch(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = img.shape
    x = np.clip(u * w - 0.5, 0.0, w - 1.001)
    y = np.clip(v * h - 0.5, 0.0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    top = img[y0, x0] * (1.0 - fx) + img[y0, x1] * fx
    bot = img[y1, x0] * (1.0 - fx) + img[y1, x1] * fx
    return top * (1.0 - fy) + bot * fy


def compute_silhouette_fade(mask: np.ndarray, fade_px: int = 3) -> np.ndarray:
    """Soft edge confidence mask inside object silhouette to avoid background bleed at grazing edges."""
    cur = mask.astype(np.float32)
    # Erode slightly then box-blur to get smooth 0..1 interior falloff.
    im = Image.fromarray((cur * 255.0).astype(np.uint8), "L")
    eroded = im.filter(ImageFilter.MinFilter(size=3))
    blurred = eroded.filter(ImageFilter.GaussianBlur(radius=max(fade_px * 0.6, 0.8)))
    return (np.asarray(blurred, dtype=np.float32) / 255.0) * cur


def load_view_channel(src: Path, cam: dict[str, Any], channel_name: str, is_gray: bool = False) -> np.ndarray:
    """Load a single view image from either a packed grid PNG or a per-view directory."""
    if src.is_dir():
        candidates = [
            src / f"{cam['name']}_{channel_name}.png",
            src / f"{cam['name']}_{channel_name}.jpg",
            src / f"{cam['name']}.png",
            src / f"{cam['name']}.jpg",
        ]
        found = next((p for p in candidates if p.exists()), None)
        if found is None:
            raise SystemExit(f"Missing {channel_name} view for camera '{cam['name']}' in {src}")
        im = Image.open(found)
    else:
        im = Image.open(src)
        w, h = im.size
        x0, y0, x1, y1 = cam["grid_rect"]
        box = (int(round(x0 * w)), int(round(y0 * h)), int(round(x1 * w)), int(round(y1 * h)))
        im = im.crop(box)

    if is_gray:
        arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
        return arr[..., None]
    return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def compute_auto_align(painted_rgb: np.ndarray, gt_mask: np.ndarray) -> tuple[float, float, float, float]:
    """Estimate subtle (sx, sy, tx, ty) UV transform to absorb minor AI tile shift/scale drift."""
    h, w, _ = painted_rgb.shape
    # Sample 4 corners to detect tile background color.
    corners = np.concatenate([
        painted_rgb[:8, :8].reshape(-1, 3),
        painted_rgb[:8, -8:].reshape(-1, 3),
        painted_rgb[-8:, :8].reshape(-1, 3),
        painted_rgb[-8:, -8:].reshape(-1, 3),
    ], axis=0)
    bg = np.median(corners, axis=0)
    dist = np.linalg.norm(painted_rgb - bg[None, None, :], axis=-1)
    fg = dist > 0.08
    if fg.sum() < 0.01 * h * w or gt_mask.sum() < 16:
        return (1.0, 1.0, 0.0, 0.0)

    ys_p, xs_p = np.nonzero(fg)
    px0, px1 = xs_p.min() / w, (xs_p.max() + 1) / w
    py0, py1 = ys_p.min() / h, (ys_p.max() + 1) / h

    mh, mw = gt_mask.shape
    ys_g, xs_g = np.nonzero(gt_mask > 0)
    gx0, gx1 = xs_g.min() / mw, (xs_g.max() + 1) / mw
    gy0, gy1 = ys_g.min() / mh, (ys_g.max() + 1) / mh

    pw, ph = max(px1 - px0, 1e-4), max(py1 - py0, 1e-4)
    gw, gh = max(gx1 - gx0, 1e-4), max(gy1 - gy0, 1e-4)
    sx, sy = pw / gw, ph / gh
    # Only apply if silhouette proportions match closely (guards against noisy backgrounds).
    if not (0.88 <= sx <= 1.12 and 0.88 <= sy <= 1.12):
        return (1.0, 1.0, 0.0, 0.0)
    tx = (px0 + px1) * 0.5 - sx * (gx0 + gx1) * 0.5
    ty = (py0 + py1) * 0.5 - sy * (gy0 + gy1) * 0.5
    if abs(tx) > 0.08 or abs(ty) > 0.08:
        return (1.0, 1.0, 0.0, 0.0)
    return (float(sx), float(sy), float(tx), float(ty))


def extract_normal_detail_xy(normal_rgb: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Zero-macro-tilt detail extractor: removes low-frequency AI macro normal drift inside silhouette."""
    n_cam = normal_rgb * 2.0 - 1.0
    n_len = np.linalg.norm(n_cam, axis=-1, keepdims=True)
    n_cam = n_cam / np.maximum(n_len, 1e-5)

    h, w = n_cam.shape[:2]
    m_im = Image.fromarray((mask > 0).astype(np.uint8) * 255, "L").resize((w, h), Image.Resampling.NEAREST)
    m = (np.asarray(m_im, dtype=np.float32) / 255.0)
    # Normalized convolution (masked Gaussian blur) so background color does not pull edge normals.
    m_blur = np.asarray(
        Image.fromarray((m * 255.0).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(radius=sigma)),
        dtype=np.float32,
    ) / 255.0
    m_blur = np.maximum(m_blur, 1e-4)

    detail_xy = np.zeros((h, w, 2), dtype=np.float32)
    for ch in range(2):
        v = n_cam[..., ch]
        # Shift [-1, 1] -> [0, 1] for Pillow 8-bit blur, weighted by mask.
        v_masked = np.clip((v * 0.5 + 0.5) * m, 0.0, 1.0)
        blur_im = Image.fromarray((v_masked * 255.0).round().astype(np.uint8), "L").filter(
            ImageFilter.GaussianBlur(radius=sigma)
        )
        v_blur = (np.asarray(blur_im, dtype=np.float32) / 255.0) / m_blur
        v_low = v_blur * 2.0 - 1.0
        detail_xy[..., ch] = (v - v_low) * m
    return detail_xy


# ------------------------------------------------------------------ UV rasterization + projection

def extract_mesh_triangles(objs: list[bpy.types.Object]) -> dict[str, np.ndarray]:
    """Extract triangulated UV, world P, smooth world N, MikkTSpace world T & B for all target objects."""
    deps = bpy.context.evaluated_depsgraph_get()
    uvs_all, pos_all, nor_all, tan_all, bit_all = [], [], [], [], []

    for obj in objs:
        eo = obj.evaluated_get(deps)
        mesh = eo.to_mesh()
        if not mesh.uv_layers:
            eo.to_mesh_clear()
            raise SystemExit(f"Object '{obj.name}' has no UV layer. Run capture with --uv-mode shared or per-object.")

        # Ensure triangulation via bmesh so calc_tangents has clean loops.
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        tmp_mesh = bpy.data.meshes.new("_mp_tri_tmp")
        bm.to_mesh(tmp_mesh)
        bm.free()
        eo.to_mesh_clear()

        uv_name = tmp_mesh.uv_layers.active.name if tmp_mesh.uv_layers.active else tmp_mesh.uv_layers[0].name
        tmp_mesh.calc_tangents(uvmap=uv_name)

        mat_w = obj.matrix_world
        mat_n = mat_w.to_3x3().inverted().transposed()
        mat_t = mat_w.to_3x3()

        n_polys = len(tmp_mesh.polygons)
        if n_polys == 0:
            bpy.data.meshes.remove(tmp_mesh)
            continue
        uv_layer = tmp_mesh.uv_layers[uv_name].data
        loops = tmp_mesh.loops
        verts = tmp_mesh.vertices

        uvs = np.empty((n_polys, 3, 2), dtype=np.float32)
        pos = np.empty((n_polys, 3, 3), dtype=np.float32)
        nor = np.empty((n_polys, 3, 3), dtype=np.float32)
        tan = np.empty((n_polys, 3, 3), dtype=np.float32)
        bit = np.empty((n_polys, 3, 3), dtype=np.float32)

        for pi, poly in enumerate(tmp_mesh.polygons):
            for k, li in enumerate(poly.loop_indices):
                lp = loops[li]
                uv = uv_layer[li].uv
                uvs[pi, k, 0] = uv.x
                uvs[pi, k, 1] = uv.y
                p_w = mat_w @ verts[lp.vertex_index].co
                n_w = (mat_n @ lp.normal).normalized()
                t_w = (mat_t @ lp.tangent)
                # Gram-Schmidt orthogonalize T against N in world space.
                t_w = (t_w - n_w * t_w.dot(n_w))
                if t_w.length > 1e-6:
                    t_w.normalize()
                else:
                    ref = Vector((1.0, 0.0, 0.0)) if abs(n_w.x) < 0.9 else Vector((0.0, 1.0, 0.0))
                    t_w = n_w.cross(ref).normalized()
                b_w = (n_w.cross(t_w) * lp.bitangent_sign).normalized()

                pos[pi, k] = (p_w.x, p_w.y, p_w.z)
                nor[pi, k] = (n_w.x, n_w.y, n_w.z)
                tan[pi, k] = (t_w.x, t_w.y, t_w.z)
                bit[pi, k] = (b_w.x, b_w.y, b_w.z)

        bpy.data.meshes.remove(tmp_mesh)
        uvs_all.append(uvs)
        pos_all.append(pos)
        nor_all.append(nor)
        tan_all.append(tan)
        bit_all.append(bit)

    return {
        "uv": np.concatenate(uvs_all, axis=0),
        "pos": np.concatenate(pos_all, axis=0),
        "nor": np.concatenate(nor_all, axis=0),
        "tan": np.concatenate(tan_all, axis=0),
        "bit": np.concatenate(bit_all, axis=0),
    }


def rasterize_uv_strip(
    tris: dict[str, np.ndarray],
    tex_size: int,
    y_start: int,
    y_end: int,
    ox: float,
    oy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize triangles into a horizontal UV strip [y_start, y_end) at sub-texel offset (ox, oy).

    Image row y=0 corresponds to UV v=1 (standard top-down PNG layout).
    """
    sh = y_end - y_start
    sw = tex_size
    valid = np.zeros((sh, sw), dtype=bool)
    pos_buf = np.zeros((sh, sw, 3), dtype=np.float32)
    nor_buf = np.zeros((sh, sw, 3), dtype=np.float32)
    tan_buf = np.zeros((sh, sw, 3), dtype=np.float32)
    bit_buf = np.zeros((sh, sw, 3), dtype=np.float32)

    uv = tris["uv"]
    # Map UV [0,1] -> pixel coords (px in [0, sw], py in [0, tex_size], top-down).
    px = uv[..., 0] * tex_size
    py = (1.0 - uv[..., 1]) * tex_size

    ymin_all = np.floor(py.min(axis=1)).astype(np.int32)
    ymax_all = np.ceil(py.max(axis=1)).astype(np.int32)
    xmin_all = np.floor(px.min(axis=1)).astype(np.int32)
    xmax_all = np.ceil(px.max(axis=1)).astype(np.int32)

    active = np.nonzero((ymax_all >= y_start) & (ymin_all < y_end) & (xmax_all >= 0) & (xmin_all < sw))[0]
    pos_t, nor_t, tan_t, bit_t = tris["pos"], tris["nor"], tris["tan"], tris["bit"]

    for ti in active:
        x0 = max(int(xmin_all[ti]), 0)
        x1 = min(int(xmax_all[ti]), sw - 1)
        y0 = max(int(ymin_all[ti]), y_start)
        y1 = min(int(ymax_all[ti]), y_end - 1)
        if x0 > x1 or y0 > y1:
            continue

        ax, ay = float(px[ti, 0]), float(py[ti, 0])
        bx, by = float(px[ti, 1]), float(py[ti, 1])
        cx, cy = float(px[ti, 2]), float(py[ti, 2])
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-9:
            continue
        inv_d = 1.0 / denom

        xs = np.arange(x0, x1 + 1, dtype=np.float32) + (0.5 + ox)
        ys = np.arange(y0, y1 + 1, dtype=np.float32) + (0.5 + oy)
        gx, gy = np.meshgrid(xs, ys)

        w0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) * inv_d
        w1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        ry, rx = np.nonzero(inside)
        bw0 = w0[ry, rx][:, None]
        bw1 = w1[ry, rx][:, None]
        bw2 = w2[ry, rx][:, None]

        dy = (y0 - y_start) + ry
        dx = x0 + rx
        valid[dy, dx] = True
        pos_buf[dy, dx] = bw0 * pos_t[ti, 0] + bw1 * pos_t[ti, 1] + bw2 * pos_t[ti, 2]
        n = bw0 * nor_t[ti, 0] + bw1 * nor_t[ti, 1] + bw2 * nor_t[ti, 2]
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        t = bw0 * tan_t[ti, 0] + bw1 * tan_t[ti, 1] + bw2 * tan_t[ti, 2]
        t -= n * np.sum(t * n, axis=-1, keepdims=True)
        t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-6)
        b = bw0 * bit_t[ti, 0] + bw1 * bit_t[ti, 1] + bw2 * bit_t[ti, 2]
        b /= np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-6)
        nor_buf[dy, dx] = n
        tan_buf[dy, dx] = t
        bit_buf[dy, dx] = b

    return valid, pos_buf, nor_buf, tan_buf, bit_buf


def project_camera_points(
    cam: dict[str, Any],
    pos_w: np.ndarray,
    nor_w: np.ndarray,
    depth_map: np.ndarray,
    sil_fade: np.ndarray,
    pcf_radius: float,
    depth_bias_abs: float,
    align: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project world points into one camera and evaluate 5-tap Soft-PCF self-occlusion & facing cosine.

    Returns: (u_img, v_img, vis_pcf, ndotv, R_cam)
    """
    m_w = np.asarray(cam["matrix_world"], dtype=np.float32)
    m_inv = np.asarray(cam["matrix_world_inv"], dtype=np.float32)
    r_cam = m_w[:3, :3]  # Columns are cam right (+X), cam up (+Y), cam back (+Z).
    cam_pos = m_w[:3, 3]

    # Transform to camera local space.
    p_cam = pos_w @ m_inv[:3, :3].T + m_inv[:3, 3]
    z = -p_cam[:, 2]

    dh, dw = depth_map.shape
    aspect = dw / float(dh)
    if cam["type"] == "ORTHO":
        scale = float(cam["ortho_scale"])
        ortho_w = scale if aspect >= 1.0 else scale * aspect
        ortho_h = scale / aspect if aspect >= 1.0 else scale
        u_raw = p_cam[:, 0] / ortho_w + 0.5
        v_raw = 0.5 - p_cam[:, 1] / ortho_h
        cam_dir = r_cam[:, 2]  # Points from scene toward ortho camera.
        ndotv = np.clip(nor_w @ cam_dir, 0.0, 1.0)
    else:
        lens = float(cam["lens"])
        sw = float(cam["sensor_width"])
        sh = float(cam["sensor_height"])
        fit = cam.get("sensor_fit", "AUTO")
        if fit == "VERTICAL" or (fit == "AUTO" and aspect < 1.0):
            fy = lens / sh
            fx = fy / aspect
        else:
            fx = lens / sw
            fy = fx * aspect
        safe_z = np.maximum(z, 1e-4)
        u_raw = (p_cam[:, 0] / safe_z) * fx + 0.5
        v_raw = 0.5 - (p_cam[:, 1] / safe_z) * fy
        to_cam = cam_pos[None, :] - pos_w
        to_cam /= np.maximum(np.linalg.norm(to_cam, axis=-1, keepdims=True), 1e-6)
        ndotv = np.clip(np.sum(nor_w * to_cam, axis=-1), 0.0, 1.0)

    in_bounds = (z > 0.0) & (u_raw >= 0.002) & (u_raw <= 0.998) & (v_raw >= 0.002) & (v_raw <= 0.998) & (ndotv > 0.02)

    # Soft-PCF 5-tap self-occlusion test against exact float32 depth map.
    vis = np.zeros(pos_w.shape[0], dtype=np.float32)
    idx = np.nonzero(in_bounds)[0]
    if idx.size > 0:
        u_i = u_raw[idx]
        v_i = v_raw[idx]
        z_i = z[idx]
        bias_i = depth_bias_abs / np.maximum(ndotv[idx], 0.22)
        acc = np.zeros(idx.size, dtype=np.float32)
        for ox, oy in PCF_OFFSETS:
            uu = np.clip(u_i + (ox * pcf_radius) / dw, 0.0, 1.0)
            vv = np.clip(v_i + (oy * pcf_radius) / dh, 0.0, 1.0)
            d_s = sample_bilinear_1ch(depth_map, uu, vv)
            acc += ((d_s > 0.0) & (z_i <= d_s + bias_i)).astype(np.float32)
        fade = sample_bilinear_1ch(sil_fade, u_i, v_i)
        vis[idx] = (acc / len(PCF_OFFSETS)) * fade

    sx, sy, tx, ty = align
    u_img = np.clip(u_raw * sx + tx, 0.0, 1.0)
    v_img = np.clip(v_raw * sy + ty, 0.0, 1.0)
    return u_img, v_img, vis, ndotv, r_cam


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def dilate_uv_map(img: np.ndarray, valid_mask: np.ndarray, iters: int) -> np.ndarray:
    """Push valid UV island boundary pixels outward by `iters` pixels so mipmaps have zero seam halos."""
    out = img.copy()
    mask = valid_mask.copy()
    h, w = mask.shape
    shifts = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    for _ in range(iters):
        if mask.all():
            break
        acc = np.zeros_like(out)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy, dx in shifts:
            y_src = slice(max(0, -dy), h - max(0, dy))
            x_src = slice(max(0, -dx), w - max(0, dx))
            y_dst = slice(max(0, dy), h - max(0, -dy))
            x_dst = slice(max(0, dx), w - max(0, -dx))
            m_s = mask[y_src, x_src]
            acc[y_dst, x_dst] += out[y_src, x_src] * m_s[..., None]
            cnt[y_dst, x_dst] += m_s.astype(np.float32)
        fill = (~mask) & (cnt > 0.0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill, None]
        mask[fill] = True
    return out


def save_png_8(path: Path, arr: np.ndarray, is_gray: bool = False) -> None:
    u8 = np.clip(arr * 255.0, 0.0, 255.0).round().astype(np.uint8)
    if is_gray:
        Image.fromarray(u8[..., 0], "L").save(path)
    else:
        Image.fromarray(u8, "RGB").save(path)


def save_png_16(path: Path, arr: np.ndarray, is_gray: bool = False) -> None:
    """Save bit-exact linear 16-bit PNG (zero color-management shift for tangent normals & height)."""
    h, w = arr.shape[:2]
    u16 = np.clip(arr * 65535.0, 0.0, 65535.0).round().astype(">u2")
    if is_gray:
        raw = u16[..., 0]
        color_type = 0
    else:
        raw = u16[..., :3]
        color_type = 2
    row_bytes = raw.reshape(h, -1).view(np.uint8)
    scanlines = np.concatenate([np.zeros((h, 1), dtype=np.uint8), row_bytes], axis=1).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 16, color_type, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(scanlines, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def bake_atlas_for_objects(
    objs: list[bpy.types.Object],
    cams: list[dict[str, Any]],
    view_data: list[dict[str, Any]],
    args: argparse.Namespace,
    bbox_diag: float,
    out_dir: Path,
    prefix: str,
) -> dict[str, Path]:
    tex = args.tex
    rgss = RGSS_OFFSETS if args.ssaa == 2 else ((0.0, 0.0),)
    tris = extract_mesh_triangles(objs)
    n_tris = tris["uv"].shape[0]
    print(f"  Baking '{prefix or 'shared'}' ({len(objs)} obj, {n_tris} tris) at {tex}x{tex}, {len(rgss)}x RGSS, mode={args.mode}...")

    has_normal = args.normal is not None
    has_rough = args.roughness is not None
    has_metal = args.metallic is not None
    has_height = args.height is not None
    has_emit = args.emission is not None

    albedo_acc = np.zeros((tex, tex, 3), dtype=np.float32)
    normal_acc = np.zeros((tex, tex, 3), dtype=np.float32) if has_normal else None
    rough_acc = np.zeros((tex, tex, 1), dtype=np.float32) if has_rough else None
    metal_acc = np.zeros((tex, tex, 1), dtype=np.float32) if has_metal else None
    height_acc = np.zeros((tex, tex, 1), dtype=np.float32) if has_height else None
    emit_acc = np.zeros((tex, tex, 3), dtype=np.float32) if has_emit else None
    sample_hits = np.zeros((tex, tex), dtype=np.float32)
    uv_covered = np.zeros((tex, tex), dtype=bool)

    strip_h = 1024 if tex >= 4096 else tex
    depth_bias_abs = args.depth_bias * bbox_diag

    for ox, oy in rgss:
        for y0 in range(0, tex, strip_h):
            y1 = min(y0 + strip_h, tex)
            valid, pos_buf, nor_buf, tan_buf, bit_buf = rasterize_uv_strip(tris, tex, y0, y1, ox, oy)
            uv_covered[y0:y1] |= valid
            vy, vx = np.nonzero(valid)
            if vy.size == 0:
                continue

            pos_w = pos_buf[vy, vx]
            nor_w = nor_buf[vy, vx]
            tan_w = tan_buf[vy, vx]
            bit_w = bit_buf[vy, vx]
            n_pts = vy.size

            c_alb = np.zeros((n_pts, 3), dtype=np.float32)
            c_nor = np.zeros((n_pts, 3), dtype=np.float32) if has_normal else None
            c_rgh = np.zeros((n_pts, 1), dtype=np.float32) if has_rough else None
            c_met = np.zeros((n_pts, 1), dtype=np.float32) if has_metal else None
            c_hgt = np.zeros((n_pts, 1), dtype=np.float32) if has_height else None
            c_emi = np.zeros((n_pts, 3), dtype=np.float32) if has_emit else None
            w_tot = np.zeros(n_pts, dtype=np.float32)

            for cam, vd in zip(cams, view_data):
                u_img, v_img, vis, ndotv, r_cam = project_camera_points(
                    cam, pos_w, nor_w, vd["depth"], vd["sil_fade"],
                    args.pcf_radius, depth_bias_abs, vd["align"],
                )
                if args.mode == "cosine":
                    w_c = vis * np.power(ndotv, args.sharpness)
                    eff_w = w_c
                else:
                    # Sequential Porter-Duff UNDER: earlier views claim confidence first, zero double-exposed lines.
                    alpha_c = vis * smoothstep(0.16, 0.52, ndotv)
                    rem = np.clip(1.0 - w_tot, 0.0, 1.0)
                    eff_w = rem * alpha_c

                hit = np.nonzero(eff_w > 1e-5)[0]
                if hit.size == 0:
                    continue

                uh, vh = u_img[hit], v_img[hit]
                wh = eff_w[hit]
                w_tot[hit] += wh

                # Clamped 16-tap Catmull-Rom sampling for every active channel.
                s_alb = sample_catmull_rom_clamped(vd["albedo"], uh, vh)
                c_alb[hit] += wh[:, None] * s_alb

                if has_rough:
                    c_rgh[hit] += wh[:, None] * sample_catmull_rom_clamped(vd["roughness"], uh, vh)
                if has_metal:
                    c_met[hit] += wh[:, None] * sample_catmull_rom_clamped(vd["metallic"], uh, vh)
                if has_height:
                    c_hgt[hit] += wh[:, None] * sample_catmull_rom_clamped(vd["height"], uh, vh)
                if has_emit:
                    c_emi[hit] += wh[:, None] * sample_catmull_rom_clamped(vd["emission"], uh, vh)
                if has_normal:
                    if args.normal_mode == "detail":
                        # Zero-macro-tilt detail transfer onto exact camera-space geometry normal.
                        d_xy = sample_catmull_rom_clamped(vd["normal_detail_xy"], uh, vh)
                        n_geom_cam = nor_w[hit] @ r_cam
                        nx_c = np.clip(n_geom_cam[:, 0] + d_xy[:, 0], -0.96, 0.96)
                        ny_c = np.clip(n_geom_cam[:, 1] + d_xy[:, 1], -0.96, 0.96)
                        nz_c = np.sqrt(np.maximum(0.05, 1.0 - nx_c * nx_c - ny_c * ny_c))
                        n_cam = np.stack([nx_c, ny_c, nz_c], axis=-1)
                    else:
                        s_n = sample_catmull_rom_clamped(vd["normal"], uh, vh) * 2.0 - 1.0
                        n_cam = s_n / np.maximum(np.linalg.norm(s_n, axis=-1, keepdims=True), 1e-5)

                    # Camera-space -> World-space -> MikkTSpace tangent-space.
                    n_world_s = n_cam @ r_cam.T
                    tx = np.sum(n_world_s * tan_w[hit], axis=-1)
                    ty = np.sum(n_world_s * bit_w[hit], axis=-1)
                    tz = np.sum(n_world_s * nor_w[hit], axis=-1)
                    n_tan = np.stack([tx, ty, np.maximum(tz, 0.05)], axis=-1)
                    n_tan /= np.maximum(np.linalg.norm(n_tan, axis=-1, keepdims=True), 1e-6)
                    c_nor[hit] += wh[:, None] * n_tan

            ok = w_tot > 1e-5
            if not np.any(ok):
                continue
            gy = y0 + vy[ok]
            gx = vx[ok]
            inv_w = 1.0 / w_tot[ok]
            sample_hits[gy, gx] += 1.0
            albedo_acc[gy, gx] += c_alb[ok] * inv_w[:, None]
            if has_normal:
                normal_acc[gy, gx] += c_nor[ok] * inv_w[:, None]
            if has_rough:
                rough_acc[gy, gx] += c_rgh[ok] * inv_w[:, None]
            if has_metal:
                metal_acc[gy, gx] += c_met[ok] * inv_w[:, None]
            if has_height:
                height_acc[gy, gx] += c_hgt[ok] * inv_w[:, None]
            if has_emit:
                emit_acc[gy, gx] += c_emi[ok] * inv_w[:, None]

    # Resolve RGSS average & dilate across uncovered crevices + UV seam bleed margins.
    valid_px = sample_hits > 0.0
    inv_hits = np.where(valid_px, 1.0 / np.maximum(sample_hits, 1.0), 0.0)
    cov_pct = 100.0 * float(valid_px.sum()) / max(float(uv_covered.sum()), 1.0)
    print(f"    Projection coverage: {cov_pct:.1f}% of UV texels ({int(valid_px.sum())} / {int(uv_covered.sum())})")

    stem = f"{prefix}_" if prefix else ""
    out_maps: dict[str, Path] = {}

    albedo = albedo_acc * inv_hits[..., None]
    albedo = dilate_uv_map(albedo, valid_px, max(args.dilate, 24))
    if np.any(valid_px):
        med_alb = np.median(albedo[valid_px], axis=0)
        still_zero = (albedo.sum(axis=-1) < 1e-6) & (~valid_px)
        albedo[still_zero] = med_alb
    p_alb = out_dir / f"{stem}base_color.png"
    save_png_8(p_alb, albedo, is_gray=False)
    out_maps["base_color"] = p_alb

    if has_normal:
        n_map = normal_acc * inv_hits[..., None]
        n_map[~valid_px] = (0.0, 0.0, 1.0)
        n_map = dilate_uv_map(n_map, valid_px, max(args.dilate, 24))
        n_map /= np.maximum(np.linalg.norm(n_map, axis=-1, keepdims=True), 1e-6)
        n_enc = np.clip(n_map * 0.5 + 0.5, 0.0, 1.0)
        p_nor = out_dir / f"{stem}normal.png"
        save_png_16(p_nor, n_enc, is_gray=False)
        out_maps["normal"] = p_nor

    rough_arr = None
    if has_rough:
        rough_arr = rough_acc * inv_hits[..., None]
        if args.rough_range is not None:
            rlo, rhi = args.rough_range
            lo, hi = np.percentile(rough_arr[valid_px], 1.0), np.percentile(rough_arr[valid_px], 99.0)
            norm_r = np.clip((rough_arr - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
            rough_arr = np.clip(rlo + (rhi - rlo) * norm_r, 0.04, 0.99)
        rough_arr = dilate_uv_map(rough_arr, valid_px, max(args.dilate, 24))
        p_rgh = out_dir / f"{stem}roughness.png"
        save_png_8(p_rgh, rough_arr, is_gray=True)
        out_maps["roughness"] = p_rgh

    metal_arr = None
    if has_metal:
        metal_arr = metal_acc * inv_hits[..., None]
        metal_arr = dilate_uv_map(metal_arr, valid_px, max(args.dilate, 24))
        p_met = out_dir / f"{stem}metallic.png"
        save_png_8(p_met, metal_arr, is_gray=True)
        out_maps["metallic"] = p_met

    if has_rough or has_metal:
        orm = np.ones((tex, tex, 3), dtype=np.float32)
        orm[..., 1] = rough_arr[..., 0] if rough_arr is not None else 0.55
        orm[..., 2] = metal_arr[..., 0] if metal_arr is not None else 0.0
        p_orm = out_dir / f"{stem}orm.png"
        save_png_8(p_orm, orm, is_gray=False)
        out_maps["orm"] = p_orm

    if has_height:
        hgt = dilate_uv_map(height_acc * inv_hits[..., None], valid_px, max(args.dilate, 24))
        p_hgt = out_dir / f"{stem}height.png"
        save_png_16(p_hgt, hgt, is_gray=True)
        out_maps["height"] = p_hgt

    if has_emit:
        emi = dilate_uv_map(emit_acc * inv_hits[..., None], valid_px, max(args.dilate, 24))
        p_emi = out_dir / f"{stem}emission.png"
        save_png_8(p_emi, emi, is_gray=False)
        out_maps["emission"] = p_emi

    return out_maps


def assign_pbr_material(objs: list[bpy.types.Object], maps: dict[str, Path], mat_name: str) -> None:
    mat = bpy.data.materials.new(mat_name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (450, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (120, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    def add_tex(key: str, srgb: bool, y: int) -> bpy.types.Node:
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(str(maps[key]), check_existing=True)
        n.image.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
        n.location = (-520, y)
        return n

    t_base = add_tex("base_color", True, 320)
    nt.links.new(t_base.outputs["Color"], bsdf.inputs["Base Color"])

    if "roughness" in maps:
        t_r = add_tex("roughness", False, 60)
        nt.links.new(t_r.outputs["Color"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.55

    if "metallic" in maps:
        t_m = add_tex("metallic", False, -180)
        nt.links.new(t_m.outputs["Color"], bsdf.inputs["Metallic"])

    if "normal" in maps:
        t_n = add_tex("normal", False, -440)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.location = (-160, -440)
        nmap.inputs["Strength"].default_value = 1.0
        nt.links.new(t_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if "emission" in maps:
        t_e = add_tex("emission", True, -700)
        nt.links.new(t_e.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 1.0

    for obj in objs:
        obj.data.materials.clear()
        obj.data.materials.append(mat)


def render_preview_sheet(objs: list[bpy.types.Object], out_path: Path, res: int = 640) -> None:
    bmin, bmax = world_bounds(objs)
    center = 0.5 * (bmin + bmax)
    diag = max((bmax - bmin).length, 1e-3)
    dist = diag * 1.48

    scene = bpy.context.scene
    scene.world = setup_studio_world()
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    bpy.context.view_layer.material_override = None
    lights = add_clay_lights(center, diag)
    configure_cycles(scene, 24, res, transparent=False)
    scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"

    cam_data = bpy.data.cameras.new("_MP_PreviewCam")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("_MP_PreviewCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    angles = [(35.0, 20.0), (145.0, 20.0), (-145.0, 20.0), (-35.0, 32.0)]
    sheet = Image.new("RGB", (res * 2, res * 2), BG_RGB)
    tmp_png = out_path.with_name("_mp_prev_tmp.png")
    for i, (az_d, el_d) in enumerate(angles):
        az, el = math.radians(az_d), math.radians(el_d)
        d = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
        cam_obj.matrix_world = look_at_matrix(center + d * dist, center, Vector((0.0, 0.0, 1.0)))
        scene.render.filepath = str(tmp_png)
        bpy.ops.render.render(write_still=True)
        tile = Image.open(tmp_png).convert("RGB")
        sheet.paste(tile, ((i % 2) * res, (i // 2) * res))
    tmp_png.unlink(missing_ok=True)
    sheet.save(out_path)

    # Clean temporary preview helpers before saving .blend/.glb.
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data)
    for lo in lights:
        ld = lo.data
        bpy.data.objects.remove(lo, do_unlink=True)
        bpy.data.lights.remove(ld)


def uvs_overlap_across_objects(objs: list[bpy.types.Object], grid: int = 128) -> bool:
    """Fast UV occupancy test: returns False when multi-part meshes already share one non-overlapping atlas."""
    if len(objs) <= 1:
        return False
    seen = np.zeros((grid, grid), dtype=np.int32)
    overlap_cells = 0
    total_cells = 0
    for obj in objs:
        mesh = obj.data
        if not mesh.uv_layers:
            return True
        uv_layer = mesh.uv_layers.active or mesh.uv_layers[0]
        n = len(uv_layer.data)
        if n == 0:
            continue
        arr = np.empty(n * 2, dtype=np.float32)
        uv_layer.data.foreach_get("uv", arr)
        uvs = arr.reshape(-1, 2)
        ux = np.clip((uvs[:, 0] * grid).astype(np.int32), 0, grid - 1)
        uy = np.clip((uvs[:, 1] * grid).astype(np.int32), 0, grid - 1)
        occ = np.zeros((grid, grid), dtype=bool)
        occ[uy, ux] = True
        total_cells += int(occ.sum())
        overlap_cells += int((occ & (seen > 0)).sum())
        seen += occ.astype(np.int32)
    return overlap_cells > max(12, int(0.03 * total_cells))


def cmd_bake(args: argparse.Namespace) -> None:
    t0 = time.time()
    rig_dir = args.rig_dir.resolve()
    rig_path = rig_dir / "rig.json"
    if not rig_path.exists():
        raise SystemExit(f"Missing rig.json in {rig_dir}. Run `capture` first.")
    rig = json.loads(rig_path.read_text())

    out_dir = (args.out_dir or (rig_dir / "baked")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=rig["source_blend"])
    objs = [bpy.data.objects[n] for n in rig["objects"] if n in bpy.data.objects]
    if not objs:
        raise SystemExit("No target objects found in source.blend")

    cams = rig["cameras"]
    if args.view_order:
        order = [x.strip() for x in args.view_order.split(",") if x.strip()]
        by_name = {c["name"]: c for c in cams}
        cams = [by_name[n] for n in order if n in by_name] + [c for c in cams if c["name"] not in order]

    # Load all view depth buffers + painted channel images once.
    view_data: list[dict[str, Any]] = []
    for cam in cams:
        dp = Path(cam["depth_path"])
        if dp.suffix == ".bin":
            raw = dp.read_bytes()
            w_d, h_d = struct.unpack_from("<II", raw, 4)
            n_d = w_d * h_d
            depth = np.frombuffer(raw, dtype="<f4", count=n_d, offset=12).reshape(h_d, w_d).copy()
            mask = np.frombuffer(raw, dtype=np.uint8, count=n_d, offset=12 + n_d * 4).reshape(h_d, w_d).copy()
        else:
            dz = np.load(dp)
            depth = dz["depth"].astype(np.float32)
            mask = dz["mask"].astype(np.uint8)
        sil_fade = compute_silhouette_fade(mask, fade_px=3)

        alb = load_view_channel(args.albedo.resolve(), cam, "albedo", is_gray=False)
        align = compute_auto_align(alb, mask) if args.align == "auto" else (1.0, 1.0, 0.0, 0.0)
        if align != (1.0, 1.0, 0.0, 0.0):
            print(f"  [{cam['name']}] auto-align: scale=({align[0]:.3f},{align[1]:.3f}) shift=({align[2]:+.3f},{align[3]:+.3f})")

        entry: dict[str, Any] = {
            "depth": depth,
            "mask": mask,
            "sil_fade": sil_fade,
            "align": align,
            "albedo": alb,
        }
        if args.normal is not None:
            n_rgb = load_view_channel(args.normal.resolve(), cam, "normal", is_gray=False)
            entry["normal"] = n_rgb
            if args.normal_mode == "detail":
                entry["normal_detail_xy"] = extract_normal_detail_xy(n_rgb, mask, args.normal_detail_sigma)
        if args.roughness is not None:
            entry["roughness"] = load_view_channel(args.roughness.resolve(), cam, "roughness", is_gray=True)
        if args.metallic is not None:
            entry["metallic"] = load_view_channel(args.metallic.resolve(), cam, "metallic", is_gray=True)
        if args.height is not None:
            entry["height"] = load_view_channel(args.height.resolve(), cam, "height", is_gray=True)
        if args.emission is not None:
            entry["emission"] = load_view_channel(args.emission.resolve(), cam, "emission", is_gray=False)
        view_data.append(entry)

    # Decide shared vs per-object baking.
    atlas_mode = args.atlas
    if atlas_mode == "auto":
        if len(objs) <= 1 or rig.get("uv_mode") == "shared" or not uvs_overlap_across_objects(objs):
            atlas_mode = "shared"
        else:
            atlas_mode = "per-object"

    bbox_diag = float(rig["bounds_diag"])
    all_maps: dict[str, dict[str, str]] = {}
    if atlas_mode == "shared":
        maps = bake_atlas_for_objects(objs, cams, view_data, args, bbox_diag, out_dir, "")
        assign_pbr_material(objs, maps, "MultiProj_PBR")
        all_maps["shared"] = {k: str(v) for k, v in maps.items()}
    else:
        for obj in objs:
            safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in obj.name)
            maps = bake_atlas_for_objects([obj], cams, view_data, args, bbox_diag, out_dir, safe)
            assign_pbr_material([obj], maps, f"MultiProj_{safe}")
            all_maps[obj.name] = {k: str(v) for k, v in maps.items()}

    bpy.ops.file.pack_all()

    if args.out_glb is not None:
        out_glb = args.out_glb.resolve()
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.ops.export_scene.gltf(
            filepath=str(out_glb),
            export_format="GLB",
            use_selection=True,
            export_texcoords=True,
            export_normals=True,
            export_tangents=True,
            export_materials="EXPORT",
            export_image_format="AUTO",
        )
        print(f"  Exported GLB : {out_glb}")

    if args.out_blend is not None:
        out_blend = args.out_blend.resolve()
        out_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
        print(f"  Saved Blend  : {out_blend}")

    if args.preview is not None:
        prev = args.preview.resolve()
        prev.parent.mkdir(parents=True, exist_ok=True)
        render_preview_sheet(objs, prev)
        print(f"  Preview PNG  : {prev}")

    manifest = out_dir / "bake_manifest.json"
    manifest.write_text(json.dumps({
        "rig_dir": str(rig_dir),
        "mode": args.mode,
        "tex": args.tex,
        "ssaa": args.ssaa,
        "atlas": atlas_mode,
        "maps": all_maps,
    }, indent=2))
    print(f"[MultiProj bake] Done in {time.time() - t0:.2f}s -> {out_dir}")


def cmd_pack(args: argparse.Namespace) -> None:
    """Attach Rust-baked PBR PNG maps to source.blend and export GLB / Blend / GPU studio preview."""
    t0 = time.time()
    rig = json.loads((args.rig_dir.resolve() / "rig.json").read_text())
    manifest = json.loads(args.manifest.resolve().read_text())

    bpy.ops.wm.open_mainfile(filepath=rig["source_blend"])
    objs = [bpy.data.objects[n] for n in rig["objects"] if n in bpy.data.objects]
    if not objs:
        raise SystemExit("No target objects found in source.blend")

    maps_by_group = manifest["maps"]
    if manifest.get("atlas") == "shared" and "shared" in maps_by_group:
        maps = {k: Path(v) for k, v in maps_by_group["shared"].items()}
        assign_pbr_material(objs, maps, "MultiProj_PBR")
    else:
        for obj in objs:
            if obj.name in maps_by_group:
                maps = {k: Path(v) for k, v in maps_by_group[obj.name].items()}
                safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in obj.name)
                assign_pbr_material([obj], maps, f"MultiProj_{safe}")

    bpy.ops.file.pack_all()

    if args.out_glb is not None:
        out_glb = args.out_glb.resolve()
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.ops.export_scene.gltf(
            filepath=str(out_glb),
            export_format="GLB",
            use_selection=True,
            export_texcoords=True,
            export_normals=True,
            export_tangents=True,
            export_materials="EXPORT",
            export_image_format="AUTO",
        )
        print(f"  Exported GLB : {out_glb}")

    if args.out_blend is not None:
        out_blend = args.out_blend.resolve()
        out_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
        print(f"  Saved Blend  : {out_blend}")

    if args.preview is not None:
        prev = args.preview.resolve()
        prev.parent.mkdir(parents=True, exist_ok=True)
        render_preview_sheet(objs, prev)
        print(f"  Preview PNG  : {prev}")

    print(f"[MultiProj pack] Done in {time.time() - t0:.2f}s")


def main() -> None:
    args = parse_args()
    if args.cmd == "capture":
        cmd_capture(args)
    elif args.cmd == "bake":
        cmd_bake(args)
    elif args.cmd == "pack":
        cmd_pack(args)


if __name__ == "__main__":
    main()
