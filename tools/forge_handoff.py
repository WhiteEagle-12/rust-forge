"""Forge roughout -> Blender: build a rig-ready .blend from a Forge export.

    blender --background --python tools/forge_handoff.py -- \
        --in model.glb --out rig_ready.blend \
        [--quad-obj model.obj] [--maps-prefix model_] [--quadriflow-faces N] [--ao 0.35]

Input:
  --in             Forge `game` export (.glb). Used when --quad-obj is not given.
  --quad-obj       Forge quad-dominant .obj (from `--quads`). Its PBR maps are read from
                   <maps-prefix>{base_color,orm,normal,coat_sheen,transmission,emission}.png;
                   the prefix defaults to "<obj path without .obj>_".
Output:
  One object per Forge part (names kept), every part's origin at the world origin, the base of
  the model at z = 0, Principled BSDF materials (base colour, AO, roughness, metallic, normal,
  coat, sheen, transmission, emission), all images packed into the .blend.

  --quadriflow-faces N  Remesh each non-glass part to about N quads with QuadriFlow. The UVs are
                        transferred back from the original part, so the baked maps still fit.
                        Parts that QuadriFlow cannot remesh (non-manifold, tiny) keep their mesh.
  --ao F                Multiply baked AO into the base colour by F (0 keeps the colour clean).
"""
import argparse
import re
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

# Principled BSDF input names, newest first (Blender 4.x / 5.x, then 3.x).
SOCKETS = {
    "base": ("Base Color",), "rough": ("Roughness",), "metal": ("Metallic",), "normal": ("Normal",),
    "coat": ("Coat Weight", "Clearcoat"), "coat_rough": ("Coat Roughness", "Clearcoat Roughness"),
    "sheen": ("Sheen Weight", "Sheen"), "trans": ("Transmission Weight", "Transmission"),
    "emit": ("Emission Color", "Emission"), "emit_strength": ("Emission Strength",), "ior": ("IOR",),
}
MIN_REMESH_FACES = 200


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="forge_handoff.py")
    ap.add_argument("--in", dest="inp", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quad-obj", type=Path)
    ap.add_argument("--maps-prefix")
    ap.add_argument("--quadriflow-faces", type=int, default=0)
    ap.add_argument("--ao", type=float, default=0.35)
    a = ap.parse_args(argv)
    if a.quad_obj is None and a.inp is None:
        ap.error("give --in model.glb or --quad-obj model.obj")
    src = a.quad_obj or a.inp
    if not src.exists():
        ap.error(f"{src} does not exist")
    return a


def sock(bsdf, key):
    for name in SOCKETS[key]:
        s = bsdf.inputs.get(name)
        if s is not None:
            return s
    return None


def mix_multiply(nt, color_out, factor_out, fac, loc):
    """Return the colour output of color_out * factor_out mixed in by fac."""
    m = nt.nodes.new("ShaderNodeMix")
    m.data_type, m.blend_type, m.location = "RGBA", "MULTIPLY", loc
    m.inputs["Factor"].default_value = fac
    nt.links.new(color_out, m.inputs[6])
    nt.links.new(factor_out, m.inputs[7])
    return m.outputs[2]


# ------------------------------------------------------------------ import
def import_glb(path):
    bpy.ops.import_scene.gltf(filepath=str(path))
    for mat in bpy.data.materials:
        if mat.use_nodes:
            add_glb_ao(mat)


def add_glb_ao(mat):
    """The glTF importer sends occlusion only to its settings group. Also feed it into the base colour."""
    if ARGS.ao <= 0.0:
        return
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    group = next((n for n in nt.nodes if n.type == "GROUP" and n.inputs.get("Occlusion") is not None), None)
    if bsdf is None or group is None or not group.inputs["Occlusion"].is_linked:
        return
    base = sock(bsdf, "base")
    if not base.is_linked:
        return
    color_out = base.links[0].from_socket
    ao_out = group.inputs["Occlusion"].links[0].from_socket
    nt.links.new(mix_multiply(nt, color_out, ao_out, ARGS.ao, bsdf.location + Vector((-220, 120))), base)


def import_quad_obj(path):
    bpy.ops.wm.obj_import(filepath=str(path))
    prefix = ARGS.maps_prefix or str(path.with_suffix("")) + "_"
    maps = {k: Path(prefix + k + ".png") for k in ("base_color", "orm", "normal", "coat_sheen", "transmission", "emission")}
    maps = {k: p for k, p in maps.items() if p.exists()}
    if "base_color" not in maps:
        raise SystemExit(f"No baked maps at {prefix}base_color.png. Pass --maps-prefix.")
    strength = 0.0
    mtl = path.with_suffix(".mtl")
    if mtl.exists():
        m = re.search(r"^Ke\s+([\d.eE+-]+)", mtl.read_text(), re.M)
        strength = float(m.group(1)) if m else 0.0
    for mat in {s.material for o in bpy.data.objects for s in o.material_slots if s.material}:
        build_pbr(mat, maps, strength, glass="glass" in mat.name.lower())


def build_pbr(mat, maps, emit_strength, glass):
    """Rebuild mat as one Principled BSDF fed by the Forge maps (ORM: R = AO, G = roughness, B = metallic;
    coat_sheen: R = coat, G = coat roughness, B = sheen)."""
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (500, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    y = [300]

    def tex(key, color):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(str(maps[key]), check_existing=True)
        n.image.colorspace_settings.name = "sRGB" if color else "Non-Color"
        n.location = (-800, y[0])
        y[0] -= 300
        return n

    def split(node):
        s = nt.nodes.new("ShaderNodeSeparateColor")
        s.location = node.location + Vector((300, 0))
        nt.links.new(node.outputs["Color"], s.inputs[0])
        return s.outputs

    color = tex("base_color", True).outputs["Color"]
    if "orm" in maps:
        orm = split(tex("orm", False))
        if ARGS.ao > 0.0:
            color = mix_multiply(nt, color, orm[0], ARGS.ao, (-200, 300))
        nt.links.new(orm[1], sock(bsdf, "rough"))
        nt.links.new(orm[2], sock(bsdf, "metal"))
    nt.links.new(color, sock(bsdf, "base"))
    if "normal" in maps:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.location = (-200, -300)
        nt.links.new(tex("normal", False).outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], sock(bsdf, "normal"))
    if "coat_sheen" in maps:
        cs = split(tex("coat_sheen", False))
        for i, key in enumerate(("coat", "coat_rough", "sheen")):
            if sock(bsdf, key) is not None:
                nt.links.new(cs[i], sock(bsdf, key))
    if glass:
        if "transmission" in maps:
            nt.links.new(tex("transmission", False).outputs["Color"], sock(bsdf, "trans"))
        else:
            sock(bsdf, "trans").default_value = 1.0
        sock(bsdf, "ior").default_value = 1.5
    if "emission" in maps and emit_strength > 0.0:
        nt.links.new(tex("emission", True).outputs["Color"], sock(bsdf, "emit"))
        sock(bsdf, "emit_strength").default_value = emit_strength


# ------------------------------------------------------------------ clean-up
def is_glass(obj):
    for s in obj.material_slots:
        m = s.material
        if m is None:
            continue
        if "glass" in m.name.lower():
            return True
        b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m.use_nodes else None
        t = sock(b, "trans") if b else None
        if t is not None and (t.is_linked or t.default_value > 0.5):
            return True
    return False


def bake_transforms_and_ground(meshes):
    """Put every part's origin at the world origin and the base of the model at z = 0."""
    for o in meshes:
        if o.data.users > 1:
            o.data = o.data.copy()
        mw = o.matrix_world.copy()
        o.parent = None
        o.data.transform(mw)
        o.matrix_world = Matrix.Identity(4)
    for o in [o for o in bpy.data.objects if o.type == "EMPTY"]:
        bpy.data.objects.remove(o)
    zmin = min(v.co.z for o in meshes for v in o.data.vertices)
    for o in meshes:
        o.data.transform(Matrix.Translation((0.0, 0.0, -zmin)))
        o.data.update()


def smooth(mesh):
    if hasattr(mesh, "shade_smooth"):
        mesh.shade_smooth()
    else:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()


def quadriflow(obj, faces):
    """Remesh a copy of obj with QuadriFlow, carry the UVs over, and swap it in. Returns True when it worked."""
    if len(obj.data.polygons) < MIN_REMESH_FACES:
        return False
    new = obj.copy()
    new.data = obj.data.copy()
    new.modifiers.clear()
    for c in obj.users_collection:
        c.objects.link(new)
    try:
        with bpy.context.temp_override(active_object=new, object=new, selected_objects=[new], selected_editable_objects=[new]):
            res = bpy.ops.object.quadriflow_remesh(target_faces=faces, use_preserve_sharp=True, use_mesh_symmetry=False)
    except RuntimeError as e:
        print(f"  {obj.name}: QuadriFlow failed ({e}); keeping the original mesh")
        res = {"CANCELLED"}
    if "FINISHED" not in res or len(new.data.polygons) == 0:
        bpy.data.objects.remove(new)
        return False
    if obj.data.uv_layers:
        new.data.uv_layers.new(name=obj.data.uv_layers[0].name)
        dt = new.modifiers.new("UV", "DATA_TRANSFER")
        dt.object, dt.use_loop_data, dt.data_types_loops = obj, True, {"UV"}
        dt.loop_mapping = "POLYINTERP_NEAREST"
        with bpy.context.temp_override(active_object=new, object=new):
            bpy.ops.object.modifier_apply(modifier=dt.name)
    name = obj.name
    bpy.data.objects.remove(obj)
    new.name = name
    smooth(new.data)
    with bpy.context.temp_override(active_object=new, object=new, selected_objects=[new], selected_editable_objects=[new]):
        if hasattr(bpy.ops.object, "shade_auto_smooth"):
            bpy.ops.object.shade_auto_smooth(angle=0.61)
        elif hasattr(new.data, "use_auto_smooth"):
            new.data.use_auto_smooth = True
    return True


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if ARGS.quad_obj:
        import_quad_obj(ARGS.quad_obj)
    else:
        import_glb(ARGS.inp)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit("The import has no mesh.")
    bake_transforms_and_ground(meshes)
    if ARGS.quadriflow_faces > 0:
        for o in list(meshes):
            if is_glass(o):
                print(f"  {o.name}: glass, not remeshed")
            elif not quadriflow(o, ARGS.quadriflow_faces):
                print(f"  {o.name}: kept the original mesh")
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    for o in meshes:
        smooth(o.data)
    bpy.ops.file.pack_all()
    ARGS.out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(ARGS.out.resolve()))
    for o in sorted(meshes, key=lambda o: o.name):
        quads = sum(1 for p in o.data.polygons if p.loop_total == 4)
        print(f"  {o.name}: {len(o.data.polygons)} faces ({quads} quads), {len(o.data.vertices)} verts")
    print(f"Saved {ARGS.out}")


ARGS = parse_args()
try:
    main()
except SystemExit as e:
    print(f"forge_handoff: {e}", file=sys.stderr)
    sys.exit(1)
except Exception:
    import traceback
    traceback.print_exc()
    sys.exit(1)
