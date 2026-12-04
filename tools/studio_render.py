"""Final renders in the shared Cycles studio, the same for every model.

blender --background [scene.blend] --python studio_render.py -- --out DIR [--npz model.npz | --glb model.glb] [--res 1400] [--samples 200]
With --npz the Forge mesh is imported into an empty scene. Without it, the opened .blend is used.
"""
import argparse, sys
from pathlib import Path
import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "blender_kit"))
import studio

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--npz")
ap.add_argument("--glb")
ap.add_argument("--obj")
ap.add_argument("--stl")
ap.add_argument("--res", type=int, default=1400)
ap.add_argument("--samples", type=int, default=200)
ap.add_argument("--views", default="hero,front,back,left,close1,close2,close3")
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])

if a.npz:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    import forge_import
    forge_import.import_npz(a.npz)
if a.glb:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=a.glb)
if a.obj:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=a.obj)
if a.stl:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.stl_import(filepath=a.stl)
    for ob in bpy.context.scene.objects:
        if ob.type == "MESH" and not ob.data.materials:
            m = bpy.data.materials.new("FidgetClay")
            m.use_nodes = True
            bsdf = m.node_tree.nodes["Principled BSDF"]
            bsdf.inputs["Base Color"].default_value = (0.55, 0.50, 0.45, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.55
            ob.data.materials.append(m)
scene = bpy.context.scene
cam, lo, hi = studio.build(scene, samples=a.samples, res=a.res)
c, r, size = (lo + hi) / 2, (hi - lo).length / 2, hi - lo
views = {
    "hero": (35, 18, c, r), "front": (0, 6, c, r), "back": (215, 22, c, r), "left": (-55, 12, c, r),
    "close1": (25, 14, c + Vector((0, 0, 0.18 * size.z)), r * 0.42),
    "close2": (-40, 20, c + Vector((0.12 * size.x, 0, -0.05 * size.z)), r * 0.36),
    "close3": (160, 25, c + Vector((0, 0, 0.05 * size.z)), r * 0.40),
}
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for name in a.views.split(","):
    az, el, tgt, rr = views[name]
    studio.shot(scene, cam, out / f"{name}.png", az, el, tgt, rr, a.res)
    print("Rendered", out / f"{name}.png")
