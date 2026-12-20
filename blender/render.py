"""Renders a scene exported by blender/export.py with Blender's ray tracer Cycles, for soft light and real shadows.

    ./blender/get.sh blender/render.py out.png in.npz [samples]

samples: rays per pixel (default 96); more is smoother but slower. Every object gets a material by its kind (body,
part, ground, grass, glass, trail, mark, prop), and keeps the colors it has in the normal renderer. The light is a
sun from the same direction as in the normal renderer plus a pale blue sky. The camera is the same orthographic view.
The picture is rendered on a transparent background and then put on white."""
import sys
import time
import bpy
import numpy as np
from mathutils import Vector
from PIL import Image

out, src, samples = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 96
d = np.load(src)
SUN_STRENGTH, SKY_STRENGTH, SKY = 2.85, .31, (.86, .93, 1.0)   # sun and sky brightness, sky color (RGB 0-1)
SUN_SIZE = 2.5                         # apparent size of the sun [deg]; larger gives softer shadows (the real sun: 0.5)

bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene


def material(name, rough, coat=0.):
    """A material that takes its color from the mesh's colors per corner, with roughness `rough` (0 shiny, 1 matte)
    and an optional clear coat, like car paint."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    a = m.node_tree.nodes.new("ShaderNodeVertexColor")
    a.layer_name = "col"
    m.node_tree.links.new(a.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = .5 if coat else .15
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = .12
    return m


MATERIAL = {"body": material("body", .45, .12), "part": material("part", .5), "ground": material("ground", .95),
            "grass": material("grass", .9), "prop": material("prop", .85), "mark": material("mark", .8)}
b = MATERIAL["mark"].node_tree.nodes["Principled BSDF"]        # the marker glows a little, to stand out
MATERIAL["mark"].node_tree.links.new(b.inputs["Base Color"].links[0].from_socket, b.inputs["Emission Color"])
b.inputs["Emission Strength"].default_value = .55


# tyre trails: flat on the road, see-through as much as their opacity per corner says
MATERIAL["trail"] = material("trail", .9)
t = MATERIAL["trail"].node_tree
t.links.new(next(n for n in t.nodes if n.type == "VERTEX_COLOR").outputs["Alpha"], t.nodes["Principled BSDF"].inputs["Alpha"])

# window glass: see-through with a light tint, and a faint sheen
MATERIAL["glass"] = material("glass", .05)
t = MATERIAL["glass"].node_tree
clear, shine, mix = (t.nodes.new("ShaderNode" + n) for n in ("BsdfTransparent", "Emission", "MixShader"))
clear.inputs["Color"].default_value = (.86, .93, .95, 1)
shine.inputs["Color"].default_value = (.80, .90, .97, 1)
mix.inputs[0].default_value = .11                # how much light each side of a pane reflects
t.links.new(clear.outputs[0], mix.inputs[1])
t.links.new(shine.outputs[0], mix.inputs[2])
t.links.new(mix.outputs[0], next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"])


# grass blades show their own colors without shading: upright and thin, lit by the sun they would look almost black
t = MATERIAL["grass"].node_tree
glow = t.nodes.new("ShaderNodeEmission")
t.links.new(next(n for n in t.nodes if n.type == "VERTEX_COLOR").outputs["Color"], glow.inputs["Color"])
t.links.new(glow.outputs[0], next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"])


def linear(c):
    """sRGB colors (0-1, as on screen) to linear colors, which Blender computes with."""
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


# every exported object as a Blender mesh with its colors per corner and the material of its kind
for i in range(int(d["n"])):
    p, f, c, kind = d[f"p{i}"], d[f"f{i}"], d[f"c{i}"], str(d[f"k{i}"])
    m = bpy.data.meshes.new(f"m{i}")
    m.vertices.add(len(p)); m.vertices.foreach_set("co", p.ravel())
    m.loops.add(f.size); m.loops.foreach_set("vertex_index", f.ravel())
    m.polygons.add(len(f)); m.polygons.foreach_set("loop_start", np.arange(0, f.size, 3, dtype=np.int32))
    m.polygons.foreach_set("use_smooth", np.full(len(f), kind == "body"))
    col = m.color_attributes.new("col", "FLOAT_COLOR", "POINT")
    col.data.foreach_set("color", np.column_stack([linear(c), d[f"a{i}"]]).astype(np.float32).ravel())
    m.update(calc_edges=True)
    m.materials.append(MATERIAL[kind])
    o = bpy.data.objects.new(f"o{i}", m)
    o.visible_shadow = kind not in ("grass", "mark", "glass", "trail")   # these cast no shadow; thousands of grass
                                                                         # blades would darken the whole lawn
    if kind in ("grass", "mark", "glass"):
        o.visible_diffuse = False
    s.collection.objects.link(o)

sun = bpy.data.lights.new("sun", "SUN")
sun.energy, sun.angle, sun.color = SUN_STRENGTH, np.radians(SUN_SIZE), (1.0, .965, .91)
o = bpy.data.objects.new("sun", sun)
o.rotation_euler = Vector(d["sun"]).to_track_quat("Z", "Y").to_euler()
s.collection.objects.link(o)
w = s.world = bpy.data.worlds.new("sky")
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (*SKY, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = SKY_STRENGTH

# the same orthographic camera as the normal renderer
cam = bpy.data.cameras.new("cam")
cam.type, cam.ortho_scale, cam.clip_end = "ORTHO", 2 * float(d["scale"]) * 16 / 9, 400
o = bpy.data.objects.new("cam", cam)
eye = Vector(d["eye"])
o.location = eye + Vector((0, 0, float(d["lift"])))
o.rotation_euler = eye.to_track_quat("Z", "Y").to_euler()
s.collection.objects.link(o)
s.camera = o

# render on the GPU through Metal, which is for Apple computers; on other systems choose "CUDA", "OPTIX" or "HIP"
# here, or remove these lines to render on the CPU
s.render.engine = "CYCLES"
pref = bpy.context.preferences.addons["cycles"].preferences
pref.compute_device_type = "METAL"
pref.get_devices()
for dev in pref.devices:
    dev.use = dev.type == "METAL"
s.cycles.device = "GPU"
s.cycles.samples, s.cycles.use_denoising, s.cycles.denoiser = samples, True, "OPENIMAGEDENOISE"
s.cycles.max_bounces = 5
s.render.resolution_x, s.render.resolution_y = 1920, 1080
s.render.film_transparent = True
s.view_settings.view_transform = "Standard"
s.render.image_settings.file_format, s.render.image_settings.color_mode = "PNG", "RGBA"
s.render.filepath = out
for k in range(1):                     # one render, timed
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"render {k + 1}: {time.time() - t0:.1f} s", flush=True)
im = Image.open(out)                   # the transparent render on a white background
white = Image.new("RGBA", im.size, "white")
Image.alpha_composite(white, im).convert("RGB").save(out)
