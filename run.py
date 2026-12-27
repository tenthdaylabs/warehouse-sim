"""Warehouse sim, step 2: load the SheetZero USD, light it, drop the ceiling slab so the
interior is visible, and render a camera view from inside an aisle.

The raw export has geometry and labels but no lights and a closed roof, so an interior
camera sees black. Here we add a dome + distant light and hide the top slab (the ceiling),
which is how robot-nav warehouse scenes are normally set up.

    RENDER is on by default now. Set RENDER=0 to skip the render (inspect only).
    ~/miniconda3/envs/isaac/bin/python run.py
"""
import json, os, time

def mark(m):
    print("[%6.1fs] %s" % (time.time() - T0, m), flush=True)

T0 = time.time()
mark("M1 importing SimulationApp")
from isaacsim import SimulationApp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
USD_PATH = os.path.join(HERE, "model.usd")

mark("M2 starting SimulationApp")
sim = SimulationApp({"headless": True})
mark("M3 SimulationApp up")

import omni.usd
from pxr import Usd, UsdGeom, UsdLux, Gf

report = {"stage_opened": False, "prims": 0, "labelled": 0, "by_class": {}, "bounds": None,
          "ceiling_hidden": 0, "lights": [], "render": None, "errors": []}

def label_of(prim):
    for a in prim.GetAttributes():
        if a.GetName().split(":")[-1] == "semantic_class":
            v = a.Get()
            if v:
                return str(v)
    return None

def add_lights(stage):
    # Soft fill from a dome, plus an angled sun for shadows and shape.
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(700.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
    sun.CreateIntensityAttr(2500.0)
    sun.CreateAngleAttr(1.0)
    UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-50.0, 10.0, 0.0))
    report["lights"] = ["Dome", "Sun"]

def hide_ceiling(stage):
    # The top slab is the ceiling; hiding it opens the warehouse to the lights and to
    # top-down views. The floor plinth is kept (that is what the robot drives on).
    for prim in stage.Traverse():
        if prim.GetName().startswith("slab"):
            UsdGeom.Imageable(prim).MakeInvisible()
            report["ceiling_hidden"] += 1

def main():
    mark("M4 opening stage")
    ctx = omni.usd.get_context()
    ctx.open_stage(USD_PATH)
    for _ in range(20):
        sim.update()
    stage = ctx.get_stage()
    if stage is None:
        report["errors"].append("stage not opened"); return
    report["stage_opened"] = True

    mark("M5 traversing")
    lo = [1e9]*3; hi = [-1e9]*3
    for prim in stage.Traverse():
        report["prims"] += 1
        c = label_of(prim)
        if c:
            report["labelled"] += 1
            report["by_class"][c] = report["by_class"].get(c, 0) + 1
        if prim.IsA(UsdGeom.Mesh):
            try:
                r = UsdGeom.Imageable(prim).ComputeWorldBound(Usd.TimeCode.Default(), "default").ComputeAlignedBox()
                mn, mx = r.GetMin(), r.GetMax()
                for i in range(3):
                    lo[i] = min(lo[i], mn[i]); hi[i] = max(hi[i], mx[i])
            except Exception:
                pass
    if lo[0] < 1e9:
        report["bounds"] = {"min": [round(x, 2) for x in lo], "max": [round(x, 2) for x in hi]}

    mark("M6 adding lights and opening the roof")
    add_lights(stage)
    hide_ceiling(stage)
    for _ in range(10):
        sim.update()

    if os.environ.get("RENDER", "1") == "1":
        mark("M7 rendering")
        try:
            import omni.replicator.core as rep
            from PIL import Image
            shots = {
                "aisle_view": dict(position=(2.0, 4.8, 1.2), look_at=(38.0, 4.8, 1.2)),
                "top_view":   dict(position=(20.0, 12.0, 38.0), look_at=(20.0, 12.0, 0.0)),
            }
            for name, cam_kw in shots.items():
                cam = rep.create.camera(**cam_kw)
                rp = rep.create.render_product(cam, (1280, 720))
                ann = rep.AnnotatorRegistry.get_annotator("rgb"); ann.attach(rp)
                for _ in range(20):
                    sim.update()
                rep.orchestrator.step(rt_subframes=24)
                for _ in range(3):
                    sim.update()
                d = ann.get_data()
                if d is not None and len(d):
                    Image.fromarray(d[..., :3]).save(os.path.join(OUT, name + ".png"))
            report["render"] = sorted(n + ".png" for n in shots)
            mark("M8 render done")
        except Exception as e:
            report["errors"].append("render: %s: %s" % (type(e).__name__, e))
            mark("M8 render failed: %s" % e)

try:
    main()
except Exception as e:
    report["errors"].append("main: %s: %s" % (type(e).__name__, e))
    mark("ERROR: %s" % e)
finally:
    json.dump(report, open(os.path.join(OUT, "report.json"), "w"), indent=1)
    print("REPORT:", json.dumps(report), flush=True)
    sim.close()
