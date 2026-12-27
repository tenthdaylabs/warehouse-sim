"""Warehouse sim, step 1: load the SheetZero USD in Isaac Sim, confirm the labels came
through, and render one camera view from inside an aisle.

This is deliberately minimal so the first run leans on stable APIs (pxr.Usd for the stage,
omni.replicator for the render). Colliders, a robot and driving come in later steps once
this runs clean.

Run on the GPU node:
    conda run -n isaac python run.py
Outputs go to ./out/ : report.json (label counts) and aisle_view.png (if the render works).
"""
import json
import os

# Isaac Sim must be started before importing most omni modules.
from isaacsim import SimulationApp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
USD_PATH = os.path.join(HERE, "model.usd")

sim = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})

# ---- imports that need the app running ----
import omni.usd
from pxr import Usd, UsdGeom, Gf  # noqa: E402

report = {"usd": USD_PATH, "stage_opened": False, "prims": 0, "labelled": 0,
          "by_class": {}, "bounds": None, "render": None, "errors": []}


def label_of(prim):
    """Return the semantic class we wrote in Blender, however the USD namespaces it."""
    for attr in prim.GetAttributes():
        name = attr.GetName()
        if name.split(":")[-1] == "semantic_class":
            v = attr.Get()
            if v:
                return str(v)
    return None


def main():
    ctx = omni.usd.get_context()
    ctx.open_stage(USD_PATH)
    for _ in range(30):
        sim.update()
    stage = ctx.get_stage()
    if stage is None:
        report["errors"].append("stage did not open")
        return
    report["stage_opened"] = True

    lo = [1e9, 1e9, 1e9]
    hi = [-1e9, -1e9, -1e9]
    for prim in stage.Traverse():
        report["prims"] += 1
        cls = label_of(prim)
        if cls:
            report["labelled"] += 1
            report["by_class"][cls] = report["by_class"].get(cls, 0) + 1
        if prim.IsA(UsdGeom.Mesh):
            try:
                bb = UsdGeom.Imageable(prim).ComputeWorldBound(Usd.TimeCode.Default(), "default")
                rng = bb.ComputeAlignedBox()
                mn, mx = rng.GetMin(), rng.GetMax()
                for i in range(3):
                    lo[i] = min(lo[i], mn[i]); hi[i] = max(hi[i], mx[i])
            except Exception:
                pass
    if lo[0] < 1e9:
        report["bounds"] = {"min": [round(x, 2) for x in lo], "max": [round(x, 2) for x in hi]}

    # ---- one render from inside an aisle (between the first two rack rows) ----
    try:
        import omni.replicator.core as rep
        from PIL import Image
        cam = rep.create.camera(position=(2.0, 4.8, 0.9), look_at=(38.0, 4.8, 1.2))
        rp = rep.create.render_product(cam, (1280, 720))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach(rp)
        for _ in range(40):
            sim.update()
        rep.orchestrator.step(rt_subframes=16)
        for _ in range(5):
            sim.update()
        data = rgb.get_data()
        if data is not None and len(data):
            Image.fromarray(data[..., :3]).save(os.path.join(OUT, "aisle_view.png"))
            report["render"] = "aisle_view.png"
    except Exception as e:
        report["errors"].append("render: %s: %s" % (type(e).__name__, e))


try:
    main()
except Exception as e:
    report["errors"].append("main: %s: %s" % (type(e).__name__, e))
finally:
    with open(os.path.join(OUT, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("REPORT:", json.dumps(report))
    sim.close()
