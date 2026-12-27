"""Warehouse sim, step 1 (debug): load the SheetZero USD in Isaac Sim and confirm the
labels came through. Prints a marker at each stage so a hang is visible. The render is
OFF by default (set RENDER=1 to enable) because headless rendering is the usual culprit
for a silent stall.

    ~/miniconda3/envs/isaac/bin/python run.py
"""
import json, os, sys, time

def mark(m):
    print("[%6.1fs] %s" % (time.time() - T0, m), flush=True)

T0 = time.time()
mark("M1 importing SimulationApp")
from isaacsim import SimulationApp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
USD_PATH = os.path.join(HERE, "model.usd")

mark("M2 starting SimulationApp (first launch compiles shaders, can be slow)")
sim = SimulationApp({"headless": True})
mark("M3 SimulationApp up")

import omni.usd
from pxr import Usd, UsdGeom

report = {"stage_opened": False, "prims": 0, "labelled": 0, "by_class": {}, "bounds": None,
          "render": None, "errors": []}

def label_of(prim):
    for a in prim.GetAttributes():
        if a.GetName().split(":")[-1] == "semantic_class":
            v = a.Get()
            if v:
                return str(v)
    return None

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
    mark("M5 stage open, traversing")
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
    mark("M6 traverse done: prims=%d labelled=%d" % (report["prims"], report["labelled"]))

    if os.environ.get("RENDER") == "1":
        mark("M7 rendering one aisle view")
        try:
            import omni.replicator.core as rep
            from PIL import Image
            cam = rep.create.camera(position=(2.0, 4.8, 0.9), look_at=(38.0, 4.8, 1.2))
            rp = rep.create.render_product(cam, (1280, 720))
            ann = rep.AnnotatorRegistry.get_annotator("rgb"); ann.attach(rp)
            for _ in range(30):
                sim.update()
            rep.orchestrator.step(rt_subframes=16)
            for _ in range(5):
                sim.update()
            d = ann.get_data()
            if d is not None and len(d):
                Image.fromarray(d[..., :3]).save(os.path.join(OUT, "aisle_view.png"))
                report["render"] = "aisle_view.png"
            mark("M8 render done")
        except Exception as e:
            report["errors"].append("render: %s: %s" % (type(e).__name__, e))
            mark("M8 render failed: %s" % e)

try:
    main()
except Exception as e:
    report["errors"].append("main: %s: %s" % (type(e).__name__, e))
    mark("ERROR in main: %s" % e)
finally:
    json.dump(report, open(os.path.join(OUT, "report.json"), "w"), indent=1)
    print("REPORT:", json.dumps(report), flush=True)
    sim.close()
    mark("M9 closed")
