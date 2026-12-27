"""Probe: confirm Replicator semantic segmentation reads SheetZero's labels, and print the
exact output format so perceive.py can be built against it. Static camera, no robot."""
import os, json
from isaacsim import SimulationApp
sim = SimulationApp({"headless": True})
import omni.usd
from pxr import UsdGeom, UsdLux, Semantics
import omni.replicator.core as rep

HERE = os.path.dirname(os.path.abspath(__file__))
ctx = omni.usd.get_context(); ctx.open_stage(os.path.join(HERE, "model.usd"))
for _ in range(20): sim.update()
stage = ctx.get_stage()

def label_of(prim):
    for a in prim.GetAttributes():
        if a.GetName().split(":")[-1] == "semantic_class":
            v = a.Get()
            if v:
                return str(v)
    return None

UsdLux.DomeLight.Define(stage, "/World/L/Dome").CreateIntensityAttr(700.0)
for p in stage.Traverse():
    if p.GetName().startswith("slab"):
        UsdGeom.Imageable(p).MakeInvisible()

n = 0
for p in stage.Traverse():
    lc = label_of(p)
    if lc:
        sem = Semantics.SemanticsAPI.Apply(p, "Semantics")
        sem.CreateSemanticTypeAttr().Set("class")
        sem.CreateSemanticDataAttr().Set(lc)
        n += 1
print("PROBE semantics_applied", n, flush=True)

cam = rep.create.camera(position=(6.0, 4.8, 1.0), look_at=(20.0, 4.8, 0.6))
rp = rep.create.render_product(cam, (640, 360))
rgb = rep.AnnotatorRegistry.get_annotator("rgb"); rgb.attach(rp)
seg = rep.AnnotatorRegistry.get_annotator("semantic_segmentation"); seg.attach(rp)
for _ in range(10): sim.update()
rep.orchestrator.step(rt_subframes=8)
for _ in range(2): sim.update()

rd = rgb.get_data(); sd = seg.get_data()
print("PROBE rgb", type(rd).__name__, getattr(rd, "shape", None), getattr(rd, "dtype", None), flush=True)
print("PROBE seg", type(sd).__name__, flush=True)
if isinstance(sd, dict):
    print("PROBE seg_keys", list(sd.keys()), flush=True)
    d = sd.get("data")
    print("PROBE seg_data", getattr(d, "shape", None), getattr(d, "dtype", None), flush=True)
    print("PROBE seg_info", json.dumps(sd.get("info", {}))[:600], flush=True)
else:
    import numpy as np
    print("PROBE seg_arr", getattr(sd, "shape", None), getattr(sd, "dtype", None),
          "uniq", np.unique(sd)[:20].tolist() if hasattr(sd, "shape") else None, flush=True)
sim.close()
print("PROBE DONE", flush=True)
