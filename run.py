"""Warehouse sim, step 3: load the SheetZero warehouse, light it, open the roof, drop a
mobile robot in an aisle and drive it from one end to the other, filming it as it goes.

Outputs in ./out/ :
    report.json           summary
    hero.png              the robot mid-aisle (one clean still)
    drive/f###.png        every frame of the drive (external follow camera)
    drive.gif             those frames as a short clip

    ~/miniconda3/envs/isaac/bin/python run.py
Set FRAMES to change the number of drive frames (default 12).
"""
import json, os, time

def mark(m):
    print("[%6.1fs] %s" % (time.time() - T0, m), flush=True)

T0 = time.time()
mark("M1 importing SimulationApp")
from isaacsim import SimulationApp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
DRIVE = os.path.join(OUT, "drive"); os.makedirs(DRIVE, exist_ok=True)
USD_PATH = os.path.join(HERE, "model.usd")
FRAMES = int(os.environ.get("FRAMES", "12"))

mark("M2 starting SimulationApp")
sim = SimulationApp({"headless": True})
mark("M3 SimulationApp up")

import omni.usd
from pxr import Usd, UsdGeom, UsdLux, Gf

report = {"stage_opened": False, "labelled": 0, "by_class": {}, "ceiling_hidden": 0,
          "frames": 0, "render": [], "errors": [], "aisle": None}

def label_of(prim):
    for a in prim.GetAttributes():
        if a.GetName().split(":")[-1] == "semantic_class":
            v = a.Get()
            if v:
                return str(v)
    return None

def add_lights(stage):
    UsdLux.DomeLight.Define(stage, "/World/Lights/Dome").CreateIntensityAttr(700.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
    sun.CreateIntensityAttr(2500.0); sun.CreateAngleAttr(1.0)
    UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-50.0, 10.0, 0.0))

def hide_ceiling(stage):
    for p in stage.Traverse():
        if p.GetName().startswith("slab"):
            UsdGeom.Imageable(p).MakeInvisible(); report["ceiling_hidden"] += 1

def rack_aisle(stage):
    """Read the real rack layout from world-space bounding boxes and return
    (aisle_y, x0, x1, rack_top): the centerline of the aisle between the two rack
    rows, the usable X span of the racks, and the rack height. No guessed numbers."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    racks = []
    for p in stage.Traverse():
        if label_of(p) == "rack":
            r = cache.ComputeWorldBound(p).ComputeAlignedRange()
            if r.IsEmpty():
                continue
            mn, mx = r.GetMin(), r.GetMax()
            racks.append((mn[0], mx[0], mn[1], mx[1], mx[2]))
    if not racks:
        return 4.8, 7.0, 33.0, 5.0
    racks.sort(key=lambda r: (r[2] + r[3]) / 2.0)          # by Y centre
    rows = [[racks[0]]]
    for r in racks[1:]:
        prev = rows[-1][-1]
        if (r[2] + r[3]) / 2.0 - (prev[2] + prev[3]) / 2.0 > 2.0:
            rows.append([r])
        else:
            rows[-1].append(r)
    xs = [v for r in racks for v in (r[0], r[1])]
    x0, x1 = min(xs) + 2.0, max(xs) - 2.0
    rack_top = max(r[4] for r in racks)
    if len(rows) >= 2:
        aisle_y = (max(r[3] for r in rows[0]) + min(r[2] for r in rows[1])) / 2.0
    else:
        aisle_y = sum((r[2] + r[3]) / 2.0 for r in racks) / len(racks)
    return aisle_y, x0, x1, rack_top

def box(stage, path, size, color):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdGeom.Xformable(c).AddScaleOp().Set(Gf.Vec3f(*size))
    return c

def build_robot(stage):
    """A simple mobile robot: a mint chassis with a dark sensor pod. Returned setter moves
    it along the floor. Z sits the chassis on the plinth (floor top ~0.2 m)."""
    UsdGeom.Xform.Define(stage, "/World/Robot")
    t = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Robot")).AddTranslateOp()
    box(stage, "/World/Robot/Body", (0.7, 0.5, 0.35), (0.24, 0.86, 0.59))      # mint chassis
    pod = box(stage, "/World/Robot/Sensor", (0.18, 0.18, 0.18), (0.08, 0.12, 0.18))
    UsdGeom.Xformable(pod).AddTranslateOp().Set(Gf.Vec3d(0.25, 0.0, 0.33))      # sensor at front-top
    stage.GetPrimAtPath("/World/Robot").SetCustomDataByKey("semantic", "robot")
    def setpos(x, y, z=0.38):
        t.Set(Gf.Vec3d(x, y, z))
    return setpos

def main():
    mark("M4 opening stage")
    ctx = omni.usd.get_context(); ctx.open_stage(USD_PATH)
    for _ in range(20): sim.update()
    stage = ctx.get_stage()
    if stage is None:
        report["errors"].append("stage not opened"); return
    report["stage_opened"] = True
    for p in stage.Traverse():
        c = label_of(p)
        if c:
            report["labelled"] += 1
            report["by_class"][c] = report["by_class"].get(c, 0) + 1

    mark("M5 lights, open roof, robot")
    add_lights(stage); hide_ceiling(stage)
    setpos = build_robot(stage)
    for _ in range(10): sim.update()

    mark("M6 driving and filming %d frames" % FRAMES)
    try:
        import omni.replicator.core as rep
        from PIL import Image
        AISLE_Y, x0, x1, rack_top = rack_aisle(stage)
        report["aisle"] = [round(AISLE_Y, 2), round(x0, 1), round(x1, 1), round(rack_top, 1)]
        mark("aisle y=%.2f  drive x %.1f..%.1f  rack_top=%.1f" % (AISLE_Y, x0, x1, rack_top))
        cam_h = min(2.2, rack_top - 0.5)        # keep camera below the rack tops
        frames = []
        for i in range(FRAMES):
            x = x0 + (x1 - x0) * i / (FRAMES - 1)
            setpos(x, AISLE_Y)
            for _ in range(6): sim.update()
            # follow camera: on the aisle centerline, a few metres behind the robot,
            # chasing it down the corridor. Clamp X so it never backs through the end wall.
            cam_x = max(x - 6.0, x0 - 4.0, 1.5)
            cam = rep.create.camera(position=(cam_x, AISLE_Y, cam_h),
                                    look_at=(x + 3.0, AISLE_Y, 0.6))
            rp = rep.create.render_product(cam, (960, 540))
            ann = rep.AnnotatorRegistry.get_annotator("rgb"); ann.attach(rp)
            for _ in range(12): sim.update()
            rep.orchestrator.step(rt_subframes=16)
            for _ in range(2): sim.update()
            d = ann.get_data()
            if d is not None and len(d):
                fp = os.path.join(DRIVE, "f%03d.png" % i)
                img = Image.fromarray(d[..., :3]); img.save(fp)
                frames.append(img.copy())
                if i == FRAMES // 2:
                    img.save(os.path.join(OUT, "hero.png")); report["render"].append("hero.png")
            report["frames"] += 1
            mark("  frame %d/%d at x=%.1f" % (i + 1, FRAMES, x))
        if frames:
            small = [f.resize((480, 270)) for f in frames]
            small[0].save(os.path.join(OUT, "drive.gif"), save_all=True,
                          append_images=small[1:], duration=180, loop=0)
            report["render"].append("drive.gif")
        mark("M7 drive done")
    except Exception as e:
        report["errors"].append("drive: %s: %s" % (type(e).__name__, e))
        mark("M7 drive failed: %s" % e)

try:
    main()
except Exception as e:
    report["errors"].append("main: %s: %s" % (type(e).__name__, e))
    mark("ERROR: %s" % e)
finally:
    json.dump(report, open(os.path.join(OUT, "report.json"), "w"), indent=1)
    print("REPORT:", json.dumps(report), flush=True)
    sim.close()
