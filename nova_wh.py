"""Film a NVIDIA Nova Carter AMR driving down an aisle of NVIDIA's photorealistic warehouse.

This is the hero clip for the site: a real robot moving through a real-looking factory. It opens
one of Isaac Sim's stock warehouse environments (steel shelving, pallets, boxes, concrete floor,
ceiling lighting), drops in the Nova Carter, and drives it down an aisle with a chase camera that
follows the robot -- so the shelves stream past (that is what reads as speed) while the robot stays
large and clearly a robot.

Env:
  MODE=probe   open the warehouse, print its bounds, render a top-down map + a ground shot, exit.
  MODE=render  (default) drive the robot and film the chase clip.
  AXIS         drive axis, "x" or "y" (default x)
  LANE         the perpendicular coordinate of the aisle centreline (default 0)
  START,END    drive from START to END along AXIS (metres)
  FRAMES       number of frames (default 48)
  CAMBACK,CAMUP,CAMSIDE   chase camera offset behind/above/beside the robot
  WH           warehouse index 0..3 (0=full_warehouse)

Outputs in ./out/ : wh_report.json, probe_top.png, probe_ground.png, wh_hero.png, wh_drive.gif
"""
import json, os, time, math
import numpy as np

def mark(m): print("[%6.1fs] %s" % (time.time() - T0, m), flush=True)
T0 = time.time()
from isaacsim import SimulationApp
sim = SimulationApp({"headless": True})
import omni.usd, omni.client
from pxr import Usd, UsdGeom, Gf, UsdLux

try:
    from isaacsim.storage.native import get_assets_root_path
except Exception:
    from omni.isaac.core.utils.nucleus import get_assets_root_path

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
DR = os.path.join(OUT, "wh"); os.makedirs(DR, exist_ok=True)

MODE = os.environ.get("MODE", "render")
AXIS = os.environ.get("AXIS", "x")
LANE = float(os.environ.get("LANE", "0"))
START = float(os.environ.get("START", "-12"))
END = float(os.environ.get("END", "12"))
FRAMES = int(os.environ.get("FRAMES", "48"))
CAMBACK = float(os.environ.get("CAMBACK", "4.0"))
CAMUP = float(os.environ.get("CAMUP", "1.9"))
CAMSIDE = float(os.environ.get("CAMSIDE", "1.2"))
WH = int(os.environ.get("WH", "0"))

WH_CANDIDATES = [
    "/Isaac/Environments/Simple_Warehouse/full_warehouse.usd",
    "/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd",
    "/Isaac/Environments/Simple_Warehouse/warehouse_multiple_shelves.usd",
    "/Isaac/Environments/Simple_Warehouse/warehouse.usd",
]
CARTER = "/Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd"

report = {"warehouse": None, "bounds": None, "carter_seat": None, "frames": 0, "render": [], "errors": []}

def quat_look(eye, target, up=(0, 0, 1)):
    eye = Gf.Vec3d(*eye); tgt = Gf.Vec3d(*target); up = Gf.Vec3d(*up)
    fwd = (tgt - eye).GetNormalized()
    right = Gf.Cross(fwd, up).GetNormalized()
    tup = Gf.Cross(right, fwd)
    m = Gf.Matrix4d(right[0], right[1], right[2], 0, tup[0], tup[1], tup[2], 0,
                    -fwd[0], -fwd[1], -fwd[2], 0, 0, 0, 0, 1)
    return Gf.Quatf(m.ExtractRotationQuat())

def stat_ok(url):
    try:
        res, _ = omni.client.stat(url); return res == omni.client.Result.OK
    except Exception:
        return False

def main():
    root = get_assets_root_path()
    if not root:
        report["errors"].append("no assets root"); return
    wh_rel = None
    order = [WH_CANDIDATES[WH]] + [c for i, c in enumerate(WH_CANDIDATES) if i != WH]
    for rel in order:
        if stat_ok(root + rel): wh_rel = rel; break
    report["warehouse"] = wh_rel
    mark("warehouse=%s" % wh_rel)
    if not wh_rel:
        report["errors"].append("no warehouse asset found"); return

    ctx = omni.usd.get_context(); ctx.open_stage(root + wh_rel)
    for _ in range(60): sim.update()
    stage = ctx.get_stage()

    # Isaac warehouses sit on a floor at z=0. Computing a bbox over the whole scene is far too
    # slow on a big environment, so use a fixed floor and a configurable centre instead.
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    floor = 0.0
    cx = float(os.environ.get("CX", "0")); cy = float(os.environ.get("CY", "0"))
    mark("center(%.1f,%.1f) floor=%.2f" % (cx, cy, floor))

    # seat Nova Carter
    UsdGeom.Xform.Define(stage, "/World/Robot")
    mover = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Robot"))
    t_op = mover.AddTranslateOp(); t_op.Set(Gf.Vec3d(cx, cy, 0.0))
    yaw = {"x+": 0.0, "x-": 180.0, "y+": 90.0, "y-": -90.0}[AXIS + ("+" if END >= START else "-")]
    mover.AddRotateZOp().Set(yaw)
    carter = stage.DefinePrim("/World/Robot/Carter")
    carter.GetReferences().AddReference(root + CARTER)
    for _ in range(40): sim.update()
    cb = cache.ComputeWorldBound(stage.GetPrimAtPath("/World/Robot/Carter")).ComputeAlignedRange()
    seat = floor - (cb.GetMin()[2] if not cb.IsEmpty() else 0.0)
    report["carter_seat"] = round(seat, 3)
    mark("carter seat_z=%.3f" % seat)

    import omni.replicator.core as rep
    from PIL import Image

    def shoot(path, eye, tgt, res=(960, 540), subf=12, focal=None):
        cam = UsdGeom.Camera.Define(stage, path)
        if focal: cam.CreateFocalLengthAttr(focal)
        cx_ = UsdGeom.Xformable(cam)
        hdist = ((eye[0] - tgt[0]) ** 2 + (eye[1] - tgt[1]) ** 2) ** 0.5
        up = (0, 1, 0) if (eye[2] - tgt[2]) > 3 * max(hdist, 0.01) else (0, 0, 1)
        cx_.AddTranslateOp().Set(Gf.Vec3d(*eye)); cx_.AddOrientOp().Set(quat_look(eye, tgt, up=up))
        rp = rep.create.render_product(path, res)
        ann = rep.AnnotatorRegistry.get_annotator("rgb"); ann.attach(rp)
        for _ in range(6): sim.update()
        rep.orchestrator.step(rt_subframes=subf)
        for _ in range(2): sim.update()
        d = ann.get_data()
        img = Image.fromarray(d[..., :3]) if d is not None and len(d) else None
        rp.destroy()
        return img

    if MODE == "probe":
        # angled bird's-eye views from two corners to reveal shelf rows + aisles in 3D
        a = shoot("/World/P1", (14, 14, 12), (-6, -4, 1.0), focal=16.0)
        if a: a.save(os.path.join(OUT, "probe_top.png")); report["render"].append("probe_top.png")
        b = shoot("/World/P2", (-20, 14, 12), (-2, -4, 1.0), focal=16.0)
        if b: b.save(os.path.join(OUT, "probe_ground.png")); report["render"].append("probe_ground.png")
        mark("probe done"); return

    # --- drive + chase film
    d = {"x": Gf.Vec3d(1, 0, 0), "y": Gf.Vec3d(0, 1, 0)}[AXIS]
    if END < START: d = -d
    perp = Gf.Vec3d(-d[1], d[0], 0)
    hero = UsdGeom.Camera.Define(stage, "/World/HeroCam"); hero.CreateFocalLengthAttr(18.0)
    ht = UsdGeom.Xformable(hero).AddTranslateOp(); ho = UsdGeom.Xformable(hero).AddOrientOp()
    hrp = rep.create.render_product("/World/HeroCam", (960, 540))
    hrgb = rep.AnnotatorRegistry.get_annotator("rgb"); hrgb.attach(hrp)
    for _ in range(10): sim.update()

    frames = []
    for i in range(FRAMES):
        s = START + (END - START) * i / (FRAMES - 1)
        if AXIS == "x": p = Gf.Vec3d(s, LANE, seat)
        else: p = Gf.Vec3d(LANE, s, seat)
        t_op.Set(p)
        eye = p - d * CAMBACK + Gf.Vec3d(0, 0, CAMUP) + perp * CAMSIDE
        tgt = p + d * 2.0 + Gf.Vec3d(0, 0, 0.3)
        ht.Set(eye); ho.Set(quat_look((eye[0], eye[1], eye[2]), (tgt[0], tgt[1], tgt[2])))
        for _ in range(3): sim.update()
        rep.orchestrator.step(rt_subframes=12)
        for _ in range(1): sim.update()
        hd = hrgb.get_data()
        if hd is not None and len(hd):
            im = Image.fromarray(hd[..., :3]); im.save(os.path.join(DR, "f%03d.png" % i)); frames.append(im.copy())
            if i == FRAMES // 3: im.save(os.path.join(OUT, "wh_hero.png"))
        report["frames"] += 1
        mark("  frame %d/%d %s=%.2f" % (i + 1, FRAMES, AXIS, s))
    if frames:
        small = [f.resize((640, 360)) for f in frames]
        small[0].save(os.path.join(OUT, "wh_drive.gif"), save_all=True,
                      append_images=small[1:], duration=70, loop=0, optimize=True)
        report["render"].append("wh_drive.gif")
    mark("M8 done frames=%d" % report["frames"])

try:
    main()
except Exception as e:
    report["errors"].append("%s: %s" % (type(e).__name__, e)); mark("ERROR %s" % e)
finally:
    json.dump(report, open(os.path.join(OUT, "wh_report.json"), "w"), indent=1)
    print("REPORT:", json.dumps(report), flush=True)
    sim.close()
