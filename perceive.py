"""Perception pass: drive the robot down the aisle and, from an onboard forward camera,
render both what it sees (RGB) and the ground-truth semantic segmentation derived from
SheetZero's labels. Output a side-by-side clip and per-class pixel coverage.

This is the ground-truth half of "perception tested against ground truth": the labels a
real detector would be scored against, generated for free from the drawing.

Outputs in ./out/ :
    perceive_report.json
    onboard/f###.png         side-by-side RGB | ground-truth labels per frame
    perceive.gif             the side-by-side as a clip
    perceive_hero.png        one clean side-by-side still

    ~/miniconda3/envs/isaac/bin/python perceive.py
"""
import json, os, time, math
import numpy as np

def mark(m):
    print("[%6.1fs] %s" % (time.time() - T0, m), flush=True)

T0 = time.time()
from isaacsim import SimulationApp
sim = SimulationApp({"headless": True})
import omni.usd, omni.timeline
from pxr import Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Gf, Semantics
import omni.replicator.core as rep
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
OB = os.path.join(OUT, "onboard"); os.makedirs(OB, exist_ok=True)
USD_PATH = os.path.join(HERE, "model.usd")
FRAMES = int(os.environ.get("FRAMES", "16"))
SPEED, WHEEL_R = 1.5, 0.12
SPIN_DEG = math.degrees(SPEED / WHEEL_R)

PALETTE = {"wall": (196, 84, 58), "floor": (58, 94, 140), "rack": (232, 150, 62),
           "door": (120, 210, 120), "context": (150, 150, 155), "stair": (210, 200, 90)}
BG = (18, 18, 24)

report = {"frames": 0, "semantics": 0, "classes": {}, "coverage_pct": {}, "errors": [],
          "traj": None}

def label_of(prim):
    for a in prim.GetAttributes():
        if a.GetName().split(":")[-1] == "semantic_class":
            v = a.Get()
            if v:
                return str(v)
    return None

def add_lights(stage):
    UsdLux.DomeLight.Define(stage, "/World/Lights/Dome").CreateIntensityAttr(750.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
    sun.CreateIntensityAttr(2500.0); sun.CreateAngleAttr(1.0)
    UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-50.0, 10.0, 0.0))

def hide_ceiling(stage):
    for p in stage.Traverse():
        if p.GetName().startswith("slab"):
            UsdGeom.Imageable(p).MakeInvisible()

def add_semantics(stage):
    n = 0
    for p in stage.Traverse():
        lc = label_of(p)
        if lc:
            s = Semantics.SemanticsAPI.Apply(p, "Semantics")
            s.CreateSemanticTypeAttr().Set("class"); s.CreateSemanticDataAttr().Set(lc)
            n += 1
    return n

def box(stage, path, size, color):
    c = UsdGeom.Cube.Define(stage, path); c.CreateSizeAttr(1.0)
    c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdGeom.Xformable(c).AddScaleOp().Set(Gf.Vec3f(*size))
    return c

def rack_aisle(stage):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    racks, floor_top = [], 0.0
    for p in stage.Traverse():
        lc = label_of(p)
        if lc == "rack":
            r = cache.ComputeWorldBound(p).ComputeAlignedRange()
            if not r.IsEmpty():
                mn, mx = r.GetMin(), r.GetMax(); racks.append((mn[0], mx[0], mn[1], mx[1], mx[2]))
        elif lc == "floor":
            r = cache.ComputeWorldBound(p).ComputeAlignedRange()
            if not r.IsEmpty():
                floor_top = max(floor_top, r.GetMax()[2])
    racks.sort(key=lambda r: (r[2] + r[3]) / 2.0)
    rows = [[racks[0]]]
    for r in racks[1:]:
        if (r[2] + r[3]) / 2 - (rows[-1][-1][2] + rows[-1][-1][3]) / 2 > 2.0: rows.append([r])
        else: rows[-1].append(r)
    xs = [v for r in racks for v in (r[0], r[1])]
    aisle_y = (max(r[3] for r in rows[0]) + min(r[2] for r in rows[1])) / 2 if len(rows) >= 2 \
        else sum((r[2] + r[3]) / 2 for r in racks) / len(racks)
    return aisle_y, min(xs) + 2.0, max(xs) - 2.0, max(r[4] for r in racks), floor_top

def friction_mat(stage, path, s, d):
    mat = UsdShade.Material.Define(stage, path)
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(s); pm.CreateDynamicFrictionAttr(d); pm.CreateRestitutionAttr(0.0)
    return mat

def bind_mat(prim, mat):
    UsdShade.MaterialBindingAPI(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")

def rigid_body(stage, path, pos, mass):
    xf = UsdGeom.Xform.Define(stage, path).GetPrim()
    UsdGeom.Xformable(xf).AddTranslateOp().Set(Gf.Vec3d(*pos))
    UsdPhysics.RigidBodyAPI.Apply(xf); UsdPhysics.MassAPI.Apply(xf).CreateMassAttr(mass)
    return xf

def build_dynamic(stage, cx, cy, floor_top):
    grip = friction_mat(stage, "/World/PhysMat_Grip", 1.3, 1.1)
    for p in stage.Traverse():
        if label_of(p) == "floor": bind_mat(p, grip)
    UsdGeom.Xform.Define(stage, "/World/Robot")
    cz = floor_top + 0.30
    chassis = rigid_body(stage, "/World/Robot/Chassis", (cx, cy, cz), 15.0)
    g = box(stage, "/World/Robot/Chassis/geo", (0.7, 0.5, 0.35), (0.24, 0.86, 0.59))
    UsdPhysics.CollisionAPI.Apply(g.GetPrim())
    pod = box(stage, "/World/Robot/Chassis/Sensor", (0.18, 0.18, 0.18), (0.08, 0.12, 0.18))
    UsdGeom.Xformable(pod).AddTranslateOp().Set(Gf.Vec3d(0.25, 0.0, 0.33))
    wz = (floor_top + WHEEL_R) - cz
    for i, (wx, wy) in enumerate([(0.25, 0.34), (0.25, -0.34), (-0.25, 0.34), (-0.25, -0.34)]):
        wp = "/World/Robot/Wheel%d" % i
        wheel = rigid_body(stage, wp, (cx + wx, cy + wy, floor_top + WHEEL_R), 0.8)
        wg = UsdGeom.Cylinder.Define(stage, wp + "/geo")
        wg.CreateRadiusAttr(WHEEL_R); wg.CreateHeightAttr(0.1); wg.CreateAxisAttr("Y")
        wg.CreateDisplayColorAttr([Gf.Vec3f(0.05, 0.05, 0.06)])
        UsdPhysics.CollisionAPI.Apply(wg.GetPrim()); bind_mat(wg.GetPrim(), grip)
        j = UsdPhysics.RevoluteJoint.Define(stage, "/World/Robot/WheelJoint%d" % i)
        j.CreateBody0Rel().SetTargets([chassis.GetPath()])
        j.CreateBody1Rel().SetTargets([wheel.GetPath()])
        j.CreateAxisAttr("Y"); j.CreateLocalPos0Attr(Gf.Vec3f(wx, wy, wz)); j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
        drive.CreateTypeAttr("force"); drive.CreateTargetVelocityAttr(SPIN_DEG)
        drive.CreateDampingAttr(300.0); drive.CreateStiffnessAttr(0.0); drive.CreateMaxForceAttr(60.0)
    return "/World/Robot/Chassis", ["/World/Robot/Chassis"] + ["/World/Robot/Wheel%d" % i for i in range(4)]

def world_mtx(stage, path):
    c = UsdGeom.XformCache(); c.Clear()
    return Gf.Matrix4d(c.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))

def set_world(prim, m):
    xf = UsdGeom.Xformable(prim); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(m)

def colorize(ids, id2lab):
    h, w = ids.shape
    out = np.empty((h, w, 3), np.uint8); out[:] = BG
    counts = {}
    for sid, lab in id2lab.items():
        cls = lab.get("class", "").lower()
        mask = ids == int(sid)
        c = int(mask.sum())
        if cls in PALETTE:
            out[mask] = PALETTE[cls]
        if cls not in ("background", "unlabelled", ""):
            counts[cls] = counts.get(cls, 0) + c
    return out, counts

def main():
    mark("M1 open stage")
    ctx = omni.usd.get_context(); ctx.open_stage(USD_PATH)
    for _ in range(20): sim.update()
    stage = ctx.get_stage()
    report["semantics"] = add_semantics(stage)
    add_lights(stage); hide_ceiling(stage)
    AISLE_Y, x0, x1, rack_top, floor_top = rack_aisle(stage)
    mark("M2 aisle y=%.2f x %.1f..%.1f floor_top=%.2f semantics=%d"
         % (AISLE_Y, x0, x1, floor_top, report["semantics"]))

    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); scene.CreateGravityMagnitudeAttr(9.81)
    for p in stage.Traverse():
        if label_of(p) in ("floor", "wall", "rack"): UsdPhysics.CollisionAPI.Apply(p)
    cpath, bodies = build_dynamic(stage, x0, AISLE_Y, floor_top)
    omni.timeline.get_timeline_interface().play()
    for _ in range(20): sim.update()

    # Phase 1: drive on pure physics, record onboard poses at each film checkpoint.
    steps = int((x1 - x0) / SPEED / (1.0 / 60.0)) + 90
    every = max(1, steps // FRAMES)
    poses, traj = [], []
    for k in range(steps):
        sim.update()
        if len(poses) < FRAMES and k % every == 0:
            poses.append({p: world_mtx(stage, p) for p in bodies})
            t = world_mtx(stage, cpath).ExtractTranslation(); traj.append((float(t[0]), float(t[1])))
    while len(poses) < FRAMES: poses.append(poses[-1]); traj.append(traj[-1])
    report["traj"] = [round(t[0], 1) for t in traj]
    for p in bodies:
        UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(p)).CreateKinematicEnabledAttr(True)
    for _ in range(3): sim.update()
    mark("M3 drive recorded, x %s" % report["traj"])

    # Phase 2: replay, render onboard RGB + ground-truth labels.
    totals, px_per_frame = {}, 640 * 360
    frames = []
    for i in range(FRAMES):
        for p, m in poses[i].items(): set_world(stage.GetPrimAtPath(p), m)
        x, y = traj[i]
        cam = rep.create.camera(position=(x + 0.4, y, floor_top + 0.55),
                                look_at=(x + 7.0, y, floor_top + 0.35))
        rp = rep.create.render_product(cam, (640, 360))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb"); rgb.attach(rp)
        seg = rep.AnnotatorRegistry.get_annotator("semantic_segmentation"); seg.attach(rp)
        for _ in range(8): sim.update()
        rep.orchestrator.step(rt_subframes=12)
        for _ in range(2): sim.update()
        rd = rgb.get_data(); sd = seg.get_data()
        if rd is None or not len(rd) or not isinstance(sd, dict):
            report["frames"] += 1; mark("  frame %d no data" % i); continue
        ids = sd["data"]; id2lab = sd["info"]["idToLabels"]
        seg_rgb, counts = colorize(np.asarray(ids), id2lab)
        for c, v in counts.items(): totals[c] = totals.get(c, 0) + v
        left = Image.fromarray(rd[..., :3]); right = Image.fromarray(seg_rgb)
        combo = Image.new("RGB", (1280, 360))
        combo.paste(left, (0, 0)); combo.paste(right, (640, 0))
        combo.save(os.path.join(OB, "f%03d.png" % i)); frames.append(combo)
        if i == FRAMES // 2:
            combo.save(os.path.join(OUT, "perceive_hero.png"))
        report["frames"] += 1
        mark("  frame %d/%d x=%.1f classes=%s" % (i + 1, FRAMES, x, sorted(counts)))

    report["classes"] = totals
    tot = sum(totals.values()) or 1
    report["coverage_pct"] = {c: round(100.0 * v / (report["frames"] * px_per_frame), 1)
                              for c, v in totals.items()}
    if frames:
        small = [f.resize((900, 253)) for f in frames]
        small[0].save(os.path.join(OUT, "perceive.gif"), save_all=True,
                      append_images=small[1:], duration=200, loop=0)
    mark("M4 done classes=%s" % totals)

try:
    main()
except Exception as e:
    report["errors"].append("%s: %s" % (type(e).__name__, e)); mark("ERROR %s" % e)
finally:
    json.dump(report, open(os.path.join(OUT, "perceive_report.json"), "w"), indent=1)
    print("REPORT:", json.dumps(report), flush=True)
    sim.close()
