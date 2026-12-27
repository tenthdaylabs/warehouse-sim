"""Warehouse sim, step 5: load the SheetZero warehouse, light it, open the roof, and put a
mobile robot UNDER PHYSICS in an aisle -- a rigid body with mass that rests on the real
exported floor and would collide with the racks -- then drive it down the aisle and film it.

The robot is velocity-driven on a frictionless contact so it coasts at a constant speed
through PhysX (real gravity, real floor/rack colliders), rather than being teleported.
Visual wheels are attached; torque-driven articulated wheels are the next step.

Outputs in ./out/ :
    report.json           summary (physics flag, collider count, measured start/end X)
    hero.png              the robot mid-aisle (one clean still)
    drive/f###.png        every frame of the drive (external follow camera)
    drive.gif             those frames as a short clip

    ~/miniconda3/envs/isaac/bin/python run.py
Set FRAMES to change the number of drive frames (default 16).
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
FRAMES = int(os.environ.get("FRAMES", "16"))
SPEED = 2.0            # m/s along +X
PHYS_DT = 1.0 / 60.0   # physics step

mark("M2 starting SimulationApp")
sim = SimulationApp({"headless": True})
mark("M3 SimulationApp up")

import omni.usd, omni.timeline
from pxr import Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, PhysxSchema, Gf

report = {"stage_opened": False, "labelled": 0, "by_class": {}, "ceiling_hidden": 0,
          "frames": 0, "render": [], "errors": [], "aisle": None,
          "physics": False, "colliders": 0, "robot_start_x": None, "robot_end_x": None}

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

def box(stage, path, size, color):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdGeom.Xformable(c).AddScaleOp().Set(Gf.Vec3f(*size))
    return c

def rack_aisle(stage):
    """Real rack layout from world bboxes: (aisle_y, x0, x1, rack_top, floor_top)."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    racks, floor_top = [], 0.0
    for p in stage.Traverse():
        lc = label_of(p)
        if lc == "rack":
            r = cache.ComputeWorldBound(p).ComputeAlignedRange()
            if not r.IsEmpty():
                mn, mx = r.GetMin(), r.GetMax()
                racks.append((mn[0], mx[0], mn[1], mx[1], mx[2]))
        elif lc == "floor":
            r = cache.ComputeWorldBound(p).ComputeAlignedRange()
            if not r.IsEmpty():
                floor_top = max(floor_top, r.GetMax()[2])
    if not racks:
        return 4.8, 7.0, 33.0, 5.0, floor_top
    racks.sort(key=lambda r: (r[2] + r[3]) / 2.0)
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
    return aisle_y, x0, x1, rack_top, floor_top

def slick_material(stage):
    mat = UsdShade.Material.Define(stage, "/World/PhysMat_Slick")
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(0.0); pm.CreateDynamicFrictionAttr(0.0)
    pm.CreateRestitutionAttr(0.0)
    return mat

def add_physics(stage, x, y, z, slick):
    """Physics scene + static colliders on floor/wall/rack + a velocity-driven robot
    rigid body. Returns the robot root prim (physics owns its motion). Raises on failure
    so the caller can fall back to teleport."""
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    for p in stage.Traverse():
        if label_of(p) in ("floor", "wall", "rack"):
            UsdPhysics.CollisionAPI.Apply(p); report["colliders"] += 1
    root = UsdGeom.Xform.Define(stage, "/World/Robot").GetPrim()
    UsdGeom.Xformable(root).AddTranslateOp().Set(Gf.Vec3d(x, y, z))
    UsdPhysics.RigidBodyAPI.Apply(root)
    rb = UsdPhysics.RigidBodyAPI(root)
    rb.CreateVelocityAttr(Gf.Vec3f(SPEED, 0.0, 0.0))
    rb.CreateAngularVelocityAttr(Gf.Vec3f(0.0, 0.0, 0.0))
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(18.0)
    prb = PhysxSchema.PhysxRigidBodyAPI.Apply(root)
    prb.CreateLinearDampingAttr(0.0)
    prb.CreateAngularDampingAttr(50.0)
    prb.CreateMaxAngularVelocityAttr(0.0)        # keep it upright and straight
    body = box(stage, "/World/Robot/Body", (0.7, 0.5, 0.35), (0.24, 0.86, 0.59))
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())
    UsdShade.MaterialBindingAPI(body.GetPrim()).Bind(
        slick, UsdShade.Tokens.weakerThanDescendants, "physics")
    pod = box(stage, "/World/Robot/Sensor", (0.18, 0.18, 0.18), (0.08, 0.12, 0.18))
    UsdGeom.Xformable(pod).AddTranslateOp().Set(Gf.Vec3d(0.25, 0.0, 0.33))
    for i, (wx, wy) in enumerate([(0.24, 0.3), (0.24, -0.3), (-0.24, 0.3), (-0.24, -0.3)]):
        w = UsdGeom.Cylinder.Define(stage, "/World/Robot/Wheel%d" % i)
        w.CreateRadiusAttr(0.12); w.CreateHeightAttr(0.08); w.CreateAxisAttr("Y")
        w.CreateDisplayColorAttr([Gf.Vec3f(0.05, 0.05, 0.06)])
        UsdGeom.Xformable(w).AddTranslateOp().Set(Gf.Vec3d(wx, wy, -0.1))
    return root

def robot_x(stage):
    c = UsdGeom.XformCache(); c.Clear()
    t = c.GetLocalToWorldTransform(stage.GetPrimAtPath("/World/Robot")).ExtractTranslation()
    return float(t[0])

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

    mark("M5 lights, open roof")
    add_lights(stage); hide_ceiling(stage)

    AISLE_Y, x0, x1, rack_top, floor_top = rack_aisle(stage)
    report["aisle"] = [round(AISLE_Y, 2), round(x0, 1), round(x1, 1), round(rack_top, 1)]
    mark("aisle y=%.2f  x %.1f..%.1f  rack_top=%.1f floor_top=%.2f"
         % (AISLE_Y, x0, x1, rack_top, floor_top))
    cam_h = min(2.2, rack_top - 0.5)
    z0 = floor_top + 0.175       # chassis half-height: rest on the floor

    phys = False
    try:
        add_physics(stage, x0, AISLE_Y, z0, slick_material(stage))
        omni.timeline.get_timeline_interface().play()
        for _ in range(30): sim.update()        # settle on the floor
        report["physics"] = phys = True
        report["robot_start_x"] = round(robot_x(stage), 2)
        mark("M6 physics on (%d colliders), robot settled at x=%.2f"
             % (report["colliders"], report["robot_start_x"]))
    except Exception as e:
        report["errors"].append("physics: %s: %s" % (type(e).__name__, e))
        mark("M6 physics setup failed, falling back to teleport: %s" % e)
        # teleport fallback: a plain visual robot moved by hand
        UsdGeom.Xform.Define(stage, "/World/Robot")
        tele = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Robot")).AddTranslateOp()
        box(stage, "/World/Robot/Body", (0.7, 0.5, 0.35), (0.24, 0.86, 0.59))
        tele.Set(Gf.Vec3d(x0, AISLE_Y, z0))

    mark("M7 driving and filming %d frames" % FRAMES)
    try:
        import omni.replicator.core as rep
        from PIL import Image
        steps_total = (x1 - x0) / SPEED / PHYS_DT
        per_frame = max(1, int(steps_total / FRAMES))
        frames, done = [], 0
        for i in range(FRAMES):
            if phys:
                for _ in range(per_frame): sim.update(); done += 1
                x = min(x0 + SPEED * done * PHYS_DT, x1)   # predicted, deterministic
            else:
                x = x0 + (x1 - x0) * i / (FRAMES - 1)
                stage.GetPrimAtPath("/World/Robot").GetAttribute("xformOp:translate").Set(
                    Gf.Vec3d(x, AISLE_Y, z0))
                for _ in range(4): sim.update()
            cam_x = max(x - 6.0, x0 - 4.0, 1.5)
            cam = rep.create.camera(position=(cam_x, AISLE_Y, cam_h),
                                    look_at=(x + 3.0, AISLE_Y, 0.6))
            rp = rep.create.render_product(cam, (960, 540))
            ann = rep.AnnotatorRegistry.get_annotator("rgb"); ann.attach(rp)
            for _ in range(8): sim.update()
            rep.orchestrator.step(rt_subframes=16)
            for _ in range(2): sim.update()
            d = ann.get_data()
            if d is not None and len(d):
                img = Image.fromarray(d[..., :3])
                img.save(os.path.join(DRIVE, "f%03d.png" % i))
                frames.append(img.copy())
                if i == FRAMES // 2:
                    img.save(os.path.join(OUT, "hero.png")); report["render"].append("hero.png")
            report["frames"] += 1
            mark("  frame %d/%d  x=%.1f" % (i + 1, FRAMES, x))
        if phys:
            report["robot_end_x"] = round(robot_x(stage), 2)
        if frames:
            small = [f.resize((480, 270)) for f in frames]
            small[0].save(os.path.join(OUT, "drive.gif"), save_all=True,
                          append_images=small[1:], duration=160, loop=0)
            report["render"].append("drive.gif")
        mark("M8 drive done  end_x=%s" % report["robot_end_x"])
    except Exception as e:
        report["errors"].append("drive: %s: %s" % (type(e).__name__, e))
        mark("M8 drive failed: %s" % e)

try:
    main()
except Exception as e:
    report["errors"].append("main: %s: %s" % (type(e).__name__, e))
    mark("ERROR: %s" % e)
finally:
    json.dump(report, open(os.path.join(OUT, "report.json"), "w"), indent=1)
    print("REPORT:", json.dumps(report), flush=True)
    sim.close()
