"""Warehouse sim: load the SheetZero warehouse, light it, open the roof, put a mobile robot
in an aisle and film it driving down the corridor with a chase camera.

Robot modes (env ROBOT):
  kin  (default) : kinematic rigid body, moved exactly each step. Reliable.
  dyn            : torque-driven differential drive -- 4 wheels on revolute joints with a
                   velocity drive, gripping a high-friction floor, propelling a dynamic
                   chassis. Real vehicle dynamics.

Outputs in ./out/ : report.json, hero.png, drive/f###.png, drive.gif

    ROBOT=dyn ~/miniconda3/envs/isaac/bin/python run.py
"""
import json, os, time, math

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
ROBOT = os.environ.get("ROBOT", "kin")
SPEED = 1.5                               # target m/s
WHEEL_R = 0.12
SPIN_DEG = math.degrees(SPEED / WHEEL_R)  # wheel target spin, deg/s

mark("M2 starting SimulationApp")
sim = SimulationApp({"headless": True})
mark("M3 SimulationApp up")

import omni.usd, omni.timeline
from pxr import Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Gf

report = {"stage_opened": False, "labelled": 0, "by_class": {}, "ceiling_hidden": 0,
          "frames": 0, "render": [], "errors": [], "aisle": None, "mode": ROBOT,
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

def add_physics_scene(stage):
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    for p in stage.Traverse():
        if label_of(p) in ("floor", "wall", "rack"):
            UsdPhysics.CollisionAPI.Apply(p); report["colliders"] += 1

def friction_mat(stage, path, s, d):
    mat = UsdShade.Material.Define(stage, path)
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(s); pm.CreateDynamicFrictionAttr(d); pm.CreateRestitutionAttr(0.0)
    return mat

def bind_mat(prim, mat):
    UsdShade.MaterialBindingAPI(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")

def visual_extras(stage, parent):
    pod = box(stage, parent + "/Sensor", (0.18, 0.18, 0.18), (0.08, 0.12, 0.18))
    UsdGeom.Xformable(pod).AddTranslateOp().Set(Gf.Vec3d(0.25, 0.0, 0.33))

def build_kinematic(stage, x, y, z):
    root = UsdGeom.Xform.Define(stage, "/World/Robot").GetPrim()
    mover = UsdGeom.Xformable(root).AddTranslateOp(); mover.Set(Gf.Vec3d(x, y, z))
    UsdPhysics.RigidBodyAPI.Apply(root).CreateKinematicEnabledAttr(True)
    UsdPhysics.CollisionAPI.Apply(
        box(stage, "/World/Robot/Body", (0.7, 0.5, 0.35), (0.24, 0.86, 0.59)).GetPrim())
    visual_extras(stage, "/World/Robot/Body")
    for i, (wx, wy) in enumerate([(0.24, 0.3), (0.24, -0.3), (-0.24, 0.3), (-0.24, -0.3)]):
        w = UsdGeom.Cylinder.Define(stage, "/World/Robot/Wheel%d" % i)
        w.CreateRadiusAttr(0.12); w.CreateHeightAttr(0.08); w.CreateAxisAttr("Y")
        w.CreateDisplayColorAttr([Gf.Vec3f(0.05, 0.05, 0.06)])
        UsdGeom.Xformable(w).AddTranslateOp().Set(Gf.Vec3d(wx, wy, -0.1))
    return "/World/Robot", mover

def rigid_body(stage, path, world_pos, mass):
    """A rigid body on a clean (scale-free) Xform at world_pos. Geometry goes under it as a
    child, so the body frame carries no scale and joint anchors stay exact."""
    xf = UsdGeom.Xform.Define(stage, path).GetPrim()
    UsdGeom.Xformable(xf).AddTranslateOp().Set(Gf.Vec3d(*world_pos))
    UsdPhysics.RigidBodyAPI.Apply(xf)
    UsdPhysics.MassAPI.Apply(xf).CreateMassAttr(mass)
    return xf

def build_dynamic(stage, cx, cy, floor_top):
    """Torque-driven differential drive. Chassis is a dynamic body; 4 cylinder wheels on
    revolute joints with a velocity drive spin and, gripping a high-friction floor, push the
    chassis forward. Each rigid body is a scale-free Xform with child geometry so the joints
    don't pop. Returns (chassis_path, None) -- physics owns the motion."""
    grip = friction_mat(stage, "/World/PhysMat_Grip", 1.3, 1.1)
    for p in stage.Traverse():
        if label_of(p) == "floor":
            bind_mat(p, grip)
    UsdGeom.Xform.Define(stage, "/World/Robot")
    cz = floor_top + 0.30
    chassis = rigid_body(stage, "/World/Robot/Chassis", (cx, cy, cz), 15.0)
    geo = box(stage, "/World/Robot/Chassis/geo", (0.7, 0.5, 0.35), (0.24, 0.86, 0.59))
    UsdPhysics.CollisionAPI.Apply(geo.GetPrim())
    visual_extras(stage, "/World/Robot/Chassis")
    wz = (floor_top + WHEEL_R) - cz           # wheel centre in chassis frame
    for i, (wx, wy) in enumerate([(0.25, 0.34), (0.25, -0.34), (-0.25, 0.34), (-0.25, -0.34)]):
        wpath = "/World/Robot/Wheel%d" % i
        wheel = rigid_body(stage, wpath, (cx + wx, cy + wy, floor_top + WHEEL_R), 0.8)
        wg = UsdGeom.Cylinder.Define(stage, wpath + "/geo")
        wg.CreateRadiusAttr(WHEEL_R); wg.CreateHeightAttr(0.1); wg.CreateAxisAttr("Y")
        wg.CreateDisplayColorAttr([Gf.Vec3f(0.05, 0.05, 0.06)])
        UsdPhysics.CollisionAPI.Apply(wg.GetPrim())
        bind_mat(wg.GetPrim(), grip)
        j = UsdPhysics.RevoluteJoint.Define(stage, "/World/Robot/WheelJoint%d" % i)
        j.CreateBody0Rel().SetTargets([chassis.GetPath()])
        j.CreateBody1Rel().SetTargets([wheel.GetPath()])
        j.CreateAxisAttr("Y")
        j.CreateLocalPos0Attr(Gf.Vec3f(wx, wy, wz)); j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateTargetVelocityAttr(SPIN_DEG)
        drive.CreateDampingAttr(300.0)
        drive.CreateStiffnessAttr(0.0)
        drive.CreateMaxForceAttr(60.0)
    bodies = ["/World/Robot/Chassis"] + ["/World/Robot/Wheel%d" % i for i in range(4)]
    return "/World/Robot/Chassis", bodies

def world_x_y(stage, path):
    c = UsdGeom.XformCache(); c.Clear()
    t = c.GetLocalToWorldTransform(stage.GetPrimAtPath(path)).ExtractTranslation()
    return float(t[0]), float(t[1])

def world_mtx(stage, path):
    c = UsdGeom.XformCache(); c.Clear()
    return Gf.Matrix4d(c.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))

def set_world(prim, m):
    xf = UsdGeom.Xformable(prim); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(m)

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
    mark("aisle y=%.2f x %.1f..%.1f rack_top=%.1f floor_top=%.2f mode=%s"
         % (AISLE_Y, x0, x1, rack_top, floor_top, ROBOT))
    cam_h = min(2.2, rack_top - 0.5)
    z_kin = floor_top + 0.175

    dyn = ROBOT == "dyn"
    poses = None                     # for dyn: per-frame {body_path: world matrix}
    try:
        add_physics_scene(stage)
        if dyn:
            cpath, bodies = build_dynamic(stage, x0, AISLE_Y, floor_top)
        else:
            cpath, mover = build_kinematic(stage, x0, AISLE_Y, z_kin)
        omni.timeline.get_timeline_interface().play()
        for _ in range(20 if dyn else 10): sim.update()
        report["physics"] = True
        report["robot_start_x"] = round(world_x_y(stage, cpath)[0], 2)
        mark("M6 physics on (%d colliders) mode=%s start_x=%.2f spin=%.0fdeg/s"
             % (report["colliders"], ROBOT, report["robot_start_x"], SPIN_DEG))
        if dyn:
            # Phase 1: run the whole drive on pure physics (no rendering -- this is where
            # the wheels actually propel the chassis) and record every body's pose at each
            # film checkpoint. Then freeze the robot (kinematic) so the render pass can
            # replay those poses without physics stalling under the render load.
            steps = int((x1 - x0) / SPEED / (1.0 / 60.0)) + 90
            every = max(1, steps // FRAMES)
            poses, traj = [], []
            for k in range(steps):
                sim.update()
                if len(poses) < FRAMES and k % every == 0:
                    poses.append({p: world_mtx(stage, p) for p in bodies})
                    traj.append(round(world_x_y(stage, cpath)[0], 2))
            while len(poses) < FRAMES:
                poses.append(poses[-1]); traj.append(traj[-1])
            report["traj"] = traj
            report["robot_start_x"], report["robot_end_x"] = traj[0], traj[-1]
            mark("M6b drive trajectory x: %s" % traj)
            for p in bodies:
                UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(p)).CreateKinematicEnabledAttr(True)
            for _ in range(3): sim.update()
    except Exception as e:
        report["errors"].append("physics: %s: %s" % (type(e).__name__, e))
        mark("M6 physics failed -> kinematic visual: %s" % e)
        cpath, mover, dyn = build_kinematic(stage, x0, AISLE_Y, z_kin)[0], None, False

    mark("M7 filming %d frames" % FRAMES)
    try:
        import omni.replicator.core as rep
        from PIL import Image
        frames = []
        for i in range(FRAMES):
            if dyn:
                for p, m in poses[i].items():
                    set_world(stage.GetPrimAtPath(p), m)
                t = poses[i][cpath].ExtractTranslation(); x, y = float(t[0]), float(t[1])
                for _ in range(4): sim.update()
            else:
                x = x0 + (x1 - x0) * i / (FRAMES - 1); y = AISLE_Y
                mover.Set(Gf.Vec3d(x, AISLE_Y, z_kin))
                for _ in range(6): sim.update()
            cam_x = max(x - 6.0, x0 - 4.0, 1.5)
            cam = rep.create.camera(position=(cam_x, y, cam_h), look_at=(x + 3.0, y, 0.6))
            rp = rep.create.render_product(cam, (960, 540))
            ann = rep.AnnotatorRegistry.get_annotator("rgb"); ann.attach(rp)
            for _ in range(8): sim.update()
            rep.orchestrator.step(rt_subframes=16)
            for _ in range(2): sim.update()
            d = ann.get_data()
            if d is not None and len(d):
                img = Image.fromarray(d[..., :3])
                img.save(os.path.join(DRIVE, "f%03d.png" % i)); frames.append(img.copy())
                if i == FRAMES // 2:
                    img.save(os.path.join(OUT, "hero.png")); report["render"].append("hero.png")
            report["frames"] += 1
            mark("  frame %d/%d x=%.2f y=%.2f" % (i + 1, FRAMES, x, y))
        report["robot_end_x"] = round(world_x_y(stage, cpath)[0], 2)
        if frames:
            small = [f.resize((480, 270)) for f in frames]
            small[0].save(os.path.join(OUT, "drive.gif"), save_all=True,
                          append_images=small[1:], duration=160, loop=0)
            report["render"].append("drive.gif")
        mark("M8 done start=%s end=%s" % (report["robot_start_x"], report["robot_end_x"]))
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
