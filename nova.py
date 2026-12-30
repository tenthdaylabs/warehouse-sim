"""Put a real NVIDIA Nova Carter AMR in the SheetZero warehouse and film it working an aisle.

References the actual Nova Carter robot from the Isaac Sim asset library (modelled with its 3D
lidar, Hawk stereo and Owl fisheye cameras and IMU) and drives it down a rack aisle. In one
pass it renders:
  - a FIXED wide hero camera: the robot drives away down a brightly-lit warehouse aisle and
    recedes into the distance, so the motion and the factory both read clearly  (nova_drive.gif)
  - the onboard forward camera: RGB next to the ground-truth labels carried from the drawing,
    the thing a real detector would be scored against                           (nova_perceive.gif)

Design notes:
  - Cameras are created ONCE (hero is static; the onboard camera is parented to the robot so it
    travels with it). Nothing is allocated per frame, so VRAM stays flat on a 16 GB card.
  - Robot moves by a kinematic glide of /World/Robot (reliable); the fixed camera is what makes
    the motion visible.

Env:
  PROBE=1   resolve the asset, print bbox + camera prims, and exit (cheap sanity check)
  FRAMES    film checkpoints (default 30)
  YAW       robot heading in degrees about Z (default 0 = facing +X, the drive direction)

Outputs in ./out/ : nova_report.json, nova_hero.png, nova_drive.gif,
                    nova_perceive_hero.png, nova_perceive.gif, drive/f###.png, onboard/f###.png
"""
import json, os, time, math
import numpy as np

def mark(m):
    print("[%6.1fs] %s" % (time.time() - T0, m), flush=True)

T0 = time.time()
mark("M1 importing SimulationApp")
from isaacsim import SimulationApp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
DRIVE = os.path.join(OUT, "drive"); os.makedirs(DRIVE, exist_ok=True)
OB = os.path.join(OUT, "onboard"); os.makedirs(OB, exist_ok=True)
USD_PATH = os.path.join(HERE, "model.usd")
FRAMES = int(os.environ.get("FRAMES", "30"))
YAW = float(os.environ.get("YAW", "0"))
PROBE = os.environ.get("PROBE", "") not in ("", "0")

mark("M2 starting SimulationApp")
sim = SimulationApp({"headless": True})
mark("M3 SimulationApp up")

import omni.usd, omni.timeline, omni.client
from pxr import Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Gf

def _semantics_fn():
    for mod in ("isaacsim.core.utils.semantics", "omni.isaac.core.utils.semantics"):
        try:
            m = __import__(mod, fromlist=["add_update_semantics"])
            fn = getattr(m, "add_update_semantics")
            return lambda prim, lc: fn(prim, semantic_label=lc, type_label="class")
        except Exception:
            pass
    try:
        from pxr import Semantics
        def _apply(prim, lc):
            s = Semantics.SemanticsAPI.Apply(prim, "Semantics")
            s.CreateSemanticTypeAttr().Set("class"); s.CreateSemanticDataAttr().Set(lc)
        return _apply
    except Exception:
        return None
APPLY_SEM = _semantics_fn()

try:
    from isaacsim.storage.native import get_assets_root_path
except Exception:
    try:
        from omni.isaac.nucleus import get_assets_root_path
    except Exception:
        from omni.isaac.core.utils.nucleus import get_assets_root_path

CARTER_CANDIDATES = [
    "/Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd",
    "/Isaac/Robots/Carter/nova_carter_sensors.usd",
    "/Isaac/Robots/Carter/nova_carter.usd",
]

PALETTE = {"wall": (196, 84, 58), "floor": (58, 94, 140), "rack": (232, 150, 62),
           "door": (120, 210, 120), "context": (150, 150, 155), "stair": (210, 200, 90)}
BG = (18, 18, 24)

report = {"stage_opened": False, "asset_root": None, "carter_asset": None, "labelled": 0,
          "semantics": 0, "aisle": None, "seat_z": None, "frames": 0, "render": [],
          "classes": {}, "coverage_pct": {}, "traj": None, "errors": []}

def label_of(prim):
    for a in prim.GetAttributes():
        if a.GetName().split(":")[-1] == "semantic_class":
            v = a.Get()
            if v:
                return str(v)
    return None

def quat_look(eye, target, up=(0, 0, 1)):
    """Quaternion that aims a USD camera (looks down its local -Z, +Y up) from eye toward target."""
    eye = Gf.Vec3d(*eye); tgt = Gf.Vec3d(*target); up = Gf.Vec3d(*up)
    fwd = (tgt - eye).GetNormalized()
    right = Gf.Cross(fwd, up).GetNormalized()
    tup = Gf.Cross(right, fwd)
    m = Gf.Matrix4d(right[0], right[1], right[2], 0,
                    tup[0], tup[1], tup[2], 0,
                    -fwd[0], -fwd[1], -fwd[2], 0,
                    0, 0, 0, 1)
    return Gf.Quatf(m.ExtractRotationQuat())

def add_lights(stage, x0, x1, aisle_y, rack_top):
    """Bright, even warehouse lighting: strong sky dome + sun + a row of overhead bay lights
    hung low in the aisle (below the rack tops) so they light the floor and the robot directly."""
    UsdLux.DomeLight.Define(stage, "/World/Lights/Dome").CreateIntensityAttr(1800.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
    sun.CreateIntensityAttr(1500.0); sun.CreateAngleAttr(2.0)
    UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-65.0, 0.0, 0.0))  # steep, down the aisle (no side-raking blowout)
    bays = 7
    zh = min(rack_top - 0.6, 4.0)        # hang inside the aisle, below the rack tops
    for i in range(bays):
        x = x0 + (x1 - x0) * (i + 0.5) / bays
        r = UsdLux.RectLight.Define(stage, "/World/Lights/Bay%d" % i)
        r.CreateIntensityAttr(6000.0); r.CreateWidthAttr(3.0); r.CreateHeightAttr(3.0)
        xf = UsdGeom.Xformable(r.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(x, aisle_y, zh))
        xf.AddRotateXYZOp().Set(Gf.Vec3f(-90.0, 0.0, 0.0))   # face straight down
    return bays

def hide_ceiling(stage):
    n = 0
    for p in stage.Traverse():
        if p.GetName().startswith("slab"):
            UsdGeom.Imageable(p).MakeInvisible(); n += 1
    return n

def add_semantics(stage):
    n = 0
    if APPLY_SEM is None:
        report["errors"].append("no semantics API available"); return 0
    for p in stage.Traverse():
        lc = label_of(p)
        if lc:
            try:
                APPLY_SEM(p, lc); n += 1
            except Exception as e:
                report["errors"].append("sem %s: %s" % (p.GetName(), e))
    return n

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
    if not racks:
        return 4.8, 7.0, 33.0, 5.0, floor_top
    racks.sort(key=lambda r: (r[2] + r[3]) / 2.0)
    rows = [[racks[0]]]
    for r in racks[1:]:
        if (r[2] + r[3]) / 2 - (rows[-1][-1][2] + rows[-1][-1][3]) / 2 > 2.0:
            rows.append([r])
        else:
            rows[-1].append(r)
    xs = [v for r in racks for v in (r[0], r[1])]
    aisle_y = (max(r[3] for r in rows[0]) + min(r[2] for r in rows[1])) / 2 if len(rows) >= 2 \
        else sum((r[2] + r[3]) / 2 for r in racks) / len(racks)
    return aisle_y, min(xs) + 2.0, max(xs) - 2.0, max(r[4] for r in racks), floor_top

def resolve_carter():
    root = get_assets_root_path()
    if not root:
        return None, None
    for rel in CARTER_CANDIDATES:
        res, _ = omni.client.stat(root + rel)
        if res == omni.client.Result.OK:
            return root, rel
    return root, None

def local_bbox(stage, path):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    return cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()

def colorize(ids, id2lab):
    h, w = ids.shape
    out = np.empty((h, w, 3), np.uint8); out[:] = BG
    counts = {}
    for sid, lab in id2lab.items():
        cls = lab.get("class", "").lower()
        mask = ids == int(sid)
        if cls in PALETTE:
            out[mask] = PALETTE[cls]
        if cls not in ("background", "unlabelled", ""):
            counts[cls] = counts.get(cls, 0) + int(mask.sum())
    return out, counts

def main():
    mark("M4 opening stage")
    ctx = omni.usd.get_context(); ctx.open_stage(USD_PATH)
    for _ in range(20): sim.update()
    stage = ctx.get_stage()
    if stage is None:
        report["errors"].append("stage not opened"); return
    report["stage_opened"] = True
    for p in stage.Traverse():
        if label_of(p):
            report["labelled"] += 1

    report["semantics"] = add_semantics(stage)
    hide_ceiling(stage)
    AISLE_Y, x0, x1, rack_top, floor_top = rack_aisle(stage)
    add_lights(stage, x0, x1, AISLE_Y, rack_top)
    report["aisle"] = [round(AISLE_Y, 2), round(x0, 1), round(x1, 1), round(rack_top, 1)]
    mark("M5 aisle y=%.2f x %.1f..%.1f rack_top=%.1f floor_top=%.2f semantics=%d"
         % (AISLE_Y, x0, x1, rack_top, floor_top, report["semantics"]))

    root, rel = resolve_carter()
    report["asset_root"] = root; report["carter_asset"] = rel
    mark("M6 asset_root=%s carter=%s" % (root, rel))
    if not rel:
        report["errors"].append("Nova Carter asset not found under %s" % root); return

    UsdGeom.Xform.Define(stage, "/World/Robot")
    mover = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Robot"))
    t_op = mover.AddTranslateOp(); t_op.Set(Gf.Vec3d(x0, AISLE_Y, 0.0))
    mover.AddRotateZOp().Set(YAW)
    carter = stage.DefinePrim("/World/Robot/Carter")
    carter.GetReferences().AddReference(root + rel)
    for _ in range(40): sim.update()
    bb = local_bbox(stage, "/World/Robot/Carter")
    seat_z = floor_top - (bb.GetMin()[2] if not bb.IsEmpty() else 0.0)
    report["seat_z"] = round(seat_z, 3)
    t_op.Set(Gf.Vec3d(x0, AISLE_Y, seat_z))
    sim.update()
    mark("M7 carter seat_z=%.3f size=%s" % (seat_z, None if bb.IsEmpty() else [round(v, 2) for v in bb.GetSize()]))

    if PROBE:
        cams = [str(p.GetPath()) for p in stage.Traverse()
                if p.GetTypeName() == "Camera" and "/World/Robot" in str(p.GetPath())]
        report["cameras"] = cams
        mark("M7p PROBE cameras: %s" % cams[:12]); return

    import omni.replicator.core as rep
    from PIL import Image

    # --- hero camera: FIXED, just inside the start of the aisle and above it, looking down it.
    #     The robot drives away from it and recedes -> motion + factory depth both read.
    #     eye x is clamped to stay inside the building (not buried in the end wall).
    eye = (max(x0 - 3.0, 1.5), AISLE_Y, 1.5)
    tgt = (x0 + 14.0, AISLE_Y, 0.7)
    hero = UsdGeom.Camera.Define(stage, "/World/HeroCam")
    hx = UsdGeom.Xformable(hero)
    hx.AddTranslateOp().Set(Gf.Vec3d(*eye)); hx.AddOrientOp().Set(quat_look(eye, tgt))
    hero.CreateFocalLengthAttr(20.0)
    hero_rp = rep.create.render_product("/World/HeroCam", (960, 540))
    hero_rgb = rep.AnnotatorRegistry.get_annotator("rgb"); hero_rgb.attach(hero_rp)

    # --- onboard camera: child of the robot (travels with it), fixed forward (+X) facing.
    ob = UsdGeom.Camera.Define(stage, "/World/Robot/OnboardCam")
    ox = UsdGeom.Xformable(ob)
    ox.AddTranslateOp().Set(Gf.Vec3d(0.42, 0.0, 0.55))
    ox.AddOrientOp().Set(quat_look((0, 0, 0), (7.0, 0.0, -0.3)))   # local frame (robot yaw=0)
    ob_rp = rep.create.render_product("/World/Robot/OnboardCam", (640, 360))
    ob_rgb = rep.AnnotatorRegistry.get_annotator("rgb"); ob_rgb.attach(ob_rp)
    ob_seg = rep.AnnotatorRegistry.get_annotator("semantic_segmentation"); ob_seg.attach(ob_rp)

    for _ in range(10): sim.update()

    traj = [x0 + (x1 - x0) * i / (FRAMES - 1) for i in range(FRAMES)]
    report["traj"] = [round(x, 1) for x in traj]
    hero_frames, perc_frames = [], []
    totals = {}; px = 640 * 360

    for i in range(FRAMES):
        x = traj[i]
        t_op.Set(Gf.Vec3d(x, AISLE_Y, seat_z))
        for _ in range(3): sim.update()
        rep.orchestrator.step(rt_subframes=12)
        for _ in range(1): sim.update()

        hd = hero_rgb.get_data()
        if hd is not None and len(hd):
            him = Image.fromarray(hd[..., :3])
            him.save(os.path.join(DRIVE, "f%03d.png" % i)); hero_frames.append(him.copy())
            if i == FRAMES // 3:
                him.save(os.path.join(OUT, "nova_hero.png")); report["render"].append("nova_hero.png")

        rd = ob_rgb.get_data(); sd = ob_seg.get_data()
        if rd is not None and len(rd) and isinstance(sd, dict):
            ids = np.asarray(sd["data"]); id2lab = sd["info"]["idToLabels"]
            seg_rgb, counts = colorize(ids, id2lab)
            for c, v in counts.items(): totals[c] = totals.get(c, 0) + v
            combo = Image.new("RGB", (1280, 360))
            combo.paste(Image.fromarray(rd[..., :3]), (0, 0)); combo.paste(Image.fromarray(seg_rgb), (640, 0))
            combo.save(os.path.join(OB, "f%03d.png" % i)); perc_frames.append(combo)
            if i == FRAMES // 3:
                combo.save(os.path.join(OUT, "nova_perceive_hero.png"))
        report["frames"] += 1
        mark("  frame %d/%d x=%.2f" % (i + 1, FRAMES, x))

    if hero_frames:
        hero_frames[0].save(os.path.join(OUT, "nova_drive.gif"), save_all=True,
                            append_images=hero_frames[1:], duration=110, loop=0)
        report["render"].append("nova_drive.gif")
    if perc_frames:
        small = [f.resize((900, 253)) for f in perc_frames]
        small[0].save(os.path.join(OUT, "nova_perceive.gif"), save_all=True,
                      append_images=small[1:], duration=150, loop=0)
        report["render"].append("nova_perceive.gif")
    report["classes"] = totals
    report["coverage_pct"] = {c: round(100.0 * v / (report["frames"] * px), 1)
                              for c, v in totals.items()} if report["frames"] else {}
    mark("M8 done frames=%d coverage=%s" % (report["frames"], report["coverage_pct"]))

try:
    main()
except Exception as e:
    report["errors"].append("main: %s: %s" % (type(e).__name__, e)); mark("ERROR: %s" % e)
finally:
    json.dump(report, open(os.path.join(OUT, "nova_report.json"), "w"), indent=1)
    print("REPORT:", json.dumps(report), flush=True)
    sim.close()
