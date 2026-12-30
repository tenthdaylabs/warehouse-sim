"""Film a NVIDIA Nova Carter AMR working an aisle of NVIDIA's photorealistic warehouse.

MODE=render  : cinematic chase clip of the robot driving (shelves stream past = speed).
MODE=detect  : a slow navigating drive -- the robot weaves left/right down the aisle, its nose
               steering into each turn, and swings wide around an obstacle in its path while its
               AI perception overlay labels the racks, pallets, boxes and forklift. The obstacle
               it is avoiding flashes red. This is the "sees and avoids" shot.
MODE=probe   : 4-direction scouting shots from a mid-floor point.

Env: AXIS, LANE, START, END, FRAMES, CAMBACK, CAMUP, CAMSIDE, WH, PX, PY
     SWAY (weave amplitude m), CYC (weave cycles), AVAMP (avoid swing m), UAV (avoid point 0..1), AVW (avoid width)
Outputs in ./out/ : wh_report.json, wh_hero.png, wh_drive.gif, wh_detect.gif, dir_*.png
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

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
DR = os.path.join(OUT, "wh"); os.makedirs(DR, exist_ok=True)

MODE = os.environ.get("MODE", "render")
AXIS = os.environ.get("AXIS", "x")
LANE = float(os.environ.get("LANE", "0"))
START = float(os.environ.get("START", "-21"))
END = float(os.environ.get("END", "-2"))
FRAMES = int(os.environ.get("FRAMES", "44"))
CAMBACK = float(os.environ.get("CAMBACK", "4.5"))
CAMUP = float(os.environ.get("CAMUP", "1.9"))
CAMSIDE = float(os.environ.get("CAMSIDE", "-2.5"))
WH = int(os.environ.get("WH", "0"))
SWAY = float(os.environ.get("SWAY", "1.05"))     # gentle left/right weave amplitude (m)
CYC = float(os.environ.get("CYC", "1.6"))        # weave cycles over the run
AVAMP = float(os.environ.get("AVAMP", "1.6"))    # how wide it swings to avoid (m)
UAV = float(os.environ.get("UAV", "0.6"))        # where in the run the avoid happens (0..1)
AVW = float(os.environ.get("AVW", "0.11"))       # avoid manoeuvre width

WH_CANDIDATES = [
    "/Isaac/Environments/Simple_Warehouse/full_warehouse.usd",
    "/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd",
    "/Isaac/Environments/Simple_Warehouse/warehouse_multiple_shelves.usd",
    "/Isaac/Environments/Simple_Warehouse/warehouse.usd",
]
CARTER = "/Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd"
LABEL_RULES = [("rack", ("rack", "shelf")), ("box", ("cardbox", "carton", "cardboard")),
               ("pallet", ("palette", "pallet")), ("forklift", ("forklift",))]
COLORS = {"rack": (255, 165, 0), "box": (255, 210, 60), "pallet": (0, 210, 210), "forklift": (200, 90, 235)}

report = {"warehouse": None, "carter_seat": None, "frames": 0, "render": [], "labeled": 0, "errors": []}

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

def add_labels(stage):
    chosen, n = [], 0
    for p in stage.Traverse():
        nm = p.GetName().lower()
        cls = None
        for c, keys in LABEL_RULES:
            if any(k in nm for k in keys): cls = c; break
        if not cls:
            continue
        path = str(p.GetPath())
        if any(path.startswith(a + "/") for a in chosen):   # object-level only, skip sub-meshes
            continue
        if APPLY_SEM:
            try:
                APPLY_SEM(p, cls); chosen.append(path); n += 1
            except Exception:
                pass
    return n

def draw_boxes(rgb, bb, avoiding=False):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.fromarray(rgb[..., :3]).convert("RGB")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        font = ImageFont.load_default()
    W, H = img.size
    data = bb.get("data"); info = bb.get("info") or {}
    id2lab = info.get("idToLabels") or {}
    if data is None or not len(data):
        return np.asarray(img)
    def lab_of(sid):
        v = id2lab.get(sid) or id2lab.get(str(sid)) or id2lab.get(int(sid) if str(sid).isdigit() else sid)
        if isinstance(v, dict): return (v.get("class") or "").lower()
        return (str(v) if v else "").lower()
    cand = []
    for row in data:
        try:
            sid = row["semanticId"]; x0 = int(row["x_min"]); y0 = int(row["y_min"]); x1 = int(row["x_max"]); y1 = int(row["y_max"])
        except Exception:
            continue
        cls = lab_of(sid)
        if cls not in COLORS: continue
        x0 = max(0, x0); y0 = max(0, y0); x1 = min(W - 1, x1); y1 = min(H - 1, y1)
        w, h = x1 - x0, y1 - y0
        if w < 30 or h < 30: continue                          # drop tiny clutter
        if w * h > 0.72 * W * H: continue                      # drop frame-filling boxes
        cand.append((w * h, x0, y0, x1, y1, cls))
    cand.sort(reverse=True)
    shown = cand[:22]                                          # the prominent detections
    # the "threat": the nearest obstacle dead ahead (big, centred, low in frame)
    threat = -1
    if avoiding:
        best = 0
        for idx, (area, x0, y0, x1, y1, cls) in enumerate(shown):
            bottom = y1                                        # nearest = biggest, low in frame
            if bottom > 0.45 * H and area > best:
                best = area; threat = idx
    for idx, (area, x0, y0, x1, y1, cls) in enumerate(shown):
        if idx == threat:
            d.rectangle([x0, y0, x1, y1], outline=(255, 40, 40), width=5)
            tag = "avoiding"
            tw = int(d.textlength(tag, font=font)) if hasattr(d, "textlength") else len(tag) * 8
            d.rectangle([x0, max(0, y0 - 18), x0 + tw + 10, y0], fill=(255, 40, 40))
            d.text((x0 + 5, max(0, y0 - 18)), tag, fill=(255, 255, 255), font=font)
            continue
        col = COLORS[cls]
        d.rectangle([x0, y0, x1, y1], outline=col, width=3)
        if area >= 2600:                                       # label only the bigger ones (keeps it readable)
            tw = int(d.textlength(cls, font=font)) if hasattr(d, "textlength") else len(cls) * 8
            d.rectangle([x0, max(0, y0 - 17), x0 + tw + 8, y0], fill=col)
            d.text((x0 + 4, max(0, y0 - 17)), cls, fill=(20, 20, 20), font=font)
    return np.asarray(img)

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
    floor = 0.0
    cx = float(os.environ.get("CX", "0")); cy = float(os.environ.get("CY", "0"))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])

    if MODE == "detect":
        report["labeled"] = add_labels(stage)
        mark("labeled %d objects" % report["labeled"])

    # optional crate dropped in the lane so the avoid manoeuvre is a real obstacle, not empty floor
    if int(os.environ.get("OBST", "0")):
        along = START + (END - START) * UAV
        oy = float(os.environ.get("OY", str(LANE)))
        osz = float(os.environ.get("OSZ", "0.75"))
        opos = Gf.Vec3d(along, oy, osz / 2) if AXIS == "x" else Gf.Vec3d(oy, along, osz / 2)
        cu = UsdGeom.Cube.Define(stage, "/World/Obstacle"); cu.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(cu); xf.AddTranslateOp().Set(opos); xf.AddScaleOp().Set(Gf.Vec3f(osz, osz, osz))
        cu.CreateDisplayColorAttr([Gf.Vec3f(0.82, 0.54, 0.24)])
        if APPLY_SEM:
            try:
                APPLY_SEM(stage.GetPrimAtPath("/World/Obstacle"), "box")
            except Exception:
                pass
        report["obstacle"] = [round(along, 2), round(oy, 2)]
        mark("obstacle at %.1f,%.1f" % (along, oy))

    UsdGeom.Xform.Define(stage, "/World/Robot")
    mover = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Robot"))
    t_op = mover.AddTranslateOp(); t_op.Set(Gf.Vec3d(cx, cy, 0.0))
    yaw = {"x+": 0.0, "x-": 180.0, "y+": 90.0, "y-": -90.0}[AXIS + ("+" if END >= START else "-")]
    rot_op = mover.AddRotateZOp(); rot_op.Set(yaw)   # updated per-frame so the nose steers into turns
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
        xf = UsdGeom.Xformable(cam)
        hdist = ((eye[0] - tgt[0]) ** 2 + (eye[1] - tgt[1]) ** 2) ** 0.5
        up = (0, 1, 0) if (eye[2] - tgt[2]) > 3 * max(hdist, 0.01) else (0, 0, 1)
        xf.AddTranslateOp().Set(Gf.Vec3d(*eye)); xf.AddOrientOp().Set(quat_look(eye, tgt, up=up))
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
        px = float(os.environ.get("PX", "-14")); py = float(os.environ.get("PY", "0"))
        for nm, dx, dy in [("px", 1, 0), ("nx", -1, 0), ("py", 0, 1), ("ny", 0, -1)]:
            img = shoot("/World/P_" + nm, (px, py, 1.6), (px + dx * 14, py + dy * 14, 1.0), focal=16.0)
            if img: img.save(os.path.join(OUT, "dir_%s.png" % nm)); report["render"].append("dir_%s.png" % nm)
        mark("probe done"); return

    # chase camera that follows the robot
    d = {"x": Gf.Vec3d(1, 0, 0), "y": Gf.Vec3d(0, 1, 0)}[AXIS]
    if END < START: d = -d
    perp = Gf.Vec3d(-d[1], d[0], 0)
    hero = UsdGeom.Camera.Define(stage, "/World/HeroCam"); hero.CreateFocalLengthAttr(18.0)
    ht = UsdGeom.Xformable(hero).AddTranslateOp(); ho = UsdGeom.Xformable(hero).AddOrientOp()
    hrp = rep.create.render_product("/World/HeroCam", (960, 540))
    hrgb = rep.AnnotatorRegistry.get_annotator("rgb"); hrgb.attach(hrp)
    detect = MODE == "detect"
    if detect:
        bbox = rep.AnnotatorRegistry.get_annotator("bounding_box_2d_tight"); bbox.attach(hrp)
    for _ in range(10): sim.update()

    def path_pos(u):
        s = START + (END - START) * u
        lat = LANE + SWAY * math.sin(u * CYC * 2 * math.pi) - AVAMP * math.exp(-((u - UAV) / AVW) ** 2)
        return Gf.Vec3d(s, lat, seat) if AXIS == "x" else Gf.Vec3d(lat, s, seat)

    frames = []
    for i in range(FRAMES):
        u = i / (FRAMES - 1)
        p = path_pos(u)
        t_op.Set(p)
        nxt = path_pos(min(1.0, u + 1.0 / (FRAMES - 1)))        # steer the nose into the turn
        dv = nxt - p
        if dv.GetLength() > 1e-6:
            rot_op.Set(math.degrees(math.atan2(dv[1], dv[0])))
        eye = p - d * CAMBACK + Gf.Vec3d(0, 0, CAMUP) + perp * CAMSIDE
        tgt = p + d * 2.0 + Gf.Vec3d(0, 0, 0.3)
        ht.Set(eye); ho.Set(quat_look((eye[0], eye[1], eye[2]), (tgt[0], tgt[1], tgt[2])))
        for _ in range(3): sim.update()
        rep.orchestrator.step(rt_subframes=12)
        for _ in range(1): sim.update()
        hd = hrgb.get_data()
        if hd is not None and len(hd):
            arr = hd[..., :3]
            if detect:
                try:
                    arr = draw_boxes(hd, bbox.get_data(), avoiding=abs(u - UAV) < AVW * 1.7)
                except Exception as e:
                    report["errors"].append("draw %d: %s" % (i, e))
            im = Image.fromarray(arr); im.save(os.path.join(DR, "f%03d.png" % i)); frames.append(im.copy())
            if i == FRAMES // 3: im.save(os.path.join(OUT, "wh_hero.png"))
        report["frames"] += 1
        mark("  frame %d/%d u=%.2f" % (i + 1, FRAMES, u))
    if frames:
        small = [f.resize((560, 315)) for f in frames]
        pal = small[0].convert("P", palette=Image.ADAPTIVE, colors=160)
        q = [f.quantize(palette=pal, dither=Image.NONE) for f in small]
        name = "wh_detect.gif" if detect else "wh_drive.gif"
        q[0].save(os.path.join(OUT, name), save_all=True, append_images=q[1:], duration=90, loop=0, optimize=True)
        report["render"].append(name)
    mark("M8 done frames=%d labeled=%d" % (report["frames"], report["labeled"]))

try:
    main()
except Exception as e:
    report["errors"].append("%s: %s" % (type(e).__name__, e)); mark("ERROR %s" % e)
finally:
    json.dump(report, open(os.path.join(OUT, "wh_report.json"), "w"), indent=1)
    print("REPORT:", json.dumps(report), flush=True)
    sim.close()
