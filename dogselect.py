"""Choosing photos: fold copies and bursts into stacks, and rank the frames of a stack.

The unit here is the photo, not the dog crop. Stage `stack` works only from what the
index already holds (capture time, file names, dog boxes and their embeddings); it never
opens a photo.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

# The part of a file name that the camera chose: DSC_1234, _DSC1234, IMG_1234, P1234567,
# ABCD1234. An export usually keeps it ("DSC_1234-edit.jpg", "DSC_1234 copy 2.jpg").
_CORE = re.compile(r"(_?dsc[_-]?\d{4,5}|img[_-]?\d{4,6}|pxl_\d{8}_\d{6,9}|p\d{7}|dji_\d{4}|gopr\d{4}|[a-z0-9_]{4}\d{4})", re.I)

SCHEMA = """
CREATE TABLE IF NOT EXISTS photo(
  asset_id TEXT PRIMARY KEY, shoot TEXT, day TEXT, stack_id INTEGER, pos INTEGER,
  same_as TEXT, edited_any INTEGER, n_dogs INTEGER, pre REAL, quality REAL);
CREATE INDEX IF NOT EXISTS photo_stack ON photo(stack_id);
CREATE INDEX IF NOT EXISTS photo_shoot ON photo(shoot);
CREATE TABLE IF NOT EXISTS stars(asset_id TEXT PRIMARY KEY, at TEXT);
CREATE TABLE IF NOT EXISTS star_batches(id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, n INTEGER,
  downloaded INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS star_batch_items(batch INTEGER, asset_id TEXT, PRIMARY KEY(batch, asset_id));
"""


def prepare_db(con):
    con.executescript(SCHEMA)
    if "is_edit" not in [r[1] for r in con.execute("PRAGMA table_info(photo)")]:
        con.execute("ALTER TABLE photo ADD COLUMN is_edit INTEGER DEFAULT 0")
    if "downloaded" not in [r[1] for r in con.execute("PRAGMA table_info(star_batches)")]:
        con.execute("ALTER TABLE star_batches ADD COLUMN downloaded INTEGER DEFAULT 0")
    con.commit()


def core_of(name: str) -> str:
    """The camera's own part of a file name, lower-case, or '' if there is none."""
    m = _CORE.search(os.path.splitext(name)[0])
    core = re.sub(r"[_-]", "", m.group(1).lower()) if m else ""
    # digits only is as likely a date as a frame number: every file of that day shares it
    return "" if core.isdigit() else core


def seconds_of(taken: str) -> float | None:
    try:
        return datetime.fromisoformat((taken or "")[:19]).timestamp()
    except ValueError:
        return None


def cmd_stack(args, db_open, edited_name, raw_ext=frozenset()):
    """Fold photos into stacks: copies of the same shot, bursts, and later frames of the
    same pose. Fills the `photo` table from scratch each time; stars are kept elsewhere."""
    con = db_open(args.work)
    prepare_db(con)
    assets = con.execute(
        "SELECT id, folder, taken_at, edited, n_dogs FROM assets"
        " WHERE n_dogs > 0 AND source='folder'").fetchall()
    if not assets:
        raise SystemExit("stack: no dog photos in the index yet")
    ids = [a["id"] for a in assets]
    at = {a: i for i, a in enumerate(ids)}
    n = len(ids)
    name = [os.path.basename(a) for a in ids]
    folder = [a["folder"] or "" for a in assets]
    when = [seconds_of(a["taken_at"]) for a in assets]
    day = [(a["taken_at"] or "")[:10] for a in assets]
    # a TIFF is always something a person exported
    edited = np.array([(bool(a["edited"]) if a["edited"] is not None else edited_name(nm))
                       or nm.lower().endswith((".tif", ".tiff")) for a, nm in zip(assets, name)])
    raw = [os.path.splitext(nm)[1].lower() in raw_ext for nm in name]
    n_dogs = np.array([a["n_dogs"] for a in assets])
    core = [core_of(nm) for nm in name]

    # One look per photo: its biggest dog. Enough to tell "the same frame again" and
    # "the same pose a moment later" from "something else".
    dim = len(np.frombuffer(con.execute("SELECT emb FROM dogs LIMIT 1").fetchone()[0], np.float32))
    E = np.zeros((n, dim), np.float32)
    big = np.zeros(n, np.float32)
    box = np.zeros((n, 4), np.float32)
    pre = np.zeros(n, np.float32)          # how good the frame looks to the old measures
    for r in con.execute(
            "SELECT asset_id, emb, x1, y1, x2, y2, sharp, img_sharp, coalesce(face, 0.5) AS face,"
            " coalesce(junk, 0) AS junk FROM dogs"):
        i = at.get(r["asset_id"])
        if i is None:
            continue
        area = (r["x2"] - r["x1"]) * (r["y2"] - r["y1"])
        if area > big[i]:
            big[i] = area
            E[i] = np.frombuffer(r["emb"], np.float32)
            box[i] = (r["x1"], r["y1"], r["x2"], r["y2"])
            focus = min(1.0, r["sharp"] / (r["img_sharp"] + 1e-6))
            pre[i] = r["sharp"] * (0.5 + 0.5 * focus) * (0.4 + 0.6 * r["face"]) * (1 - 0.5 * r["junk"])
    print(f"stack: {n} dog photos, {int(edited.sum())} of them edited or exported files", flush=True)

    # ---- the same shot in another file: an export or edit of a frame, or a backup copy.
    # Capture time has one-second resolution and a burst fires several frames a second,
    # so the second alone never decides it: the camera's file number must agree too, or
    # (for renamed exports) one frame of that second must look clearly more like it than
    # any other.
    parent = list(range(n))

    def top(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_second = defaultdict(list)
    for i in range(n):
        if when[i] is not None:
            by_second[int(when[i])].append(i)
    by_name = by_look = by_twin = 0
    for group in by_second.values():
        if len(group) < 2:
            continue
        for a in group:
            for b in group:
                if a >= b or n_dogs[a] != n_dogs[b] or top(a) == top(b):
                    continue
                sim = float(E[a] @ E[b])
                if core[a] and core[a] == core[b] and sim >= args.same_shot_sim:
                    parent[top(a)] = top(b)
                    by_name += 1
                elif sim >= 0.985 and float(np.abs(box[a] - box[b]).max()) <= 0.03 \
                        and not (core[a] and core[b]) \
                        and (edited[a] or edited[b] or folder[a] != folder[b]):
                    # (two different camera numbers are two frames of a burst, however alike)
                    # the same picture, as far as the index can tell
                    parent[top(a)] = top(b)
                    by_twin += 1
        # an edit whose name no longer shows the frame number
        for a in group:
            if not edited[a] or top(a) != a or any(top(b) == a for b in group if b != a):
                continue
            cand = [b for b in group if b != a and not edited[b] and n_dogs[b] == n_dogs[a]
                    and not (core[a] and core[b])]
            if not cand:
                continue
            sims = sorted(((float(E[a] @ E[b]), b) for b in cand), reverse=True)
            if sims[0][0] >= args.same_shot_sim and (len(sims) == 1 or sims[0][0] - sims[1][0] >= 0.03):
                parent[top(a)] = top(sims[0][1])
                by_look += 1
    sets = defaultdict(list)
    for i in range(n):
        sets[top(i)].append(i)
    # the file a set is known by: the frame as it left the camera (never the edit)
    lead = np.arange(n)
    edited_any = edited.copy()
    for members in sets.values():
        if len(members) == 1:
            continue
        original = sorted(members, key=lambda i: (not raw[i], edited[i], len(ids[i]), ids[i]))[0]
        for i in members:
            lead[i] = original
        edited_any[original] = edited[members].any()
    copies = int((lead != np.arange(n)).sum())
    print(f"stack: {copies} files are another copy of a frame already listed "
          f"({by_name} matched by time + file number, {by_twin} by time + identical picture, "
          f"{by_look} by time + look)", flush=True)

    # ---- stacks: a burst, plus later frames of the same pose in the same shoot
    shoots = defaultdict(list)
    for i in range(n):
        if lead[i] == i:
            shoots[(folder[i], day[i])].append(i)
    stack_of = np.full(n, -1)
    n_stacks = undated = 0
    for key in sorted(shoots):
        frames = sorted(shoots[key], key=lambda i: (when[i] is None, when[i] or 0.0, name[i]))
        first = prev = None
        for i in frames:
            join = False
            if prev is not None:
                # the detector sometimes sees a second dog in one frame of a burst and not
                # in the next: a frame that still looks the same stays in the stack
                count = n_dogs[i] == n_dogs[prev]
                gap = None if when[i] is None or when[prev] is None else when[i] - when[prev]  # type: ignore[operator]
                near, start = float(E[i] @ E[prev]), float(E[i] @ E[first])
                if gap is not None and gap <= args.burst_gap:
                    join = near >= (args.burst_sim if count else args.near_sim)
                elif gap is not None and gap <= args.near_gap:
                    join = near >= args.near_sim
                elif gap is None or gap <= args.pose_gap:
                    join = count and near >= args.pose_sim and start >= args.pose_sim - 0.1
            if join:
                stack_of[i] = stack_of[prev]
            else:
                stack_of[i] = n_stacks
                n_stacks += 1
                first = i
            prev = i
            undated += when[i] is None
    for i in range(n):
        if lead[i] != i:
            stack_of[i] = stack_of[lead[i]]

    # ---- order inside a stack: the old measures, compared only within the stack
    members = defaultdict(list)
    for i in range(n):
        if lead[i] == i:
            members[int(stack_of[i])].append(i)
    pos = np.zeros(n, int)
    for frames in members.values():
        for k, i in enumerate(sorted(frames, key=lambda i: -pre[i])):
            pos[i] = k
    con.execute("DELETE FROM photo")
    con.executemany(
        "INSERT INTO photo(asset_id, shoot, day, stack_id, pos, same_as, edited_any, n_dogs, pre, is_edit)"
        " VALUES(?,?,?,?,?,?,?,?,?,?)",
        [(ids[i], folder[lead[i]] + "\x1f" + day[lead[i]], day[lead[i]], int(stack_of[i]), int(pos[i]),
          None if lead[i] == i else ids[lead[i]], int(edited_any[lead[i]]), int(n_dogs[i]), float(pre[i]),
          int(edited[i]))
         for i in range(n)])
    # a star always sits on the frame itself, also when the file it was given to has
    # since been recognised as a copy of another
    con.execute("INSERT OR IGNORE INTO stars(asset_id, at) SELECT p.same_as, s.at FROM stars s"
                " JOIN photo p ON p.asset_id=s.asset_id WHERE p.same_as IS NOT NULL")
    con.execute("DELETE FROM stars WHERE asset_id IN (SELECT asset_id FROM photo WHERE same_as IS NOT NULL)")
    con.commit()
    sizes = Counter(len(v) for v in members.values())
    shown = n - copies
    print(f"stack: {shown} frames -> {n_stacks} stacks ({100 * (1 - n_stacks / max(1, shown)):.0f}% fewer to look at); "
          f"{sizes[1]} single frames, {sum(v for k, v in sizes.items() if 2 <= k <= 5)} stacks of 2-5, "
          f"{sum(v for k, v in sizes.items() if 6 <= k <= 20)} of 6-20, "
          f"{sum(v for k, v in sizes.items() if k > 20)} larger (largest {max(sizes)})")
    if undated:
        print(f"stack: {undated} frames have no capture time yet and were ordered by file name "
              "(run the dates step to improve this)")
    held = sum(1 for v in members.values() if any(edited_any[i] for i in v))
    print(f"stack: {held} stacks hold a frame that was edited")
    if con.execute("SELECT 1 FROM sqlite_master WHERE name='photo_quality'").fetchone():
        fit(con)      # frames measured earlier keep their score


# ---------------------------------------------------------------- how good is a frame
QUALITY = """
CREATE TABLE IF NOT EXISTS photo_quality(
  asset_id TEXT PRIMARY KEY, head_ok INTEGER, hx1 REAL, hy1 REAL, hx2 REAL, hy2 REAL,
  face_sharp REAL, face_focus REAL, face_light REAL, face_clip REAL, face_vs_frame REAL,
  bg_sharp REAL, bg_busy REAL, bg_bright REAL, w INTEGER, h INTEGER);
"""
FEATURES = ("face_sharp", "face_focus", "face_light", "face_clip", "face_vs_frame", "bg_sharp", "bg_busy", "bg_bright")


def wanted(con) -> list:
    """The frames worth opening, most useful first: every frame of a stack somebody
    already picked from (that is what the score learns from), every frame of a small
    stack, and for a big stack the old favourites plus frames spread across it, so that
    the new score is not limited to what the old one liked."""
    stacks = defaultdict(list)
    for r in con.execute("SELECT asset_id, stack_id, pos, edited_any, day FROM photo WHERE same_as IS NULL"):
        stacks[r["stack_id"]].append(r)
    starred = {r[0] for r in con.execute("SELECT asset_id FROM stars UNION SELECT asset_id FROM star_batch_items")}
    first, rest = [], []
    for frames in stacks.values():
        frames.sort(key=lambda r: r["pos"])
        if any(r["edited_any"] or r["asset_id"] in starred for r in frames):
            first += frames
        elif len(frames) <= 8:
            rest += frames
        else:
            spread = [frames[5 + k * (len(frames) - 6) // 7] for k in range(8)]
            rest += frames[:5] + [r for r in dict.fromkeys(spread)]
    rest.sort(key=lambda r: r["day"] or "", reverse=True)     # newest shoots first
    return [r["asset_id"] for r in first + rest]


def measure_frame(gray, lap, dog, others, head, _=None) -> dict:
    """Numbers for one frame. `gray` and its Laplacian are the whole preview; the boxes
    are in pixels: the dog, every dog, and the head."""
    H, W = gray.shape
    x1, y1, x2, y2 = head
    face, face_lap = gray[y1:y2, x1:x2], lap[y1:y2, x1:x2]
    t = 16
    hh, ww = H - H % t, W - W % t
    tiles = lap[:hh, :ww].reshape(hh // t, t, ww // t, t).var(axis=(1, 3))
    sharpest = float(np.percentile(tiles, 99)) + 1e-6
    fh, fw = face_lap.shape[0] - face_lap.shape[0] % t, face_lap.shape[1] - face_lap.shape[1] % t
    if fh >= t and fw >= t:
        face_sharp = float(np.percentile(face_lap[:fh, :fw].reshape(fh // t, t, fw // t, t).var(axis=(1, 3)), 90))
    else:
        face_sharp = float(face_lap.var()) if face_lap.size else 0.0
    # background: everything outside every dog box
    mask = np.ones((H, W), bool)
    for bx1, by1, bx2, by2 in others:
        mask[by1:by2, bx1:bx2] = False
    tmask = mask[:hh, :ww].reshape(hh // t, t, ww // t, t).all(axis=(1, 3))
    bg_tiles = tiles[tmask]
    bg = gray[mask]
    level = float(face.mean()) if face.size else 0.0
    return dict(
        face_sharp=float(np.log1p(face_sharp)),
        face_focus=min(1.0, face_sharp / sharpest),
        face_light=level / 255,
        face_clip=float(((face > 250) | (face < 6)).mean()) if face.size else 1.0,
        face_vs_frame=level / (float(gray.mean()) + 1e-6),
        bg_sharp=float(np.log1p(np.percentile(bg_tiles, 90))) if bg_tiles.size else 0.0,
        bg_busy=float((bg_tiles > 0.25 * sharpest).mean()) if bg_tiles.size else 0.0,
        bg_bright=float((bg > min(250.0, level + 60)).mean()) if bg.size else 0.0)


def cmd_quality(args, db_open, load, prepare, models):
    """Open the frames worth choosing between and measure what makes a photo of a dog
    good: is the face in focus and well lit, and does the background stay out of the way.
    Reads the photos, so it takes hours for a big library; it can be stopped and started."""
    import io
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    con = db_open(args.work)
    prepare_db(con)
    con.executescript(QUALITY)
    if not con.execute("SELECT 1 FROM photo LIMIT 1").fetchone():
        raise SystemExit("quality: run the stack step first")
    done = {r[0] for r in con.execute("SELECT asset_id FROM photo_quality")}
    todo = [a for a in wanted(con) if a not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"quality: {len(todo)} frames to measure ({len(done)} done before)", flush=True)
    if not todo:
        return fit(con)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    name = "google/owlv2-base-patch16-ensemble"
    proc = Owlv2Processor.from_pretrained(name, cache_dir=models)
    model = Owlv2ForObjectDetection.from_pretrained(name, cache_dir=models).to(dev).eval()
    if dev == "cuda":
        model = model.half()
    words = [["a dog's head"]]
    thumbs = Select(args.work, None, None, None, frozenset(), "")

    def opened(ref):
        try:
            img = prepare(load(ref))
        except Exception as e:
            return ref, None, str(e)[:80]
        p = thumbs.thumb_path(ref)
        if not p.is_file():           # the small picture the Select page shows
            small = img.copy()
            small.thumbnail((640, 640))
            p.parent.mkdir(parents=True, exist_ok=True)
            buf = io.BytesIO()
            small.save(buf, "JPEG", quality=85)
            tmp = p.with_name(p.stem + ".q.tmp")
            tmp.write_bytes(buf.getvalue())
            os.replace(tmp, p)
        return ref, img, None

    t0, n, bad = time.time(), 0, 0
    step = 4
    with ThreadPoolExecutor(args.io_threads) as pool:
        for at in range(0, len(todo), 64):
            got = [g for g in pool.map(opened, todo[at:at + 64])]
            ready = []
            for ref, img, err in got:
                boxes = con.execute("SELECT x1, y1, x2, y2 FROM dogs WHERE asset_id=?", (ref,)).fetchall()
                if img is None or not boxes:
                    bad += 1
                    con.execute("INSERT OR REPLACE INTO photo_quality(asset_id, head_ok) VALUES(?, -1)", (ref,))
                    continue
                W, H = img.size
                # boxes are stored as fractions of the picture, or in pixels of the preview
                rel = max(max(b) for b in boxes) <= 1.5
                px = [tuple(int(round(v * (s if rel else 1))) for v, s in zip(b, (W, H, W, H))) for b in boxes]
                px = [(max(0, a), max(0, b), min(W, c), min(H, d)) for a, b, c, d in px]
                dog = max(px, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                if dog[2] - dog[0] < 16 or dog[3] - dog[1] < 16:
                    bad += 1
                    con.execute("INSERT OR REPLACE INTO photo_quality(asset_id, head_ok) VALUES(?, -1)", (ref,))
                    continue
                ready.append((ref, img, dog, px))
            for k in range(0, len(ready), step):
                part = ready[k:k + step]
                crops = [img.crop(dog) for _, img, dog, _ in part]
                small = []
                for c in crops:
                    c = c.copy()
                    c.thumbnail((480, 480))
                    small.append(c)
                inp = proc(text=words * len(small), images=small, return_tensors="pt").to(dev)
                if dev == "cuda":
                    inp["pixel_values"] = inp["pixel_values"].half()
                with torch.no_grad():
                    out = model(**inp)
                # the picture is padded to a square before it is looked at
                sizes = torch.tensor([(max(c.size), max(c.size)) for c in small])
                found = proc.post_process_grounded_object_detection(
                    outputs=out, target_sizes=sizes, threshold=0.05, text_labels=words * len(small))
                for (ref, img, dog, px), crop, sm, res in zip(part, crops, small, found):
                    gray = np.asarray(img.convert("L"), dtype=np.float32)
                    lap = cv2.Laplacian(gray, cv2.CV_32F)
                    dw, dh = dog[2] - dog[0], dog[3] - dog[1]
                    head, ok = None, 0
                    if len(res["scores"]):
                        b = int(res["scores"].argmax())
                        f = crop.size[0] / sm.size[0]
                        hx1, hy1, hx2, hy2 = (float(v) * f for v in res["boxes"][b])
                        hx1, hy1, hx2, hy2 = max(0, hx1), max(0, hy1), min(dw, hx2), min(dh, hy2)
                        share = (hx2 - hx1) * (hy2 - hy1) / (dw * dh)
                        if 0.01 <= share <= 0.65 and hx2 - hx1 >= 12 and hy2 - hy1 >= 12:
                            head, ok = (int(dog[0] + hx1), int(dog[1] + hy1), int(dog[0] + hx2), int(dog[1] + hy2)), 1
                    if head is None:
                        # no believable head: the sharpest third of the upper part of the dog
                        sw, sh = max(16, dw // 3), max(16, dh // 3)
                        best, head = -1.0, (dog[0], dog[1], dog[0] + sw, dog[1] + sh)
                        for yy in range(dog[1], max(dog[1] + 1, dog[1] + int(dh * 0.6) - sh + 1), max(8, sh // 3)):
                            for xx in range(dog[0], max(dog[0] + 1, dog[2] - sw + 1), max(8, sw // 3)):
                                v = float(lap[yy:yy + sh, xx:xx + sw].var())
                                if v > best:
                                    best, head = v, (xx, yy, xx + sw, yy + sh)
                    m = measure_frame(gray, lap, dog, px, head, None)
                    W, H = img.size
                    con.execute(
                        "INSERT OR REPLACE INTO photo_quality(asset_id, head_ok, hx1, hy1, hx2, hy2, "
                        + ", ".join(FEATURES) + ", w, h) VALUES(" + ",".join("?" * (8 + len(FEATURES))) + ")",
                        (ref, ok, head[0] / W, head[1] / H, head[2] / W, head[3] / H,
                         *[m[f] for f in FEATURES], W, H))
                    n += 1
            con.commit()
            rate = (at + len(got)) / (time.time() - t0)
            left = (len(todo) - at - len(got)) / max(rate, 1e-6) / 60
            print(f"  {at + len(got)}/{len(todo)} frames, {rate:.1f}/s, about {left:.0f} min left", flush=True)
    print(f"quality: {n} frames measured" + (f", {bad} could not be read" if bad else ""))
    fit(con)


def fit(con):
    """Turn the measurements into one number per frame and order every stack by it.
    The weights are learned from the frames people chose before (an original that has an
    edited copy, or a star) against the frames of the same stack they passed over. Three
    kinds of evidence go in: the new measures, the measures the index already had, and
    how the dog in this frame looks compared with the rest of its stack (which is where
    pose and expression show)."""
    import zlib

    from sklearn.linear_model import LogisticRegression

    cols = ", ".join("q." + f for f in FEATURES)
    rows = con.execute(
        f"SELECT p.asset_id, p.stack_id, p.shoot, p.pos, p.pre, p.is_edit, q.head_ok, {cols} FROM photo p"
        " JOIN photo_quality q ON q.asset_id=p.asset_id WHERE p.same_as IS NULL AND q.head_ok >= 0").fetchall()
    if len(rows) < 50:
        print("quality: too few frames measured to score yet")
        return
    at = {r["asset_id"]: i for i, r in enumerate(rows)}
    dim = len(np.frombuffer(con.execute("SELECT emb FROM dogs LIMIT 1").fetchone()[0], np.float32))
    E = np.zeros((len(rows), dim), np.float32)
    old = np.zeros((len(rows), 9), np.float32)
    big = np.zeros(len(rows), np.float32)
    for r in con.execute(
            "SELECT asset_id, emb, sharp, img_sharp, area, clipped, offset, coalesce(expo, 0) AS expo,"
            " coalesce(face, 0.5) AS face, coalesce(junk, 0) AS junk, (x2-x1)*(y2-y1) AS size FROM dogs"):
        i = at.get(r["asset_id"])
        if i is None or r["size"] <= big[i]:
            continue
        big[i] = r["size"]
        E[i] = np.frombuffer(r["emb"], np.float32)
        old[i] = (np.log1p(r["sharp"]), min(1.0, r["sharp"] / (r["img_sharp"] + 1e-6)), r["area"], r["clipped"],
                  r["offset"], r["expo"], r["face"], r["junk"], rows[i]["head_ok"])
    chosen = {r[0] for r in con.execute(
        "SELECT asset_id FROM stars UNION SELECT asset_id FROM star_batch_items"
        " UNION SELECT DISTINCT same_as FROM photo WHERE same_as IS NOT NULL AND edited_any=1")}
    y = np.array([r["asset_id"] in chosen for r in rows])
    # A frame that is itself an edited file teaches the wrong thing ("looks retouched"),
    # whether it was chosen or not: only frames as the camera made them are learned from.
    camera = np.array([not r["is_edit"] for r in rows])
    stack = np.array([r["stack_id"] for r in rows])
    order = np.argsort(stack, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(stack[order])) + 1)

    def versus_stack(X):
        # inside a burst the light and the background are shared: only differences count
        R = X.copy()
        for g in groups:
            R[g] -= X[g].mean(0)
        return R
    X = np.array([[r[f] for f in FEATURES] for r in rows], np.float32)
    plain = np.hstack([X, old, versus_stack(X), versus_stack(old)])
    plain = (plain - plain.mean(0)) / (plain.std(0) + 1e-6)
    Z = np.hstack([plain, versus_stack(E) * 5])
    # learn only where there was a real choice: a stack with a chosen frame and others
    use = np.zeros(len(rows), bool)
    for g in groups:
        c = g[camera[g]]
        if len(c) and 0 < y[c].sum() < len(c):
            use[c] = True
    # the order stacks had before this step existed (never the order this step wrote)
    was = np.array([r["pre"] for r in rows], np.float32)

    def first(score, k=1):
        hit = tot = 0
        for g in groups:
            c = g[use[g]]
            if len(c):
                tot += 1
                hit += bool(y[c[np.argsort(-score[c])[:k]]].any())
        return 100 * hit / max(1, tot)
    n_choice = int(sum(1 for g in groups if use[g].any()))
    if n_choice < 100:
        print(f"quality: only {n_choice} stacks show which frame was chosen before (an edited copy next to its "
              "original, or a star). At least 100 are needed to learn from, so stacks keep their order for now. "
              "The measurements are kept and are used as soon as there are enough.")
        con.commit()
        return
    make = lambda: LogisticRegression(C=0.05, class_weight="balanced", max_iter=2000)
    # judged on shoots the weights have not seen: five rounds, each leaving a fifth out
    fold = np.array([zlib.crc32(r["shoot"].encode()) % 5 for r in rows])
    held = np.zeros(len(rows))
    for f in range(5):
        if (use & (fold == f)).any() and y[use & (fold != f)].any():
            held[fold == f] = make().fit(Z[use & (fold != f)], y[use & (fold != f)]).decision_function(Z[fold == f])
    chance = 100 * float(np.mean([y[g[use[g]]].mean() for g in groups if use[g].any()]))
    print(f"quality: {n_choice} stacks show which frame was chosen before. That frame is ranked first by the new "
          f"score in {first(held):.0f}% (old ranking {first(was):.0f}%, chance {chance:.0f}%), "
          f"and among the first three in {first(held, 3):.0f}% (old {first(was, 3):.0f}%)")
    if first(held) < first(was) + 2:
        print("quality: that is no real gain, so stacks keep their old order")
        con.commit()
        return
    score = make().fit(Z[use], y[use]).decision_function(Z)
    quality = 1 / (1 + np.exp(-(score - score.mean()) / (score.std() + 1e-6)))
    con.execute("UPDATE photo SET quality=NULL")
    con.executemany("UPDATE photo SET quality=? WHERE asset_id=?",
                    [(float(q), r["asset_id"]) for q, r in zip(quality, rows)])
    # order of a stack: measured frames by the new score, then the rest as before
    by = defaultdict(list)
    for r in con.execute("SELECT asset_id, stack_id, quality, pre FROM photo WHERE same_as IS NULL"):
        by[r["stack_id"]].append(r)
    new = []
    for frames in by.values():
        frames.sort(key=lambda r: (r["quality"] is None, -(r["quality"] or 0), -r["pre"]))
        new += [(k, r["asset_id"]) for k, r in enumerate(frames)]
    con.executemany("UPDATE photo SET pos=? WHERE asset_id=?", new)
    con.commit()
    print(f"quality: {len(rows)} frames scored; every stack is ordered by the new score where it was measured")


# ---------------------------------------------------------------- the page's side
def write_zip(out, files):
    """Stream the files as one zip, uncompressed (photos do not shrink), to a writer that
    cannot seek. Files that have gone missing are listed in a note inside the zip. If a
    file breaks off while it is being read, the stream is cut short without its proper
    end, so the browser reports a failed download instead of keeping half a photo."""
    import zipfile

    missing = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        try:
            for arc, path in files:
                try:
                    src = open(path, "rb")
                    info = zipfile.ZipInfo.from_file(path, arc)
                except OSError:
                    missing.append(arc)
                    continue
                with src, z.open(info, "w", force_zip64=True) as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
            if missing:
                z.writestr("MISSING.txt", "These photos could not be read:\n" + "\n".join(missing) + "\n")
        except OSError:
            out.dead = True
            raise


class Chunked:
    """Writes a response of unknown length in HTTP/1.1 chunks. Only finish() ends it
    properly; a response that stops without it is seen by the browser as failed."""

    def __init__(self, raw):
        self.raw, self.dead = raw, False

    def write(self, data):
        if data and not self.dead:
            self.raw.write(b"%x\r\n" % len(data))
            self.raw.write(data)
            self.raw.write(b"\r\n")
        return len(data)

    def flush(self):
        if not self.dead:
            self.raw.flush()

    def finish(self):
        if not self.dead:
            self.raw.write(b"0\r\n\r\n")


class Select:
    """What the Select view of the review page asks for: shoots, stacks, stars, small
    pictures of whole photos, and the files behind a set of stars."""

    def __init__(self, work, folder, crop_url, render, raw_ext, hidden):
        self.work, self.folder = work, folder
        self.crop_url, self.render, self.raw_ext, self.hidden = crop_url, render, raw_ext, hidden
        self.thumbs = work / "thumbs"
        self.gate = threading.Semaphore(4)      # at most four photos fetched at a time
        self.cache: dict = {}
        self.sizes: dict = {}
        self.shapes: dict = {}
        self.cache_lock = threading.Lock()

    # ---- helpers
    def crops_for(self, con, ids) -> dict:
        """The picture of the biggest dog in each of these photos."""
        out = {}
        ids = list(ids)
        for k in range(0, len(ids), 500):
            part = ids[k:k + 500]
            for a, i, _ in con.execute(
                    "SELECT asset_id, idx, max((x2-x1)*(y2-y1)) FROM dogs WHERE asset_id IN (%s)"
                    " GROUP BY asset_id" % ",".join("?" * len(part)), part):
                out[a] = self.crop_url(a, i)
        return out

    def originals(self, ref: str) -> list:
        """The files that are this shot as the camera made it: the photo itself and, for
        a JPG, the RAW file of the same name next to it."""
        if not self.folder:
            return []
        p = (self.folder / ref).resolve()
        if self.folder not in p.parents:
            return []
        out = [p] if p.is_file() else []
        if p.suffix.lower() not in self.raw_ext:
            try:
                out += [p.parent / n for n in sorted(os.listdir(p.parent))
                        if os.path.splitext(n)[0].lower() == p.stem.lower()
                        and os.path.splitext(n)[1].lower() in self.raw_ext]
            except OSError:
                pass
        return out

    def weight(self, ref: str):
        if ref not in self.sizes:
            files = self.originals(ref)
            self.sizes[ref] = (len(files), sum(f.stat().st_size for f in files))
        return self.sizes[ref]

    def cached(self, key, make):
        with self.cache_lock:
            got = self.cache.get(key)
            if not got or time.time() - got[0] > 60:
                got = self.cache[key] = (time.time(), make())
            return got[1]

    def thumb_path(self, ref: str):
        h = hashlib.sha1(ref.encode()).hexdigest()
        return self.thumbs / h[:2] / (h + ".jpg")

    def shape(self, ref: str):
        """Width / height of a photo whose small picture has been made already. Knowing
        it lets the page lay a row out before the pictures arrive."""
        if ref not in self.shapes:
            try:
                from PIL import Image

                with Image.open(self.thumb_path(ref)) as im:
                    self.shapes[ref] = round(im.width / im.height, 3)
            except Exception:
                return None
        return self.shapes[ref]

    def thumb(self, con, ref: str):
        """A small JPEG of the whole photo, made the first time it is asked for."""
        if not con.execute("SELECT 1 FROM assets WHERE id=? AND source='folder'", (ref,)).fetchone():
            return None
        p = self.thumb_path(ref)
        if p.is_file():
            return p.read_bytes()
        if not self.render:
            return None
        with self.gate:
            if p.is_file():
                return p.read_bytes()
            try:
                data = self.render(ref, 640)
            except Exception:
                return None
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.stem}.{threading.get_ident()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, p)
        return data

    def batch_files(self, con, batch: int) -> list:
        out = []
        for (ref,) in con.execute(
                "SELECT a.ref FROM star_batch_items i JOIN assets a ON a.id=i.asset_id"
                " WHERE i.batch=? ORDER BY a.ref", (batch,)):
            out += [(str(f.relative_to(self.folder)), f) for f in self.originals(ref)]
        return out

    # ---- lists
    def shoots(self, con):
        by: dict = {}
        for r in con.execute(
                "SELECT p.asset_id, p.shoot, p.stack_id, p.pre, p.edited_any, s.asset_id IS NOT NULL AS star"
                " FROM photo p LEFT JOIN stars s ON s.asset_id=p.asset_id WHERE p.same_as IS NULL"):
            g = by.get(r["shoot"])
            if g is None:
                g = by[r["shoot"]] = dict(stacks=set(), ed=set(), photos=0, stars=0, best=-1.0, cover="")
            g["stacks"].add(r["stack_id"])
            g["photos"] += 1
            g["stars"] += r["star"]
            if r["edited_any"]:
                g["ed"].add(r["stack_id"])
            if r["pre"] > g["best"]:
                g["best"], g["cover"] = r["pre"], r["asset_id"]
        crops = self.crops_for(con, [g["cover"] for g in by.values()])
        out = []
        for key, g in by.items():
            folder, _, day = key.partition("\x1f")
            out.append(dict(key=key, name=folder or "(top folder)", day=day, stacks=len(g["stacks"]),
                            photos=g["photos"], edited=len(g["ed"]), stars=g["stars"],
                            crop=crops.get(g["cover"], "")))
        out.sort(key=lambda g: (g["day"] or "0", g["name"]), reverse=True)
        return out

    def dogs(self, con):
        by: dict = {}
        starred = {r[0] for r in con.execute("SELECT asset_id FROM stars")}
        for r in con.execute(
                "SELECT d.label, d.idx, d.score, p.n_dogs, p.stack_id, p.asset_id, p.edited_any FROM dogs d JOIN photo p"
                " ON p.asset_id=d.asset_id WHERE p.same_as IS NULL AND d.score IS NOT NULL"
                " AND d.label NOT LIKE 'Unknown dog %' AND d.label NOT LIKE '%(other dog?)'"
                " AND d.label NOT IN (?, 'Unsorted', 'Not a clean photo')", (self.hidden,)):
            g = by.get(r["label"])
            if g is None:
                g = by[r["label"]] = dict(stacks=set(), ed=set(), photos=0, stars=0, best=(-1, -1.0), cover="")
            g["stacks"].add(r["stack_id"])
            g["photos"] += 1
            g["stars"] += r["asset_id"] in starred
            if r["edited_any"]:
                g["ed"].add(r["stack_id"])
            # the picture of this very dog (a photo can hold two), from a photo where it is
            # alone if there is one, and its best by the same measure the Overview uses
            rank = (r["n_dogs"] == 1, r["score"] or 0.0)
            if rank > g["best"]:
                g["best"], g["cover"] = rank, self.crop_url(r["asset_id"], r["idx"])
        out = [dict(key=label, name=label, day="", stacks=len(g["stacks"]), photos=g["photos"],
                    edited=len(g["ed"]), stars=g["stars"], crop=g["cover"])
               for label, g in by.items()]
        out.sort(key=lambda g: -g["stacks"])
        return out

    def tiles(self, con, where: str, params: tuple, dog: str = ""):
        """One entry per stack: the frame to show, and what the stack holds."""
        starred = {r[0] for r in con.execute("SELECT asset_id FROM stars")}
        stacks: dict = {}
        for r in con.execute(
                "SELECT p.asset_id, p.stack_id, p.pos, p.same_as, p.edited_any, p.pre, p.quality, a.taken_at"
                " FROM photo p JOIN assets a ON a.id=p.asset_id WHERE " + where, params):
            s = stacks.setdefault(r["stack_id"], dict(frames=[], copies=0))
            if r["same_as"]:
                s["copies"] += 1
            else:
                s["frames"].append(r)
        out = []
        for sid, s in stacks.items():
            frames = sorted(s["frames"], key=lambda r: r["pos"])
            if not frames:
                continue
            stars = [r["asset_id"] for r in frames if r["asset_id"] in starred]
            edited = [r for r in frames if r["edited_any"]]
            # shown: the starred frame, else one that was edited before, else the best
            show = next((r for r in frames if r["asset_id"] in starred), None) or (edited[0] if edited else frames[0])
            times = [r["taken_at"] for r in frames if r["taken_at"]]
            out.append(dict(s=sid, a=show["asset_id"], n=len(frames), c=s["copies"], e=len(edited),
                            star=stars[0] if stars else None, stars=len(stars),
                            t=min(times) if times else "",
                            # the new score where the stack has been measured, else the old measure
                            q=max((r["quality"] for r in frames if r["quality"] is not None), default=None),
                            p=round(max(r["pre"] for r in frames), 2)))
        crops = self.crops_for(con, [t["a"] for t in out])
        if dog:   # looking at one dog: show that dog, not whichever is biggest in the photo
            for a, i in con.execute("SELECT asset_id, idx FROM dogs WHERE label=? AND score IS NOT NULL", (dog,)):
                if a in crops:
                    crops[a] = self.crop_url(a, i)
        for t in out:
            t["crop"] = crops.get(t["a"], "")
            t["r"] = self.shape(t["a"])
        out.sort(key=lambda t: (t["t"] == "", t["t"], t["s"]))
        return out

    def frames(self, con, stack: int):
        starred = {r[0] for r in con.execute("SELECT asset_id FROM stars")}
        rows = con.execute(
            "SELECT p.asset_id, p.pos, p.same_as, p.edited_any, p.pre, p.quality, a.taken_at FROM photo p"
            " JOIN assets a ON a.id=p.asset_id WHERE p.stack_id=? ORDER BY p.pos", (stack,)).fetchall()
        copies = defaultdict(list)
        for r in rows:
            if r["same_as"]:
                copies[r["same_as"]].append(r["asset_id"])
        crops = self.crops_for(con, [r["asset_id"] for r in rows])
        return [dict(a=r["asset_id"], name=r["asset_id"].rsplit("/", 1)[-1], t=(r["taken_at"] or "")[:19],
                     e=bool(r["edited_any"]), star=r["asset_id"] in starred, copies=copies.get(r["asset_id"], []),
                     q=r["quality"],
                     crop=crops.get(r["asset_id"], "")) for r in rows if not r["same_as"]]

    def star_state(self, con):
        refs = [r[0] for r in con.execute("SELECT a.ref FROM stars s JOIN assets a ON a.id=s.asset_id")]
        files = size = 0
        for ref in refs:
            n, b = self.weight(ref)
            files, size = files + n, size + b
        return dict(n=len(refs), files=files, bytes=size, can_download=bool(self.folder))

    # ---- requests
    def get(self, path: str, q: dict, con):
        one = lambda k: q.get(k, [""])[0]
        if path == "/api/shoots":
            ready = bool(con.execute("SELECT 1 FROM photo LIMIT 1").fetchone())
            by = "dog" if one("by") == "dog" else "shoot"
            items = self.cached(by, lambda: self.dogs(con) if by == "dog" else self.shoots(con)) if ready else []
            return 200, dict(ready=ready, by=by, items=items)
        if path == "/api/select":
            if one("stack"):
                return 200, dict(frames=self.frames(con, int(one("stack"))))
            if one("starred"):
                return 200, dict(title="Starred", tiles=self.tiles(
                    con, "p.stack_id IN (SELECT p2.stack_id FROM photo p2 JOIN stars s ON s.asset_id=p2.asset_id)", ()))
            if one("dog"):
                return 200, dict(title=one("dog"), tiles=self.tiles(
                    con, "p.stack_id IN (SELECT p2.stack_id FROM dogs d JOIN photo p2 ON p2.asset_id=d.asset_id"
                         " WHERE d.label=? AND d.score IS NOT NULL)", (one("dog"),), one("dog")))
            folder, _, day = one("shoot").partition("\x1f")
            return 200, dict(title=(folder or "(top folder)") + (" · " + day if day else ""),
                             tiles=self.tiles(con, "p.shoot=?", (one("shoot"),)))
        if path == "/api/stars":
            return 200, self.star_state(con)
        if path == "/api/batches":
            return 200, [dict(r) for r in con.execute(
                "SELECT id, at, n, downloaded FROM star_batches ORDER BY id DESC LIMIT 200")]
        return None

    def post(self, path: str, body: dict, con):
        """Changes to the stars. The caller holds the page's edit lock."""
        with self.cache_lock:
            self.cache.clear()
        if path == "/api/star":
            row = con.execute("SELECT coalesce(same_as, asset_id) AS lead, stack_id FROM photo WHERE asset_id=?",
                              (str(body.get("asset", "")),)).fetchone()
            if not row:
                return 404, "no such photo"
            if body.get("on"):
                # one star per stack: it moves
                con.execute("DELETE FROM stars WHERE asset_id IN (SELECT asset_id FROM photo WHERE stack_id=?)",
                            (row["stack_id"],))
                con.execute("INSERT OR REPLACE INTO stars(asset_id, at) VALUES(?, datetime('now','localtime'))",
                            (row["lead"],))
            else:
                con.execute("DELETE FROM stars WHERE asset_id=?", (row["lead"],))
            con.commit()
            return 200, dict(star=row["lead"] if body.get("on") else None, **self.star_state(con))
        if path == "/api/star-batch":
            # the stars become a numbered set that can be fetched any number of times
            n = con.execute("SELECT count(*) FROM stars").fetchone()[0]
            if not n:
                return 400, "nothing is starred"
            batch = con.execute(
                "INSERT INTO star_batches(at, n, downloaded) VALUES(datetime('now','localtime'), ?, ?)",
                (n, int(bool(body.get("download"))))).lastrowid
            con.execute("INSERT INTO star_batch_items(batch, asset_id) SELECT ?, asset_id FROM stars", (batch,))
            con.execute("DELETE FROM stars")
            con.commit()
            return 200, dict(id=batch, n=n)
        if path == "/api/star-restore":
            n = con.execute("INSERT OR IGNORE INTO stars(asset_id, at) SELECT asset_id, datetime('now','localtime')"
                            " FROM star_batch_items WHERE batch=?", (int(body.get("id", 0)),)).rowcount
            con.commit()
            return 200, dict(n=n)
        return None
