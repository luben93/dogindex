# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "ultralytics>=8.3",
#   "transformers>=4.45",
#   "torch",
#   "torchvision",
#   "pillow",
#   "pillow-heif",
#   "rawpy",
#   "numpy",
#   "scikit-learn>=1.3",
#   "opencv-python-headless",
#   "psd-tools",
# ]
# ///
"""Index dog photos: find dogs, group them by individual, rank by quality.

Stages (each is resumable and can be re-run):
  scan     list the photos in a folder
  analyze  detect dogs, measure focus/framing, embed each dog crop
  cluster  group dog crops into individual dogs and compute scores
  report   write an HTML gallery + CSV, best photos first per dog
  serve    review page: browse, rename, merge and split the dog groups
  xmp      optional: write the dog names as keywords into .xmp files next to the photos
  stack    for choosing photos: fold copies and bursts into stacks
  quality  for choosing photos: measure face focus, light and background, score the frames
"""
from __future__ import annotations

import argparse
import csv
import html
import io
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIEW_SIDE = 1440  # all measurements happen at this size so sources compare
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".tif", ".tiff"}
RAW_EXT = {".nef", ".nrw", ".cr2", ".cr3", ".arw", ".dng", ".raf", ".orf", ".rw2"}
DOG_CLASS = 16  # COCO
HIDDEN = "__hidden__"  # manual "not a dog / leave out"
JUNK = "Not a clean photo"  # fur close-ups, blur: kept visible, out of every dog group


# ---------------------------------------------------------------- storage
def db_open(work: Path) -> sqlite3.Connection:
    work.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(work / "index.db", timeout=900)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")  # the review page keeps reading while a run writes
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS assets(
          id TEXT PRIMARY KEY, source TEXT, ref TEXT, taken_at TEXT, folder TEXT,
          n_dogs INTEGER, err TEXT);
        CREATE TABLE IF NOT EXISTS dogs(
          asset_id TEXT, idx INTEGER,
          x1 REAL, y1 REAL, x2 REAL, y2 REAL, conf REAL,
          sharp REAL, img_sharp REAL, area REAL, clipped INTEGER,
          offset REAL, expo REAL, emb BLOB,
          label TEXT, suspect INTEGER, score REAL,
          PRIMARY KEY(asset_id, idx));
        CREATE TABLE IF NOT EXISTS suggest(label TEXT PRIMARY KEY, name TEXT, share REAL);
        CREATE TABLE IF NOT EXISTS learned(id INTEGER PRIMARY KEY CHECK(id=1), inputs TEXT);
        CREATE TABLE IF NOT EXISTS snapshots(id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, note TEXT);
        CREATE TABLE IF NOT EXISTS snapshot_labels(
          snap_id INTEGER, asset_id TEXT, idx INTEGER, label TEXT, suspect INTEGER, why TEXT,
          PRIMARY KEY(snap_id, asset_id, idx)) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS history(
          id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, what TEXT, items TEXT);
        CREATE TABLE IF NOT EXISTS rejected(
          asset_id TEXT, idx INTEGER, label TEXT, PRIMARY KEY(asset_id, idx, label));
        CREATE TABLE IF NOT EXISTS manual(
          asset_id TEXT, idx INTEGER, label TEXT, PRIMARY KEY(asset_id, idx));
        """
    )
    for table, col in (("dogs", "face REAL"), ("dogs", "junk REAL"), ("dogs", "warm REAL"), ("assets", "edited INTEGER"), ("suggest", "ratio REAL"),
                       ("manual", "ignored INTEGER DEFAULT 0"),
                       ("manual", "confirmed INTEGER DEFAULT 0"), ("dogs", "why TEXT")):
        if col.split()[0] not in [r[1] for r in con.execute(f"PRAGMA table_info({table})")]:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {col}")
    return con


# ---------------------------------------------------------------- sources
def nikon_preview(path) -> tuple[bytes, int] | None:
    """(jpeg bytes, EXIF orientation) of the ~1620 px preview inside a Nikon NEF.

    The full-size embedded JPEG is several MB per photo; over a network mount that
    transfer is the bottleneck. The MakerNote preview is ~10x smaller and already
    larger than the size everything is measured at.
    """
    import struct

    with open(path, "rb", buffering=1 << 16) as f:
        def ifd(base, off, e):
            f.seek(base + off)
            n = struct.unpack(e + "H", f.read(2))[0]
            raw = f.read(12 * n)
            out = {}
            for k in range(n):
                tag, typ, cnt = struct.unpack(e + "HHI", raw[12 * k : 12 * k + 8])
                val = raw[12 * k + 8 : 12 * k + 12]
                out[tag] = (struct.unpack(e + "H", val[:2])[0] if typ == 3 and cnt == 1
                            else struct.unpack(e + "I", val)[0], cnt)
            return out

        head = f.read(8)
        e = {b"II": "<", b"MM": ">"}.get(head[:2])
        if not e:
            return None
        ifd0 = ifd(0, struct.unpack(e + "I", head[4:8])[0], e)
        orient = ifd0.get(0x0112, (1, 1))[0]
        if 0x8769 not in ifd0:
            return None
        exif = ifd(0, ifd0[0x8769][0], e)
        if 0x927C not in exif:
            return None
        mn = exif[0x927C][0]
        f.seek(mn)
        if f.read(6) != b"Nikon\0":
            return None
        base = mn + 10  # the MakerNote carries its own TIFF header; offsets count from it
        f.seek(base)
        mh = f.read(8)
        me = {b"II": "<", b"MM": ">"}.get(mh[:2])
        if not me:
            return None
        notes = ifd(base, struct.unpack(me + "I", mh[4:8])[0], me)
        if 0x0011 not in notes:
            return None
        prev = ifd(base, notes[0x0011][0], me)
        if 0x0201 not in prev or 0x0202 not in prev:
            return None
        f.seek(base + prev[0x0201][0])
        data = f.read(prev[0x0202][0])
    return (data, orient) if data[:2] == b"\xff\xd8" else None


class Folder:
    def __init__(self, root: str):
        self.root = Path(root).expanduser().resolve()

    def list_assets(self, match=None):
        for d, dirs, files in os.walk(self.root):
            dirs.sort()
            if match and d == str(self.root):  # do not walk top-level folders out of scope
                dirs[:] = [x for x in dirs if match.search(x)]
            folder = os.path.relpath(d, self.root)
            if match and not match.search(folder):
                continue
            stems = {os.path.splitext(f)[0].lower() for f in files
                     if os.path.splitext(f)[1].lower() in IMG_EXT}
            for f in sorted(files):
                stem, ext = os.path.splitext(f)
                ext = ext.lower()
                # RAW+JPEG pair: one shot, index it once (via the JPEG)
                # .psd: the edited working file, indexed next to whatever it was exported to
                if ext in IMG_EXT or ext == ".psd" or (ext in RAW_EXT and stem.lower() not in stems):
                    rel = os.path.join(folder, f) if folder != "." else f
                    yield rel, rel, None, folder

    def load(self, ref: str):
        from PIL import Image

        p = self.root / ref
        if p.suffix.lower() == ".psd":
            # Photoshop working file: use the flattened picture stored inside it
            from psd_tools import PSDImage

            doc = PSDImage.open(p)
            im = doc.topil() if doc.has_preview() else doc.composite()
            if im.mode not in ("RGB", "L"):
                im = im.convert("RGB")
            return im
        if p.suffix.lower() in {".nef", ".nrw"}:
            try:
                got = nikon_preview(p)
            except (OSError, ValueError, KeyError, IndexError, __import__("struct").error):
                got = None
            if got:
                img = Image.open(io.BytesIO(got[0]))
                if max(img.size) >= 1200:  # else fall through to the full-size preview
                    if img.getexif().get(0x0112, 1) == 1 and got[1] in (3, 6, 8):
                        img = img.rotate({3: 180, 6: 270, 8: 90}[got[1]], expand=True)
                    return img
        if p.suffix.lower() in RAW_EXT:
            import rawpy

            with rawpy.imread(str(p)) as raw:  # embedded JPEG: fast, no demosaic
                thumb = raw.extract_thumb()
                flip = raw.sizes.flip
            if thumb.format == rawpy.ThumbFormat.JPEG:
                img = Image.open(io.BytesIO(thumb.data))
                img.draft("RGB", (PREVIEW_SIDE * 2, PREVIEW_SIDE * 2))  # decode at reduced size
            else:
                img = Image.fromarray(thumb.data)
            # The embedded preview often carries no orientation of its own, so a
            # portrait shot would come out sideways; take it from the RAW header.
            if img.getexif().get(0x0112, 1) == 1 and flip in (3, 5, 6):
                img = img.rotate({3: 180, 5: 90, 6: 270}[flip], expand=True)
            return img
        if p.suffix.lower() in {".heic", ".heif"}:
            import pillow_heif

            pillow_heif.register_heif_opener()
        img = Image.open(p)
        img.draft("RGB", (PREVIEW_SIDE * 2, PREVIEW_SIDE * 2))
        return img


def make_source(args):
    if not args.folder:
        sys.exit("pass --folder: the folder that holds the photos")
    return Folder(args.folder), "folder"


def prepare(img, side: int = PREVIEW_SIDE):
    """Upright RGB image with the long side capped at `side`."""
    from PIL import ImageOps

    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((side, side))
    return img


# ---------------------------------------------------------------- quality
def tile_sharpness(lap: np.ndarray, tile: int = 32) -> float:
    """90th percentile of per-tile Laplacian variance.

    A high percentile instead of the mean, so a shallow depth-of-field shot
    with sharp eyes and a soft body still counts as in focus.
    """
    h, w = lap.shape
    h, w = h - h % tile, w - w % tile
    if h < tile or w < tile:
        return float(lap.var()) if lap.size else 0.0
    t = lap[:h, :w].reshape(h // tile, tile, w // tile, tile)
    return float(np.percentile(t.var(axis=(1, 3)), 90))


def measure(gray: np.ndarray, lap: np.ndarray, box) -> dict:
    H, W = gray.shape
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    crop = gray[y1:y2, x1:x2]
    edge = 0.01
    clipped = sum(
        [x1 <= W * edge, y1 <= H * edge, x2 >= W * (1 - edge), y2 >= H * (1 - edge)]
    )
    cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
    # distance to the nearest of: centre, or a rule-of-thirds point
    anchors = [(0.5, 0.5)] + [(a, b) for a in (1 / 3, 2 / 3) for b in (1 / 3, 2 / 3)]
    offset = min(((cx - a) ** 2 + (cy - b) ** 2) ** 0.5 for a, b in anchors)
    return dict(
        sharp=tile_sharpness(lap[y1:y2, x1:x2]),
        area=(x2 - x1) * (y2 - y1) / (W * H),
        clipped=clipped,
        offset=offset,
        expo=float(((crop < 6) | (crop > 249)).mean()) if crop.size else 1.0,
    )


def framing_score(area: float, clipped: int, offset: float) -> float:
    # subject size: too small is a snapshot of a field, too big is a cut-off dog
    if area < 0.15:
        size = area / 0.15
    elif area <= 0.6:
        size = 1.0
    else:
        size = max(0.3, 1 - (area - 0.6) / 0.4 * 0.7)
    return size * max(0.0, 1 - 0.2 * clipped) * max(0.0, 1 - 1.5 * offset)


# ---------------------------------------------------------------- stages
def cmd_scan(args):
    con = db_open(args.work)
    src, kind = make_source(args)
    import time

    n, t_commit = 0, time.time()
    match = re.compile(args.match) if args.match else None
    for aid, ref, taken, folder in src.list_assets(match):
        con.execute(
            "INSERT INTO assets(id, source, ref, taken_at, folder) VALUES(?,?,?,?,?)"
            # files already listed are left untouched: no write, no lock
            " ON CONFLICT(id) DO UPDATE SET folder=excluded.folder WHERE folder IS NOT excluded.folder",
            (aid, kind, ref, taken, folder),
        )
        n += 1
        # short transactions, by count and by the clock: the review page and a running
        # analysis must never wait on the folder walk
        if n % 200 == 0 or time.time() - t_commit > 2:
            con.commit()
            t_commit = time.time()
        if n % 5000 == 0:
            print(f"  {n} listed", flush=True)
    con.commit()
    total = con.execute("SELECT count(*) FROM assets").fetchone()[0]
    print(f"scan: {n} photos seen, {total} in index")


def cmd_analyze(args, src=None, kind=None):
    con = db_open(args.work)
    if src is None:
        src, kind = make_source(args)
    if not con.execute("SELECT 1 FROM assets WHERE n_dogs IS NULL AND err IS NULL AND source=? LIMIT 1",
                       (kind,)).fetchone():
        print("analyze: 0 photos to go", flush=True)  # before the models are loaded for nothing
        return

    import cv2
    import torch
    from transformers import AutoImageProcessor, AutoModel
    from ultralytics import YOLO

    models = HERE / "models"
    models.mkdir(exist_ok=True)
    crops_dir = args.work / "crops"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        torch.set_num_threads(args.threads)
    print(f"analyze: device={dev}", flush=True)

    yolo = YOLO(str(models / args.detector))
    proc = AutoImageProcessor.from_pretrained(args.embedder, cache_dir=models)
    dino = AutoModel.from_pretrained(args.embedder, cache_dir=models).to(dev).eval()

    todo = con.execute(
        "SELECT id, ref FROM assets WHERE n_dogs IS NULL AND err IS NULL AND source=?"
        + (" LIMIT ?" if args.limit else ""),
        (kind, args.limit) if args.limit else (kind,),
    ).fetchall()
    if args.match:  # e.g. do the newest years first
        want = re.compile(args.match)
        folders = dict(con.execute("SELECT id, coalesce(folder, '') FROM assets"))
        todo = [r for r in todo if want.search(folders[r["id"]])]
    if args.name_match:  # e.g. only JPG/PNG/PSD for a quick first pass
        want_n = re.compile(args.name_match, re.I)
        todo = [r for r in todo if want_n.search(r["ref"])]
    # JPG first, and edited/exported ones before camera JPGs: those are the photos
    # somebody already picked, so they are worth having in the index early
    import dogweb as _dw
    _name = lambda r: r["ref"].rsplit("/", 1)[-1]
    # (.psd files are 100+ MB each: after the JPG/PNG files, before the RAW bulk)
    kind_ = lambda r: 0 if re.search(r"\.(jpe?g|png)$", r["ref"], re.I) else \
        1 if r["ref"].lower().endswith(".psd") else 2
    todo.sort(key=lambda r: (kind_(r), not _dw.edited_name(_name(r))))
    print(f"analyze: {len(todo)} photos to go", flush=True)

    def fetch(row):
        try:
            return row["id"], prepare(src.load(row["ref"])), None
        except Exception as e:  # one bad file must not stop the run
            return row["id"], None, f"{type(e).__name__}: {e}"[:300]

    import time

    done = found = 0
    spent = Counter()  # seconds per stage, printed at the end
    with ThreadPoolExecutor(args.io_threads) as pool:
        for i in range(0, len(todo), args.batch):
            t0 = time.perf_counter()
            got = list(pool.map(fetch, todo[i : i + args.batch]))
            spent["load"] += time.perf_counter() - t0
            for aid, img, err in got:
                if err:
                    con.execute("UPDATE assets SET err=? WHERE id=?", (err, aid))
            ok = [(aid, img) for aid, img, err in got if img is not None]
            if ok:
                t0 = time.perf_counter()
                results = yolo.predict(
                    [im for _, im in ok], classes=[DOG_CLASS], conf=args.conf,
                    device=dev, verbose=False,
                )
                spent["detect"] += time.perf_counter() - t0
                t0 = time.perf_counter()
                crops, rows = [], []
                for (aid, img), res in zip(ok, results):
                    boxes = res.boxes.xyxy.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy()
                    con.execute("UPDATE assets SET n_dogs=? WHERE id=?", (len(boxes), aid))
                    if not len(boxes):
                        continue
                    gray = np.asarray(img.convert("L"), dtype=np.float32)
                    lap = cv2.Laplacian(gray, cv2.CV_32F)
                    img_sharp = tile_sharpness(lap)
                    W, H = img.size
                    for k, (box, c) in enumerate(zip(boxes, confs)):
                        m = measure(gray, lap, box)
                        x1, y1, x2, y2 = box
                        crop = img.crop((int(x1), int(y1), int(x2), int(y2)))
                        crops.append(crop)
                        rows.append((aid, k, x1 / W, y1 / H, x2 / W, y2 / H, float(c),
                                     m["sharp"], img_sharp, m["area"], m["clipped"],
                                     m["offset"], m["expo"]))
                        out = crops_dir / aid.replace("/", "_")[:2] / f"{aid.replace('/', '_')}_{k}.jpg"
                        out.parent.mkdir(parents=True, exist_ok=True)
                        small = crop.copy()
                        small.thumbnail((320, 320))
                        small.save(out, quality=82)
                spent["measure"] += time.perf_counter() - t0
                t0 = time.perf_counter()
                if crops:
                    with torch.inference_mode():
                        inp = proc(images=crops, return_tensors="pt").to(dev)
                        emb = dino(**inp).pooler_output
                        emb = torch.nn.functional.normalize(emb, dim=1).cpu().numpy()
                    for r, e in zip(rows, emb):
                        con.execute(
                            "INSERT OR REPLACE INTO dogs(asset_id, idx, x1, y1, x2, y2, conf,"
                            " sharp, img_sharp, area, clipped, offset, expo, emb)"
                            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (*[float(v) if isinstance(v, np.floating) else v for v in r],
                             e.astype(np.float32).tobytes()),
                        )
                    found += len(crops)
                spent["embed"] += time.perf_counter() - t0
            con.commit()
            done += len(got)
            if (i // args.batch) % 10 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)} photos, {found} dogs", flush=True)
    print("analyze: seconds per stage: " + ", ".join(f"{k} {v:.0f}" for k, v in spent.items()))
    errs = con.execute("SELECT count(*) FROM assets WHERE err IS NOT NULL").fetchone()[0]
    print(f"analyze: done. {found} dog crops added, {errs} photos unreadable in total")


GENERIC = {"upload", "library", "photos", "pictures", "bilder", "foton", "dcim", "camera",
           "admin", "import", "raw", "jpg", "jpeg", "export", "edited", "misc", "img"}


def guess_name(folder: str) -> str:
    """Dog-name guess: the nearest folder level that is words rather than a date."""
    parts = [x for x in re.split(r"[\\/]", folder or "") if x]
    for part in reversed(parts[-3:]):
        words = [w for w in re.split(r"[^A-Za-zÀ-ÿ]+", part)
                 if len(w) >= 2 and w.lower() not in GENERIC]
        if words:
            return " ".join(words).title()
    return ""


def load_hints(con, work: Path) -> dict[str, str]:
    """folder -> dog name. Kept in hints.csv so the guesses can be corrected by hand."""
    path = work / "hints.csv"
    hints: dict[str, str] = {}
    if path.exists():
        with open(path, newline="") as f:
            hints = {r["folder"]: r["dog"].strip() for r in csv.DictReader(f)}
    counts = dict(con.execute(
        "SELECT coalesce(a.folder, ''), count(*) FROM dogs d JOIN assets a"
        " ON a.id=d.asset_id GROUP BY 1").fetchall())
    # names.txt (one dog name per line) makes the guess strict: a folder gets a name
    # only when exactly one known dog is mentioned in its path.
    names_file = work / "names.txt"
    known = [n.strip() for n in names_file.read_text().splitlines() if n.strip()] \
        if names_file.exists() else None

    def guess(folder: str) -> str:
        if known is None:
            return guess_name(folder)
        words = set(re.findall(r"[^\W\d_]+", folder.lower()))
        hit = [n for n in known if n.lower() in words]
        return hit[0] if len(hit) == 1 else ""

    for folder in counts:
        hints.setdefault(folder, guess(folder))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["folder", "dog_crops", "dog"])
        for folder in sorted(hints):
            w.writerow([folder, counts.get(folder, 0), hints[folder]])
    return hints


def coat_warmth(path) -> float:
    """How tan/red the coat is, from the middle of the dog crop. Lightness is left out
    on purpose: sun and shade change it more than the difference between two dogs,
    while a tan, sable or golden coat stays warm in any light. Grass is excluded by
    its green cast. Black, white, grey and dark chocolate coats sit near 0, tan near 20+."""
    from PIL import Image

    try:
        im = Image.open(path)
        im.draft("RGB", (96, 96))
        im = im.convert("RGB")
        im.thumbnail((48, 48))
        w, h = im.size
        im = im.crop((w // 4, h // 5, max(w // 4 + 1, w * 3 // 4), max(h // 5 + 1, h * 4 // 5)))
        lab = np.asarray(im.convert("LAB")).reshape(-1, 3)
        a, b = np.median(lab[:, 1].astype(np.int8)), np.median(lab[:, 2].astype(np.int8))
        return float(b + 2 * min(a, 0))
    except Exception:
        return float("nan")


def split_by_coat(idxs, warm, gap, depth=2):
    """Tan dogs out of a group of black ones (and the reverse)."""
    from sklearn.cluster import KMeans

    idxs = np.asarray(idxs)
    ok = ~np.isnan(warm[idxs])
    if depth == 0 or ok.sum() < 10:
        return [idxs]
    km = KMeans(2, n_init=3, random_state=0).fit(warm[idxs[ok]].reshape(-1, 1))
    c = km.cluster_centers_.ravel()
    if abs(c[0] - c[1]) < gap or np.bincount(km.labels_, minlength=2).min() < 5:
        return [idxs]
    side = np.zeros(len(idxs), dtype=int)  # crops without a measurement stay with the first half
    side[ok] = km.labels_
    return [p for h in (0, 1) for p in split_by_coat(idxs[side == h], warm, gap, depth - 1)]


def split_by_photo(idxs, Z, asset):
    """Two dogs in one photo are two dogs. A group in which that keeps happening is
    several dogs photographed together: divide it into as many dogs as share a photo,
    never putting two crops of the same photo in the same part."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import KMeans

    idxs = np.asarray(idxs)
    photos = defaultdict(list)
    for j, i in enumerate(idxs):
        photos[asset[i]].append(j)
    multi = [v for v in photos.values() if len(v) >= 2]
    if len(multi) < max(3, 0.15 * len(photos)):
        return [idxs]
    sizes = sorted((len(v) for v in multi), reverse=True)
    k = max(2, sizes[min(2, len(sizes) - 1)])  # a size reached by at least three photos
    C = KMeans(k, n_init=4, random_state=0).fit(Z[idxs]).cluster_centers_
    part = np.zeros(len(idxs), dtype=int)
    for _ in range(8):
        C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
        S = Z[idxs] @ C.T
        part = S.argmax(1)
        for v in multi:
            r, c = linear_sum_assignment(-S[v])
            part[np.asarray(v)[r]] = c
        C = np.stack([Z[idxs[part == j]].mean(0) if (part == j).any() else C[j] for j in range(k)])
    return [idxs[part == j] for j in range(k) if (part == j).any()]


def index_inputs(con) -> str:
    """Fingerprint of everything in the index a re-learn learns from: the dog crops, their
    photos' dates and folders, and the edits made on the page. Not what a re-learn writes."""
    import hashlib

    h = hashlib.sha256()
    for sql in (
            # a crop that is analysed again gets a new rowid; face and junk are set once
            "SELECT count(*), max(rowid), count(face), count(junk) FROM dogs",
            "SELECT id, folder, taken_at, n_dogs FROM assets WHERE n_dogs > 0 ORDER BY id",
            "SELECT asset_id, idx, label, coalesce(confirmed, 0) FROM manual ORDER BY asset_id, idx",
            "SELECT asset_id, idx, label FROM rejected ORDER BY asset_id, idx, label"):
        h.update(sql.encode())
        for r in con.execute(sql):
            h.update(repr(tuple(r)).encode())
    return h.hexdigest()


def file_inputs(work: Path) -> str:
    """The same for the files a re-learn reads, and for the grouping code itself."""
    import hashlib

    h = hashlib.sha256()
    for p in (work / "hints.csv", work / "names.txt", work / "born.csv", Path(__file__)):
        h.update(hashlib.sha256(p.read_bytes()).digest() if p.exists() else b"-")
    return h.hexdigest()


def cmd_cluster(args):
    con = db_open(args.work)
    # taken before anything is read: an edit made during the run counts as new next time
    inputs = index_inputs(con)
    if args.if_changed:
        was = con.execute("SELECT inputs FROM learned").fetchone()
        if was and was["inputs"] == f"{inputs} {file_inputs(args.work)}":
            print("cluster: no new dogs or edits since the last re-learn, nothing to do")
            return
    from sklearn.cluster import HDBSCAN
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.model_selection import StratifiedKFold

    import time
    from concurrent.futures import ThreadPoolExecutor
    from threadpoolctl import threadpool_limits

    t_ = [time.time()]
    # all cores but one: the NAS itself and the review page must stay responsive
    workers = max(1, (os.cpu_count() or 2) - 1)
    # share of a whole run done when a step ends, for the page's percentage
    done_at = {"load + coat": 3, "two-coat check of named dogs": 10, "folder cross-check": 14,
               "train + assign": 30, "hdbscan": 45, "session naming + joins": 48, "purity": 52,
               "wrong-name check": 94, "suggestions": 99}

    def progress(pct, what):
        print(f"progress: {int(pct)} {what}", flush=True)

    def lap(what):  # DOG_TIMING=1 shows where a regroup spends its time
        if os.environ.get("DOG_TIMING"):
            print(f"  [{time.time() - t_[0]:6.1f}s] {what}", flush=True)
        if what in done_at:
            progress(done_at[what], what)
        t_[0] = time.time()
    rows = con.execute(
        "SELECT d.*, a.folder, a.n_dogs, a.taken_at FROM dogs d JOIN assets a ON a.id=d.asset_id"
        " ORDER BY d.asset_id, d.idx").fetchall()
    if not rows:
        sys.exit("cluster: no dogs in the index yet; run analyze first")
    n = len(rows)
    X = np.stack([np.frombuffer(r["emb"], dtype=np.float32) for r in rows])
    # coat warmth is measured once per crop, from the crop file, and kept in the index
    warm = np.array([np.nan if r["warm"] is None else r["warm"] for r in rows], dtype=np.float64)
    todo_w = [i for i in range(n) if rows[i]["warm"] is None]
    if todo_w:
        def cpath(i):
            a = rows[i]["asset_id"].replace("/", "_")
            return args.work / "crops" / a[:2] / f"{a}_{rows[i]['idx']}.jpg"
        with ThreadPoolExecutor(8) as ex:
            got = list(ex.map(lambda i: coat_warmth(cpath(i)), todo_w))
        warm[todo_w] = got
        con.executemany("UPDATE dogs SET warm=? WHERE asset_id=? AND idx=?",
                        [(None if np.isnan(w) else w, rows[i]["asset_id"], rows[i]["idx"])
                         for i, w in zip(todo_w, got)])
        con.commit()
        print(f"cluster: coat colour measured for {len(todo_w)} new crops")
    lap("load + coat")
    hints = load_hints(con, args.work)
    inputs += " " + file_inputs(args.work)  # after load_hints, which adds new folders to hints.csv
    hint = [hints.get(r["folder"] or "", "") for r in rows]
    label = [""] * n
    suspect = np.zeros(n, dtype=bool)
    clf = None

    # A folder name only vouches for a crop when it is the only dog in the photo.
    trusted = np.array([bool(h) and r["n_dogs"] == 1 for h, r in zip(hint, rows)])
    # Names given by hand in the review page beat everything and train the model too.
    manual = {(r["asset_id"], r["idx"]): r["label"]
              for r in con.execute("SELECT * FROM manual")}  # re-judged every run, see "faults"
    # "Correct, keep" in the review page: never questioned again
    confirmed_keys = {(r["asset_id"], r["idx"]) for r in
                      con.execute("SELECT asset_id, idx FROM manual WHERE coalesce(confirmed, 0) = 1")}
    confirmed = np.array([(r["asset_id"], r["idx"]) in confirmed_keys for r in rows])
    why = [""] * n  # the reason a photo is marked "check"
    fhint = list(hint)  # what the folder says, before hand-given names replace it
    for i, r in enumerate(rows):
        m = manual.get((r["asset_id"], r["idx"]))
        if m:
            hint[i], trusted[i] = m, True
    # One dog, one name: "chip" and "Chip" are the same dog. Every spelling of a
    # name becomes its most used one.
    spelling = {}
    for nm, _ in Counter(h for h in hint if h).most_common():
        spelling.setdefault(nm.casefold(), nm)
    hint = [spelling.get(h.casefold(), h) if h else h for h in hint]
    # A name that covers two clearly different coats is two dogs (a folder with two
    # dogs in it, or a mis-click while merging). One dog's photos hold together even
    # across seasons and clothes; two dogs fall into two unrelated halves. The smaller
    # half becomes its own dog, to be renamed in the review page.
    from sklearn.cluster import KMeans

    junk = np.array([r["junk"] is not None and r["junk"] >= args.junk for r in rows]) & \
        np.array([(r["asset_id"], r["idx"]) not in manual for r in rows])
    trusted &= ~junk
    by_hint = defaultdict(list)
    for i in np.flatnonzero(trusted):
        by_hint[hint[i]].append(int(i))
    to_split = [nm for nm in sorted(h for h in by_hint if h and h != HIDDEN)
                if len(by_hint[nm]) >= 20 and not nm.endswith("(other dog?)")]  # a split-off half is not split again
    # one name per core; each fit on one thread so the cores do not fight
    with threadpool_limits(1), ThreadPoolExecutor(workers) as ex:
        halves = dict(zip(to_split, ex.map(
            lambda nm: KMeans(2, n_init=4, random_state=0).fit_predict(X[by_hint[nm]]), to_split)))
    for nm in to_split:
        idxs = np.array(by_hint[nm])
        half = halves[nm]
        a, b = X[idxs[half == 0]].mean(0), X[idxs[half == 1]].mean(0)
        alike = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        small = int(np.bincount(half, minlength=2).argmin())
        # the half backed by folders carrying the dog's name is the real one; the
        # other half is the stranger (a mixed group merged in by hand, typically)
        backed = [np.mean([fhint[i] == nm for i in idxs[half == h]]) for h in (0, 1)]
        if abs(backed[0] - backed[1]) > 0.05:
            small = int(np.argmin(backed))
        if alike < args.split_sim and (half == small).mean() >= 0.1 and (half == small).sum() >= 25:
            for i in idxs[half == small]:
                hint[i] = f"{nm} (other dog?)"
            print(f"cluster: {nm} holds two different-looking dogs (halves {alike:.2f} alike); "
                  f"{int((half == small).sum())} photos split off as '{nm} (other dog?)'")
    lap("two-coat check of named dogs")
    for i in np.flatnonzero(trusted):
        label[i] = hint[i]
    # "Undo naming" in the review page says: these photos are NOT that dog. They train
    # the model as a look-alike class of their own ("~Name"), so other dogs of the same
    # breed stop being pulled into the name. Nothing is ever labelled with a "~" class.
    rej = defaultdict(set)
    for r in con.execute("SELECT asset_id, idx, label FROM rejected"):
        rej[(r["asset_id"], r["idx"])].add(spelling.get(r["label"].casefold(), r["label"]))
    neg = np.zeros(n, dtype=bool)
    for i, r in enumerate(rows):
        k = rej.get((r["asset_id"], r["idx"]))
        if k and not trusted[i] and not junk[i]:
            hint[i], neg[i] = "~" + sorted(k)[0], True
    counts = Counter(hint[i] for i in np.flatnonzero(trusted | neg) if hint[i] != HIDDEN)
    classes = sorted(c for c, k in counts.items() if k >= args.min_labeled)
    train = np.array([(trusted[i] or neg[i]) and hint[i] in classes for i in range(n)])

    # A folder called "rex 9th birthday" also holds photos of the other dogs at the party.
    # So each named folder is checked by a model that has never seen that folder:
    # photos it confidently recognises as a different named dog lose the folder name
    # and are decided like any other photo.
    is_manual = np.array([(r["asset_id"], r["idx"]) in manual for r in rows])
    folder_of = np.array([r["folder"] or "" for r in rows])
    hint_arr = np.array(hint)
    demoted = 0
    faults = []  # hand-named photos that look like another dog: most likely a mis-click
    # one model per folder: do it in a compact projection or it takes minutes
    Xp = PCA(n_components=min(128, train.sum() - 1), random_state=0).fit(X[train]).transform(X) \
        if train.sum() > 200 else X
    # folders are held out a dozen at a time: one model per folder took six minutes
    uniq_f = sorted(set(folder_of[train]))
    fold_f = {f: k % 12 for k, f in enumerate(uniq_f)}
    fold_i = np.array([fold_f.get(f, -1) for f in folder_of])
    total_ = Counter(hint_arr[train].tolist())
    def held_out(f):  # one dozen of the folders held out; the twelve run side by side
        te = np.flatnonzero(train & (fold_i == f))
        tr = np.flatnonzero(train & (fold_i != f))
        if not len(te) or len(set(hint_arr[tr])) < 2:
            return None
        c = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Xp[tr], hint_arr[tr])
        centre = {nm: X[tr[hint_arr[tr] == nm]].mean(0) for nm in c.classes_}
        return te, tr, c, c.predict_proba(Xp[te]), {nm: v / np.linalg.norm(v) for nm, v in centre.items()}
    with threadpool_limits(1), ThreadPoolExecutor(workers) as ex:
        held = list(ex.map(held_out, range(min(12, len(uniq_f)))))
    for got in held:
        if got:
            te, tr, c, P, centre = got
            left_ = Counter(hint_arr[tr].tolist())  # what the model still knows of each dog
            for i, p in zip(te, P):
                other = c.classes_[p.argmax()]
                if confirmed[i] or hint[i] not in c.classes_ or other == hint[i] or p.max() < 0.9 \
                        or other.startswith("~") or hint[i].startswith("~"):
                    continue
                # A dog whose photos nearly all sit in the held-out folders is unknown to
                # this model, which then "recognises" it as its closest relative. That is
                # no evidence at all (it once took a dog's whole folder away from it).
                if left_[hint[i]] < max(20, 0.5 * total_[hint[i]]):
                    continue
                if not is_manual[i]:
                    trusted[i], label[i] = False, ""
                    demoted += 1
                # a hand-given name is only overruled when the coat itself matches the
                # other dog clearly better, not merely because the model prefers it
                elif X[i] @ centre[other] > X[i] @ centre[hint[i]] + args.fault_margin:
                    # A name given by hand is never taken away: correctly named dogs were
                    # getting lost at re-learn. It is only listed under "to check".
                    suspect[i], why[i] = True, f"looks like {other}"
                    faults.append((rows[i]["asset_id"], rows[i]["idx"], hint[i], other))
    lap("folder cross-check")
    # judged afresh on every run: a name taken away by an earlier, wrong call comes back
    con.execute("UPDATE manual SET ignored=0 WHERE ignored=1")  # names taken away earlier come back
    con.commit()  # do not keep the index locked for the rest of the run: the page must stay editable
    if faults:
        print(f"cluster: {len(faults)} hand-named photos look like a different dog; they keep "
              "their name and are marked to check: "
              + ", ".join(f"{k} x {a}->{b}" for (a, b), k in
                          Counter((w, o) for _, _, w, o in faults).most_common(8)))
    if demoted:
        print(f"cluster: {demoted} photos in named folders look like a different named dog; "
              "folder name ignored for those")
        counts = Counter(hint[i] for i in np.flatnonzero(trusted | neg) if hint[i] != HIDDEN)
        classes = sorted(c for c, k in counts.items() if k >= args.min_labeled)
        train = np.array([(trusted[i] or neg[i]) and hint[i] in classes for i in range(n)])

    if len(classes) >= 2:
        # Folder names turn this into a supervised problem: a linear model learns
        # which directions separate *these* individuals and ignores pose/background,
        # which is what lets it split two dogs of the same breed and colour.
        Xt, y = X[train], np.array([hint[i] for i in np.flatnonzero(train)])
        make = lambda: LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")
        clf, radius = make(), np.inf
        folds = min(5, min(counts[c] for c in classes))
        if folds >= 2 and len(y) - len(y) // folds > 2 * len(classes):  # enough left to train on
            cv = StratifiedKFold(folds, shuffle=True, random_state=0)
            cls = np.unique(y)
            proba, dist = np.zeros((len(y), len(cls))), np.zeros(len(y))
            def fold(split):
                tr, te = split
                c = make().fit(Xt[tr], y[tr])
                return te, c, c.predict_proba(Xt[te])
            with threadpool_limits(1), ThreadPoolExecutor(workers) as ex:
                fitted = list(ex.map(fold, cv.split(Xt, y)))
            for te, c, p_te in fitted:
                proba[te] = p_te
                # distance to the predicted dog's centre, in the space where the
                # spread within one dog is the unit of length
                centre = c.transform(c.means_)[proba[te].argmax(1)]
                dist[te] = np.linalg.norm(c.transform(Xt[te]) - centre, axis=1)
            pred = cls[proba.argmax(1)]
            wrong = pred != y
            # how far unseen photos of a known dog really fall from its centre:
            # anything further out is treated as a dog we have no name for
            radius = np.percentile(dist[~wrong], args.radius_pct)
            print(f"cluster: named dogs told apart with {100 * (1 - wrong.mean()):.1f}% "
                  f"held-out accuracy over {len(y)} crops, {len(cls)} names "
                  "(optimistic if folders hold bursts of near-identical shots)")
            for (a, b), k in Counter(zip(y[wrong], pred[wrong])).most_common(5):
                print(f"    {k:4d} x {a} mistaken for {b}")
            for j_ in np.flatnonzero(wrong & (proba.max(1) > 0.9)):
                i_ = int(np.flatnonzero(train)[j_])
                if not pred[j_].startswith("~"):
                    suspect[i_], why[i_] = True, f"looks like {pred[j_]}"
        clf.fit(Xt, y)
        cls = clf.classes_
        # Open-set guard: a dog that has no folder must not be forced into a name.
        members, floor = {}, {}
        for c in cls:
            M = Xt[y == c]
            if len(M) > 2000:  # plenty to know a dog's spread; 20,000 squared is not needed
                M = M[np.random.default_rng(0).choice(len(M), 2000, replace=False)]
            S = M @ M.T
            np.fill_diagonal(S, -1)
            k = min(3, len(M) - 1)
            members[c] = M
            floor[c] = np.percentile(np.sort(S, axis=1)[:, -k:].mean(1), 10)
        cand = np.flatnonzero(~trusted & ~junk)
        best: dict[tuple, tuple] = {}
        if len(cand):
            P = clf.predict_proba(X[cand])
            D = np.linalg.norm(
                clf.transform(X[cand]) - clf.transform(clf.means_)[P.argmax(1)], axis=1)
            top_c = P.argmax(1)
            sim3 = np.zeros(len(cand))
            for ci, c in enumerate(cls):
                sel = np.flatnonzero(top_c == ci)
                k = min(3, len(members[c]))
                for s0 in range(0, len(sel), 4096):
                    ss = sel[s0:s0 + 4096]
                    S = X[cand[ss]] @ members[c].T
                    sim3[ss] = np.partition(S, S.shape[1] - k, axis=1)[:, -k:].mean(1)
            for i, p, d, sims in zip(cand, P, D, sim3):
                c = cls[p.argmax()]
                if p.max() >= args.assign_conf and d <= radius and sims >= floor[c] \
                        and not c.startswith("~") and c not in rej.get((rows[i]["asset_id"], rows[i]["idx"]), ()):
                    # the same dog cannot appear twice in one photo
                    key = (rows[i]["asset_id"], c)
                    if key not in best or p.max() > best[key][1]:
                        best[key] = (i, p.max())
        for (_, c), (i, _) in best.items():
            label[i] = c
    elif any(hint):
        print(f"cluster: fewer than 2 names with >= {args.min_labeled} single-dog photos; "
              "using folder names as-is, no model trained")

    lap("train + assign")
    for i in np.flatnonzero(junk):
        label[i] = JUNK
    rest = np.array([i for i in range(n) if not label[i]], dtype=int)
    mcs = max(2, args.min_cluster)
    if len(rest) >= 2 * mcs:
        R = X[rest]
        if len(R) > 80:  # denoise; density clustering degrades in 768 dimensions
            R = PCA(n_components=min(64, len(R) - 1), random_state=0).fit_transform(R)
            R /= np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
        found = HDBSCAN(min_cluster_size=mcs, min_samples=args.min_samples, copy=True, n_jobs=workers).fit_predict(R)
        order = [l for l, _ in Counter(found[found >= 0].tolist()).most_common()]
        for i, l in zip(rest, found):
            label[i] = f"Unknown dog {order.index(l) + 1}" if l >= 0 else "Unsorted"
    else:
        for i in rest:
            label[i] = "Unsorted"

    lap("hdbscan")
    # The density groups above are "one dog in one photo session", so the same dog
    # shows up as many groups. Sessions (and loose photos) that clearly match a named
    # dog take that name. "Clearly" is calibrated on this library: how alike the same
    # named dog looks across different folders, against how alike two different
    # named dogs look. Naming a look-alike dog therefore tightens it automatically.
    unit = lambda v: v / (np.linalg.norm(v) + 1e-9)
    by_folder = defaultdict(list)
    for i in range(n):
        if label[i] and label[i] not in (HIDDEN, JUNK, "Unsorted") and not label[i].startswith("Unknown dog "):
            by_folder[(label[i], rows[i]["folder"])].append(i)
    for i in np.flatnonzero(neg):  # look-alikes the user rejected hold the thresholds up
        by_folder[(hint[i], rows[i]["folder"])].append(i)
    ref = [(nm, f, unit(X[idxs].mean(0)), idxs) for (nm, f), idxs in by_folder.items() if len(idxs) >= 5]
    # One threshold per named dog: it has to sit between "the same dog in another
    # folder" and "the most similar other named dog". Look-alikes (litter mates)
    # therefore only restrict each other, not every dog in the library.
    thr, thr_crop = {}, {}
    R = np.stack([c for _, _, c, _ in ref]) if ref else np.zeros((0, X.shape[1]), dtype=np.float32)
    names_ = np.array([nm for nm, _, _, _ in ref])
    if len(ref) >= 2:
        G = R @ R.T
        for nm in sorted(set(names_)):
            mine = np.flatnonzero(names_ == nm)
            others = np.flatnonzero(names_ != nm)
            if args.merge_sim is not None:
                thr[nm] = thr_crop[nm] = args.merge_sim
                continue
            if len(mine) < 3 or not len(others):
                continue  # seen in too few folders to know how much this dog varies
            same = G[np.ix_(mine, mine)][np.triu_indices(len(mine), 1)]
            cross = G[np.ix_(mine, others)]
            lo, hi = cross.max(), np.percentile(same, 25)
            if hi <= lo:
                twin = names_[others[int(cross.max(0).argmax())]]
                print(f"cluster: {nm} is not auto-named: some {twin} photos look as much like "
                      f"{nm} as {nm}'s own do ({lo:.2f} vs {hi:.2f})")
                continue
            thr[nm] = float((lo + hi) / 2)
            # single photos scatter more than session averages: calibrate separately
            own = []
            for j in mine:
                rest_mine = mine[mine != j]
                own += (X[ref[j][3][:100]] @ R[rest_mine].T).max(1).tolist()
            other = np.concatenate([(X[ref[j][3][:100]] @ R[mine].T).max(1) for j in others])
            if np.percentile(own, 25) > np.percentile(other, 99):
                thr_crop[nm] = float((np.percentile(own, 25) + np.percentile(other, 99)) / 2)
        if thr:
            print("cluster: auto-naming threshold per dog (session / single photo): "
                  + ", ".join(f"{nm} {v:.2f}/" + (f"{thr_crop[nm]:.2f}" if nm in thr_crop else "off")
                              for nm, v in thr.items()))
        off = sorted(set(names_) - set(thr))
        if off:
            print("cluster: no auto-naming for " + ", ".join(off)
                  + " (seen in fewer than 3 folders, or too similar to another named dog)")
    # second opinion: the trained model must pick the same dog
    vote = {}
    if clf is not None and len(rest):
        vote = dict(zip(rest.tolist(), clf.classes_[clf.predict_proba(X[rest]).argmax(1)].tolist()))
    sess = defaultdict(list)
    for i in rest:
        if label[i].startswith("Unknown dog "):
            sess[label[i]].append(i)
    keys = list(sess)
    if keys:
        C = np.stack([unit(X[sess[k]].mean(0)) for k in keys])
        left = []
        for j, k in enumerate(keys):
            done_ = False
            if len(ref):
                S = C[j] @ R.T
                b_ = int(S.argmax())
                nm = ref[b_][0]
                agree = np.mean([vote.get(i, nm) == nm for i in sess[k]])
                if nm in thr and S[b_] >= thr[nm] and agree >= 0.8 and not nm.startswith("~"):
                    for i in sess[k]:
                        label[i] = nm
                    done_ = True
            if not done_:
                left.append(j)
        # Unnamed sessions join each other at the level where a named dog matches
        # itself across folders. (Tying this to the most alike named dogs was a
        # mistake: litter mates at 0.96 stopped every unnamed dog from being joined,
        # leaving one dog in one shoot as a dozen groups.)
        join = args.join_sim if args.join_sim is not None else (
            float(np.clip(np.median(list(thr.values())), 0.6, 0.85)) if thr else 0.7)
        groups_ = np.arange(len(left))
        if join is not None and len(left) >= 2:
            from sklearn.cluster import AgglomerativeClustering

            groups_ = AgglomerativeClustering(
                n_clusters=None, metric="cosine", linkage="average",
                distance_threshold=1 - join).fit_predict(C[left])
        merged = defaultdict(list)
        for j, g_ in zip(left, groups_):
            merged[int(g_)] += sess[keys[j]]
        # second pass: groups whose average look is near-identical are one dog
        # (the same dog in different clothes or light ends up as several groups above)
        parts = list(merged.values())
        for _ in range(6):
            if len(parts) < 2:
                break
            M = np.stack([unit(X[p_].mean(0)) for p_ in parts])
            Sm = M @ M.T
            np.fill_diagonal(Sm, -1)
            a_, b_ = np.unravel_index(int(Sm.argmax()), Sm.shape)
            if Sm[a_, b_] < args.join_tight:
                break
            owner = list(range(len(parts)))
            for x_, y_ in zip(*np.where(np.triu(Sm >= args.join_tight, 1))):
                ox, oy = owner[x_], owner[y_]
                owner = [ox if o == oy else o for o in owner]
            joined = defaultdict(list)
            for o, p_ in zip(owner, parts):
                joined[o] += p_
            parts = list(joined.values())
        for k, idxs in enumerate(sorted(parts, key=len, reverse=True)):
            for i in idxs:
                # a handful of look-alike photos is not worth a tile of its own
                label[i] = f"Unknown dog {k + 1}" if len(idxs) >= args.min_group else "Unsorted"
    # loose photos next to an unnamed dog join it
    unk = defaultdict(list)
    for i in rest:
        if label[i].startswith("Unknown dog "):
            unk[label[i]].append(i)
    loose = [i for i in rest if label[i] == "Unsorted"]
    if unk and loose:
        ukeys = list(unk)
        U = np.stack([unit(X[unk[k]].mean(0)) for k in ukeys])
        lvl = float(np.median(list(thr_crop.values()))) if thr_crop else 0.75
        S = X[loose] @ U.T
        for i, row_ in zip(loose, S):
            if row_.max() >= lvl:
                label[i] = ukeys[int(row_.argmax())]
    if thr_crop:
        loose = [i for i in rest if label[i] == "Unsorted"]
        if loose:
            S = X[loose] @ R.T
            for i, row_ in zip(loose, S):
                b_ = int(row_.argmax())
                nm = ref[b_][0]
                if nm in thr_crop and row_[b_] >= thr_crop[nm] and vote.get(i, nm) == nm \
                        and not nm.startswith("~"):
                    label[i] = nm

    lap("session naming + joins")
    # ---- Purity. The look-alike measure above is swayed by pose and background, so a
    # group can hold a black and a tan dog from the same shoot. Three checks that do
    # not depend on it:
    #  1. a coat far warmer (tan) than anything in a named dog's own photos is not that dog
    #  2. an unnamed group with two coat colours is divided
    #  3. dogs that keep appearing in the same photo are different dogs
    # Names given by hand are never undone here, only marked "check".
    for i, r in enumerate(rows):  # a rejected name is never given back
        if label[i] in rej.get((r["asset_id"], r["idx"]), ()):
            label[i] = "Unsorted"
    # born.csv (name,first day[,last day]): a photo taken before a dog existed, or after
    # its last day, is not that dog. Automatic names are taken back; names given by
    # hand are only marked "check".
    born_file = args.work / "born.csv"
    if born_file.exists():
        span = {}
        for l in born_file.read_text().splitlines():
            c_ = [x.strip() for x in l.split(",")]
            if len(c_) >= 2 and c_[0] and not c_[0].startswith("#"):
                span[c_[0].lower()] = (c_[1] or "0000", c_[2] if len(c_) > 2 and c_[2] else "9999")
        early = 0
        for i, r in enumerate(rows):
            day = (r["taken_at"] or "")[:10]
            lo, hi = span.get(label[i].lower(), ("0000", "9999"))
            if day and not (lo <= day <= hi + "~"):
                if trusted[i]:
                    suspect[i], why[i] = True, "outside this dog's years"
                else:
                    label[i] = "Unsorted"
                early += 1
        if early:
            print(f"cluster: {early} photos are from outside the years of the dog they were named as (born.csv)")
    named_ = lambda l: bool(l) and l not in (HIDDEN, JUNK, "Unsorted") and not l.startswith("Unknown dog ")
    # compare dogs with pose/light/background variation scaled away: directions in
    # which photos of ONE named dog differ from each other are shrunk
    Z = X
    if train.sum() > 300 and len(classes) >= 2:
        pz = PCA(n_components=min(256, int(train.sum()) - 1), random_state=0).fit(X[train])
        Zp = pz.transform(X)
        d_ = Zp.shape[1]
        Sw = np.zeros((d_, d_))
        for c_ in classes:
            if c_.startswith("~"):
                continue  # a look-alike class is several dogs
            M = Zp[train & (hint_arr == c_)]
            M = M - M.mean(0)
            Sw += M.T @ M
        Sw /= train.sum()
        Sw = 0.9 * Sw + 0.1 * np.trace(Sw) / d_ * np.eye(d_)
        ev, V = np.linalg.eigh(Sw)
        Z = (Zp - Zp[train].mean(0)) @ (V @ np.diag(ev ** -0.5) @ V.T)
        Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    gate, pieces, moved = {}, [], 0
    own_by, lab_by = defaultdict(list), defaultdict(list)
    for i in np.flatnonzero(~np.isnan(warm)):
        if trusted[i]:
            own_by[hint[i]].append(int(i))
        lab_by[label[i]].append(int(i))
    for nm in sorted({l for l in label if named_(l)}):
        own = np.array(own_by[nm], dtype=int)
        if len(own) < 30:
            continue
        gate[nm] = float(np.percentile(warm[own], 95) + args.coat_gap / 2)
        out = [i for i in lab_by[nm] if warm[i] > gate[nm]]
        auto = [i for i in out if not trusted[i]]
        for i in out:
            if trusted[i] and warm[i] > gate[nm] + args.coat_gap / 2:
                suspect[i], why[i] = True, "different coat colour"
        if auto:
            pieces.append(np.array(auto))
            moved += len(auto)
    if moved:
        print(f"cluster: {moved} automatically named photos have a clearly warmer (tan) coat "
              "than that dog and were taken out of the name")
    unk_ = defaultdict(list)
    for i in range(n):
        if label[i].startswith("Unknown dog "):
            unk_[label[i]].append(i)
    before = len(unk_)
    pieces += [np.array(v) for v in unk_.values()]
    asset_ = [r["asset_id"] for r in rows]
    final = []
    for p_ in pieces:
        for q_ in split_by_coat(p_, warm, args.coat_gap):
            final += split_by_photo(q_, Z, asset_)
    kept = 0
    for idxs in sorted(final, key=len, reverse=True):
        if len(idxs) >= args.min_group:
            kept += 1
        for i in idxs:
            label[i] = f"Unknown dog {kept}" if len(idxs) >= args.min_group else "Unsorted"
    if len(final) != before:
        print(f"cluster: {before} unnamed groups checked for mixed dogs -> {len(final)} parts, "
              f"{kept} large enough to show")

    lap("purity")
    # ---- Photos that probably sit under the wrong name. Nothing is moved here: they are
    # marked "check" with the reason, and the review page lists them first.
    # Each photo of a named dog is compared with photos from OTHER shoots (a burst of
    # the wrong dog would otherwise vouch for itself): if its nearest look-alikes
    # elsewhere mostly carry another name, it is questioned.
    lap("purity")
    sess_code = {}
    sess_of = np.array([sess_code.setdefault(((r["folder"] or ""), (r["taken_at"] or "")[:10]), len(sess_code))
                        for r in rows])
    lab_arr = np.array(label)
    names_now = [nm for nm, k in Counter(l for l in label if named_(l)).items() if k >= 8]
    rng_ = np.random.default_rng(0)
    ref_i = np.concatenate([rng_.permutation(np.flatnonzero(lab_arr == nm))[:2500] for nm in names_now]) \
        if names_now else np.zeros(0, dtype=int)
    asked = 0
    if len(names_now) >= 2:
        ref_i = ref_i[np.argsort(sess_of[ref_i], kind="stable")]  # one shoot = one run of columns
        ref_lab, ref_sess = lab_arr[ref_i], sess_of[ref_i]
        Zr = np.ascontiguousarray(Z[ref_i].T, dtype=np.float32)
        Z32 = Z.astype(np.float32)
        elsewhere = {nm: Counter(ref_sess[ref_lab == nm].tolist()) for nm in names_now}
        total_ = {nm: sum(v.values()) for nm, v in elsewhere.items()}
        todo_i = np.flatnonzero(np.isin(lab_arr, names_now) & ~confirmed)
        # the dog must be known from other shoots, or there is nothing to compare with
        todo_i = np.array([i for i in todo_i if total_[label[i]] - elsewhere[label[i]].get(int(sess_of[i]), 0) >= 30],
                          dtype=int)
        s_lo = np.searchsorted(ref_sess, sess_of, "left")
        s_hi = np.searchsorted(ref_sess, sess_of, "right")

        def nearest(part):
            S = Z32[part] @ Zr
            for r_, i in enumerate(part):
                S[r_, s_lo[i]:s_hi[i]] = -2  # other shoots only
            return np.argpartition(S, -10, axis=1)[:, -10:]
        parts = [todo_i[k0:k0 + 128] for k0 in range(0, len(todo_i), 128)]
        start_, span_ = done_at["purity"], done_at["wrong-name check"] - done_at["purity"] - 2
        with threadpool_limits(1), ThreadPoolExecutor(workers) as ex:
            for done_, (part, top) in enumerate(zip(parts, ex.map(nearest, parts))):
                if done_ % 50 == 0:
                    progress(start_ + span_ * done_ / len(parts), "wrong-name check")
                for i, t in zip(part, top):
                    nm = label[i]
                    votes = Counter(ref_lab[t].tolist())
                    other, k = max(((o, v) for o, v in votes.items() if o != nm), key=lambda x: x[1],
                                   default=("", 0))
                    if votes.get(nm, 0) <= 2 and k >= 6:
                        suspect[i], why[i] = True, why[i] or f"looks like {other}"
                        asked += 1
                    elif votes.get(nm, 0) == 0:
                        suspect[i], why[i] = True, why[i] or f"unlike the other {nm} photos"
                        asked += 1
    # The same dog twice in one photo: at least one of them is somebody else. Unless the
    # two boxes are nearly the same patch of the photo: the detector often draws a
    # second box around a dog's head, or one box around two dogs standing together.
    # Boxes like that are one sighting, not two dogs.
    def same_patch(i, j, least=0.75):
        a, b = rows[i], rows[j]
        w = min(a["x2"], b["x2"]) - max(a["x1"], b["x1"])
        h = min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
        small = min((a["x2"] - a["x1"]) * (a["y2"] - a["y1"]), (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]))
        return w > 0 and h > 0 and w * h >= least * small

    in_photo = defaultdict(list)
    for i in range(n):
        in_photo[rows[i]["asset_id"]].append(i)
    nested = 0
    for idxs_all in in_photo.values():
        if len(idxs_all) < 2:
            continue
        seen2 = defaultdict(list)
        for i in idxs_all:
            if named_(label[i]):
                seen2[label[i]].append(i)
        for nm, idxs in seen2.items():
            if len(idxs) < 2:
                continue
            group = {i: i for i in idxs}          # boxes on the same patch count once

            def top_(i):
                while group[i] != i:
                    i = group[i]
                return i
            for x, i in enumerate(idxs):
                for j in idxs[x + 1:]:
                    if same_patch(i, j):
                        group[top_(i)] = top_(j)
            apart = len({top_(i) for i in idxs})
            nested += len(idxs) - apart
            if apart >= 2:
                for i in idxs:
                    if not confirmed[i]:
                        suspect[i], why[i] = True, why[i] or f"{apart} x {nm} in one photo"
                        asked += 1
        # "looks like Rex" is no surprise when Rex's own box lies inside this one:
        # the box holds both dogs, and the name on it is not thereby wrong
        for i in idxs_all:
            if suspect[i] and why[i].startswith("looks like "):
                other = why[i][len("looks like "):]
                if any(j != i and label[j] == other and same_patch(i, j) for j in idxs_all):
                    suspect[i], why[i] = False, ""
                    nested += 1
    if nested:
        print(f"cluster: {nested} overlapping boxes of one photo treated as one sighting, not as two dogs")
    suspect &= ~confirmed
    print(f"cluster: {int(suspect.sum())} photos marked to check"
          + (": " + ", ".join(f"{k} {w}" for w, k in Counter(
              re.sub(r"\d+ x ", "two x ", w) for w, s_ in zip(why, suspect) if s_ and w).most_common(6))
             if suspect.any() else ""))

    lap("wrong-name check")
    # For each unnamed group, which named dog do most of its photos resemble? This is
    # only a suggestion for the review page: the unnamed groups are one dog in one
    # photo session, and a person confirms whether it is the same dog as a named one.
    con.execute("UPDATE suggest SET share=0")  # old suggestions are void after a regroup
    if clf is not None:
        groups = defaultdict(list)
        for i in range(n):
            if label[i].startswith("Unknown dog "):
                groups[label[i]].append(i)
        for lab, idxs in groups.items():
            top = clf.predict_proba(X[idxs]).argmax(1)
            name, k = Counter(clf.classes_[top].tolist()).most_common(1)[0]
            far = np.linalg.norm(
                clf.transform(X[idxs]) - clf.transform(clf.means_)[top], axis=1)
            # ratio 1.0 = as far out as the outermost unseen photos of that dog itself
            ratio = float(np.median(far) / radius) if np.isfinite(radius) else None
            # The model always picks its closest named dog, even for a different breed.
            # Only suggest when the group's average look is really close to that dog.
            mine = [c_ for nm_, _, c_, _ in ref if nm_ == name]
            look = max((float(unit(X[idxs].mean(0)) @ c_) for c_ in mine), default=0.0)
            if look < args.suggest_sim or k / len(idxs) < 0.8 or name.startswith("~"):
                continue
            if name in gate and np.nanmedian(warm[idxs]) > gate[name]:
                continue  # a different coat colour is not a merge candidate
            con.execute(
                "INSERT OR REPLACE INTO suggest(label, name, share, ratio) VALUES(?,?,?,?)",
                (lab, name, k / len(idxs), ratio))

    lap("suggestions")
    # sharpness is ranked within the library: no camera-specific thresholds
    sharp = np.log1p(np.array([r["sharp"] for r in rows]))
    pct = sharp.argsort().argsort() / max(1, n - 1)
    # names given in the review page while this run was working win over its result
    now_ = {(r["asset_id"], r["idx"]): r["label"]
            for r in con.execute("SELECT * FROM manual")}
    for i, r in enumerate(rows):
        key = (r["asset_id"], r["idx"])
        if now_.get(key) != manual.get(key):
            label[i] = now_.get(key) or "Unsorted"
    # Keep the grouping as it was before this run, so a re-learn that made things worse
    # can be taken back from the review page. The last five are kept.
    before_ = Counter(r["label"] for r in rows if r["label"])
    if before_:
        sid = con.execute(
            "INSERT INTO snapshots(at, note) VALUES(datetime('now','localtime'), ?)",
            (f"{sum(1 for l in before_ if l.startswith('Unknown dog '))} unnamed groups, "
             + ", ".join(f"{k} {v}" for k, v in before_.most_common(4)),)).lastrowid
        con.execute("INSERT INTO snapshot_labels SELECT ?, asset_id, idx, label, suspect, why FROM dogs", (sid,))
        con.execute("DELETE FROM snapshot_labels WHERE snap_id <= ?", (sid - 5,))
        con.execute("DELETE FROM snapshots WHERE id <= ?", (sid - 5,))
    for i, r in enumerate(rows):
        # dog softer than the sharpest part of the frame => focus landed elsewhere
        focus = 0.5 + 0.5 * min(1.0, r["sharp"] / (r["img_sharp"] + 1e-6))
        frame = framing_score(r["area"], r["clipped"], r["offset"])
        expo = max(0.0, 1 - 5 * r["expo"])
        base = 0.55 * pct[i] * focus + 0.35 * frame + 0.10 * expo
        # a sharp, well framed photo of a dog's back is still not a keeper:
        # no visible face costs up to 60% of the score
        face = r["face"] if r["face"] is not None else 0.5
        score = base * (0.4 + 0.6 * face)
        con.execute(
            "UPDATE dogs SET label=?, suspect=?, score=?, why=? WHERE asset_id=? AND idx=?",
            (label[i], int(suspect[i]), float(score), why[i] if suspect[i] else None,
             r["asset_id"], r["idx"]))
    con.execute("INSERT OR REPLACE INTO learned(id, inputs) VALUES(1, ?)", (inputs,))
    con.commit()
    tally = Counter(l for l in label if l != HIDDEN)
    summary = f"{n} dog crops -> " + ", ".join(f"{k} ({v})" for k, v in tally.most_common(15))
    print("cluster: " + summary)
    print(f"cluster: name hints are in {args.work / 'hints.csv'} "
          "(edit the 'dog' column, blank = no name, then re-run cluster)")
    return summary


PAGE = """<!doctype html><meta charset=utf-8><title>{title}</title>
<style>body{{font:14px system-ui;background:#16181d;color:#e6e9ee;margin:24px}}
a{{color:inherit;text-decoration:none}}h1{{font-size:20px}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:10px}}
.c{{background:#222730;border-radius:6px;overflow:hidden}}
.c img{{width:100%;height:190px;object-fit:cover;display:block}}
.c div{{padding:5px 8px;color:#9aa8b8;font-size:12px}}b{{color:#e6e9ee}}
.w{{color:#e8b04a}}</style>
<h1>{title}</h1>{nav}<div class=g>{cards}</div>"""


def cmd_report(args):
    con = db_open(args.work)
    out = args.work / "report"
    out.mkdir(exist_ok=True)
    rows = con.execute(
        "SELECT d.*, a.ref, a.source, a.taken_at, a.folder FROM dogs d JOIN assets a"
        " ON a.id=d.asset_id WHERE d.score IS NOT NULL AND d.label != ? ORDER BY d.score DESC",
        (HIDDEN,)).fetchall()
    if not rows:
        sys.exit("report: nothing scored yet; run cluster first")

    def crop_src(r):
        a = r["asset_id"].replace("/", "_")
        return f"../crops/{a[:2]}/{a}_{r['idx']}.jpg"

    def link(r):
        return (Path(args.folder).expanduser().resolve() / r["ref"]).as_uri() if args.folder else "#"

    def card(r):
        note = ' &middot; <span class=w>check: looks like another dog</span>' if r["suspect"] else ""
        return (f'<a class=c href="{html.escape(link(r))}" target=_blank>'
                f'<img loading=lazy src="{html.escape(crop_src(r))}">'
                f"<div><b>{r['score']:.2f}</b> &middot; {(r['taken_at'] or '')[:10]}{note}</div></a>")

    groups: dict[str, list] = {}
    for r in rows:
        groups.setdefault(r["label"], []).append(r)
    rank = lambda l: (l == "Unsorted", l.startswith("Unknown dog "), -len(groups[l]), l)
    index_cards = []
    for k, lab in enumerate(sorted(groups, key=rank)):
        g = groups[lab]
        (out / f"dog_{k}.html").write_text(PAGE.format(
            title=f"{html.escape(lab)} &mdash; {len(g)} photos, best first",
            nav='<p><a href="index.html">&larr; all dogs</a></p>',
            cards="".join(card(r) for r in g)))
        index_cards.append(
            f'<a class=c href="dog_{k}.html"><img loading=lazy src="{html.escape(crop_src(g[0]))}">'
            f"<div><b>{html.escape(lab)}</b> &middot; {len(g)} photos</div></a>")
    (out / "index.html").write_text(PAGE.format(
        title=f"Dog index &mdash; {len(groups) - ('Unsorted' in groups)} dogs, {len(rows)} photos",
        nav="", cards="".join(index_cards)))
    with open(out / "dogs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dog", "score", "photo", "folder", "taken_at", "check", "sharpness",
                    "frame_area", "clipped_sides", "detector_conf", "link"])
        for r in sorted(rows, key=lambda r: (rank(r["label"]), -r["score"])):
            w.writerow([r["label"], f"{r['score']:.3f}", r["ref"], r["folder"], r["taken_at"],
                        r["suspect"], f"{r['sharp']:.1f}", f"{r['area']:.3f}", r["clipped"],
                        f"{r['conf']:.2f}", link(r)])
    print(f"report: {out / 'index.html'}")


FACE_YES = ["a close-up portrait of a dog's face", "a dog looking at the camera",
            "a dog's head with its eyes and nose clearly visible",
            "a dog seen from the side with its face visible"]
FACE_NO = ["a dog seen from behind", "the back of a dog walking away",
           "a dog's body with its head out of the frame", "a dog with its head hidden or turned away",
           "a dog's legs and tail", "a dog sniffing the ground with its face hidden"]


NOT_CLEAN = ["an extreme close-up of animal fur filling the whole picture",
             "a blurry abstract texture", "a completely out of focus blurry photo"]


def cmd_dates(args):
    """Capture date of every photo with a dog in it (EXIF, else the file's own date),
    for the day-by-day view. Resumable."""
    import datetime
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    con = db_open(args.work)
    root = Path(args.folder)
    todo = [r["ref"] for r in con.execute(
        "SELECT ref FROM assets WHERE n_dogs > 0 AND coalesce(taken_at, '') = '' AND source='folder'")]
    print(f"dates: {len(todo)} photos to go", flush=True)

    def when(ref):
        p = root / ref
        try:
            with Image.open(p) as im:
                ex = im.getexif()
                v = ex.get_ifd(0x8769).get(36867) or ex.get(306)
            if v and str(v)[:4].isdigit() and str(v)[:4] != "0000":
                v = str(v).strip("\x00 ")
                return ref, v[:10].replace(":", "-") + v[10:19]
        except Exception:
            pass
        try:
            return ref, datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        except OSError:
            return ref, None

    with ThreadPoolExecutor(args.io_threads) as ex:
        for k in range(0, len(todo), 400):
            got = [(t, r) for r, t in ex.map(when, todo[k:k + 400]) if t]
            con.executemany("UPDATE assets SET taken_at=? WHERE ref=? AND source='folder'", got)
            con.commit()
            print(f"  {min(k + 400, len(todo))}/{len(todo)}", flush=True)

    # Which JPGs were edited/exported by a person: the program that wrote the file says
    # so (Lightroom, Photoshop, ...); failing that, a file name no camera would give.
    import dogweb as _dw
    tools = re.compile(r"adobe|photoshop|lightroom|capture|gimp|darktable|affinity|snapseed|luminar|"
                       r"nx studio|picasa|paint|canva|vsco|polarr|pixelmator", re.I)
    jpgs = [r["ref"] for r in con.execute(
        "SELECT ref FROM assets WHERE n_dogs > 0 AND edited IS NULL AND source='folder'"
        " AND (lower(ref) LIKE '%.jpg' OR lower(ref) LIKE '%.jpeg')")]
    print(f"dates: {len(jpgs)} JPGs to check for editing", flush=True)

    def reworked(ref):
        name = ref.rsplit("/", 1)[-1]
        try:
            with Image.open(root / ref) as im:
                sw = str(im.getexif().get(305) or "")
            return int(bool(tools.search(sw)) or _dw.edited_name(name)), ref
        except Exception:
            return int(_dw.edited_name(name)), ref

    with ThreadPoolExecutor(args.io_threads) as ex:
        for k in range(0, len(jpgs), 400):
            con.executemany("UPDATE assets SET edited=? WHERE ref=? AND source='folder'",
                            list(ex.map(reworked, jpgs[k:k + 400])))
            con.commit()
            print(f"  {min(k + 400, len(jpgs))}/{len(jpgs)}", flush=True)


def cmd_faces(args):
    """Score how visible the dog's face is in each crop (0 = headless, 1 = clear face)."""
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    con = db_open(args.work)
    todo = con.execute("SELECT asset_id, idx FROM dogs WHERE face IS NULL OR junk IS NULL").fetchall()
    print(f"faces: {len(todo)} crops to score", flush=True)
    if not todo:
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    name = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(name, cache_dir=HERE / "models").to(dev).eval()
    proc = CLIPProcessor.from_pretrained(name, cache_dir=HERE / "models")
    with torch.inference_mode():
        t = proc(text=FACE_YES + FACE_NO + NOT_CLEAN, return_tensors="pt", padding=True).to(dev)
        text = torch.nn.functional.normalize(
            model.text_projection(model.text_model(**t).pooler_output), dim=1)
    crops_dir = args.work / "crops"
    for i in range(0, len(todo), 64):
        batch, imgs = [], []
        for r in todo[i : i + 64]:
            a = r["asset_id"].replace("/", "_")
            try:
                imgs.append(Image.open(crops_dir / a[:2] / f"{a}_{r['idx']}.jpg").convert("RGB"))
                batch.append(r)
            except OSError:
                pass
        if not imgs:
            continue
        with torch.inference_mode():
            x = proc(images=imgs, return_tensors="pt").to(dev)
            img = torch.nn.functional.normalize(
                model.visual_projection(model.vision_model(**x).pooler_output), dim=1)
            logits = 100 * img @ text.T
            k = len(FACE_YES) + len(FACE_NO)
            p = logits[:, :k].softmax(dim=1)[:, : len(FACE_YES)].sum(dim=1).cpu().numpy()
            j = logits.softmax(dim=1)[:, k:].sum(dim=1).cpu().numpy()
        con.executemany("UPDATE dogs SET face=?, junk=? WHERE asset_id=? AND idx=?",
                        [(float(v), float(w), r["asset_id"], r["idx"]) for v, w, r in zip(p, j, batch)])
        con.commit()
        if (i // 64) % 20 == 0:
            print(f"  {i + len(batch)}/{len(todo)}", flush=True)
    print("faces: done")


def cmd_ref(args):
    """Add reference photos of one dog: `ref --name Rex photo1.jpg photo2.jpg`."""
    import shutil

    if not args.name or not args.photos:
        sys.exit("ref: needs --name and at least one photo")
    con = db_open(args.work)
    ids = []
    for photo in args.photos:
        rel = Path("refs") / args.name / Path(photo).name
        (args.work / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(photo, args.work / rel)
        con.execute(
            "INSERT OR IGNORE INTO assets(id, source, ref, folder) VALUES(?,?,?,?)",
            (str(rel), "ref", str(rel), str(rel.parent)))
        ids.append(str(rel))
    con.commit()
    con.close()
    cmd_analyze(args, Folder(args.work), "ref")
    con = db_open(args.work)
    for aid in ids:
        # the reference dog is taken to be the biggest dog in its photo
        row = con.execute(
            "SELECT idx, emb FROM dogs WHERE asset_id=? ORDER BY area DESC LIMIT 1", (aid,)).fetchone()
        if not row:
            print(f"ref: no dog found in {aid}")
            continue
        con.execute(
            "INSERT INTO manual(asset_id, idx, label) VALUES(?,?,?)"
            " ON CONFLICT(asset_id, idx) DO UPDATE SET label=excluded.label",
            (aid, row["idx"], args.name))
        con.commit()
        q = np.frombuffer(row["emb"], dtype=np.float32)
        rows = con.execute(
            "SELECT d.asset_id, d.emb, a.folder FROM dogs d JOIN assets a ON a.id=d.asset_id"
            " WHERE a.source != 'ref'").fetchall()
        sims = np.stack([np.frombuffer(r["emb"], dtype=np.float32) for r in rows]) @ q
        top = sims.argsort()[::-1][:300]
        by_folder = Counter(rows[i]["folder"] for i in top)
        print(f"ref: {aid} added as {args.name}. Of its 300 closest look-alikes among "
              f"{len(rows)} crops (similarity {sims[top[-1]]:.2f}-{sims[top[0]]:.2f}), folders:")
        for f, k in by_folder.most_common(8):
            print(f"    {k:4d}  {f}")


def xmp_packet(names: list[str], root: str, rating: int = 0) -> bytes:
    """A sidecar holding nothing but the dog names, in the three keyword fields that
    Lightroom, darktable, digiKam and Immich read, and a star rating for photos that
    were starred on the Select page."""
    from xml.sax.saxutils import escape

    li = lambda items: "".join(f"<rdf:li>{escape(x)}</rdf:li>" for x in items)
    if rating:
        words = (
            f'   <dc:subject><rdf:Bag>{li(names)}</rdf:Bag></dc:subject>\n'
            f'   <lr:hierarchicalSubject><rdf:Bag>{li(f"{root}|{n}" for n in names)}</rdf:Bag></lr:hierarchicalSubject>\n'
            f'   <digiKam:TagsList><rdf:Seq>{li(f"{root}/{n}" for n in names)}</rdf:Seq></digiKam:TagsList>\n'
        ) if names else ""
        return (
            '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="dog-index">\n'
            ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
            '  <rdf:Description rdf:about=""\n'
            '    xmlns:xmp="http://ns.adobe.com/xap/1.0/"\n'
            '    xmlns:dc="http://purl.org/dc/elements/1.1/"\n'
            '    xmlns:lr="http://ns.adobe.com/lightroom/1.0/"\n'
            '    xmlns:digiKam="http://www.digikam.org/ns/1.0/">\n'
            f'   <xmp:Rating>{int(rating)}</xmp:Rating>\n'
            f'{words}'
            '  </rdf:Description>\n'
            ' </rdf:RDF>\n'
            '</x:xmpmeta>\n'
            '<?xpacket end="w"?>\n').encode()
    return (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="dog-index">\n'
        ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '  <rdf:Description rdf:about=""\n'
        '    xmlns:dc="http://purl.org/dc/elements/1.1/"\n'
        '    xmlns:lr="http://ns.adobe.com/lightroom/1.0/"\n'
        '    xmlns:digiKam="http://www.digikam.org/ns/1.0/">\n'
        f'   <dc:subject><rdf:Bag>{li(names)}</rdf:Bag></dc:subject>\n'
        f'   <lr:hierarchicalSubject><rdf:Bag>{li(f"{root}|{n}" for n in names)}</rdf:Bag></lr:hierarchicalSubject>\n'
        f'   <digiKam:TagsList><rdf:Seq>{li(f"{root}/{n}" for n in names)}</rdf:Seq></digiKam:TagsList>\n'
        '  </rdf:Description>\n'
        ' </rdf:RDF>\n'
        '</x:xmpmeta>\n'
        '<?xpacket end="w"?>\n').encode()


def cmd_xmp(args):
    """Write the dog names as keywords into .xmp sidecar files next to the photos, so
    other photo programs can find a dog by name. This is the only stage that writes into
    the photo folder, and only with --apply; without it the plan is shown and nothing is
    written. It creates a sidecar only where none exists, and later changes or removes
    only files that are still exactly what it wrote. A sidecar made or edited by another
    program is never touched."""
    import hashlib

    if not args.folder:
        sys.exit("xmp: pass --folder: the folder that holds the photos")
    top = Path(args.folder).expanduser()
    tag_root = re.sub(r"[|/]", " ", args.xmp_root).strip() or "Dogs"
    con = db_open(args.work)
    con.execute("CREATE TABLE IF NOT EXISTS xmp_written("
                "path TEXT PRIMARY KEY, sha TEXT, size INTEGER, mtime INTEGER, names TEXT, pending TEXT)")
    if "pending" not in [r[1] for r in con.execute("PRAGMA table_info(xmp_written)")]:
        con.execute("ALTER TABLE xmp_written ADD COLUMN pending TEXT")
    # only names a person would stand behind: no unnamed groups, nothing marked "check"
    rows = con.execute(
        "SELECT DISTINCT d.label, a.ref FROM dogs d JOIN assets a ON a.id=d.asset_id"
        " WHERE a.source='folder' AND d.label IS NOT NULL AND coalesce(d.suspect, 0)=0"
        " AND d.label NOT IN (?, ?, 'Unsorted') AND d.label NOT LIKE 'Unknown dog %'"
        " AND d.label NOT LIKE '%(other dog?)' AND d.label NOT LIKE '~%'", (HIDDEN, JUNK)).fetchall()

    listings: dict[str, dict[str, str]] = {}

    def listing(folder: str) -> dict[str, str]:  # lower-case name -> name, one look per folder
        if folder not in listings:
            try:
                listings[folder] = {e.lower(): e for e in os.listdir(top / folder)}
            except OSError:
                listings[folder] = {}
        return listings[folder]

    # One sidecar can stand for several files (DSC_1.NEF + DSC_1.JPG share DSC_1.xmp),
    # so the plan is made per sidecar, with every dog seen in any of those files.
    want: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        name = re.sub(r"[|/]", " ", r["label"]).strip()
        folder, file = os.path.split(r["ref"])
        stem = os.path.splitext(file)[0]
        if not name or file.lower() not in listing(folder):   # photo moved or deleted since
            continue
        if args.xmp_naming == "stem":
            want[os.path.join(folder, stem + ".xmp")].add(name)
        else:  # photo.ext.xmp, also for the RAW twin of a JPG that the index skipped
            twins = [n for low, n in listing(folder).items()
                     if os.path.splitext(n)[0] == stem and os.path.splitext(low)[1] in IMG_EXT | RAW_EXT | {".psd"}]
            for n in twins or [file]:
                want[os.path.join(folder, n + ".xmp")].add(name)

    # Photos that were starred on the Select page and downloaded get five stars. A star
    # that has not been downloaded yet, or was cleared, does not count: it may still move.
    rated: set[str] = set()
    if con.execute("SELECT 1 FROM sqlite_master WHERE name='star_batch_items'").fetchone():
        for (ref,) in con.execute(
                "SELECT a.ref FROM assets a WHERE a.source='folder' AND a.id IN"
                " (SELECT i.asset_id FROM star_batch_items i JOIN star_batches b ON b.id=i.batch"
                " WHERE b.downloaded=1)"):
            folder, file = os.path.split(ref)
            stem = os.path.splitext(file)[0]
            if file.lower() not in listing(folder):
                continue
            if args.xmp_naming == "stem":
                paths = [os.path.join(folder, stem + ".xmp")]
            else:
                twins = [n for low, n in listing(folder).items()
                         if os.path.splitext(n)[0] == stem and os.path.splitext(low)[1] in IMG_EXT | RAW_EXT | {".psd"}]
                paths = [os.path.join(folder, n + ".xmp") for n in twins or [file]]
            for path in paths:
                rated.add(path)
                want[path] |= set()
    stars_of = lambda path: 5 if path in rated else 0

    mine = {r["path"]: r for r in con.execute("SELECT * FROM xmp_written")}

    def still_mine(path: str) -> str:
        """'yes' while the file on disk is byte for byte what this tool wrote; 'half' if
        it is what an interrupted run was about to record; '' if it is anything else."""
        rec, p = mine.get(path), top / path
        if not rec:
            return ""
        try:
            st = p.stat()
            if st.st_size == rec["size"] and st.st_mtime_ns == rec["mtime"]:
                return "yes"
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            return ""
        return "yes" if sha == rec["sha"] else "half" if sha == rec["pending"] else ""

    create, update, same, foreign, edited = [], [], 0, 0, 0
    for path in sorted(want):
        folder, file = os.path.split(path)
        names = sorted(want[path])
        on_disk = listing(folder).get(file.lower())
        if on_disk is None:
            create.append((path, names))
        elif on_disk != file or path not in mine:
            foreign += 1
        elif not (state := still_mine(path)):
            edited += 1
        elif (state == "yes" and mine[path]["mtime"]
              and mine[path]["sha"] == hashlib.sha256(xmp_packet(names, tag_root, stars_of(path))).hexdigest()):
            same += 1
        else:
            update.append((path, names))
    remove, forget = [], []
    for path in sorted(set(mine) - set(want)):
        folder, file = os.path.split(path)
        if listing(folder).get(file.lower()) != file:
            forget.append(path)       # already gone
        elif still_mine(path):
            remove.append(path)
        else:
            edited += 1
            forget.append(path)       # someone else's file now: leave it, stop tracking it

    dogs = Counter(n for _, names in create + update for n in names)
    print(f"xmp: {len(create)} sidecars to create, {len(update)} to update, {len(remove)} to remove; "
          f"{same} already right")
    if rated:
        print(f"xmp: {len(rated)} sidecars carry five stars for photos starred and downloaded on the Select page")
    if foreign or edited:
        print(f"xmp: left alone: {foreign} photos that already have a sidecar from another program, "
              f"{edited} sidecars that another program changed after this tool wrote them")
    for n, k in dogs.most_common(12):
        print(f"    {k:6d}  {n}")
    if not args.apply:
        print("xmp: nothing was written. This was only the plan.")
        return
    if create or update or remove:
        probe = top / os.path.dirname((create + update + [(p, None) for p in remove])[0][0]) / ".dog-index-write-test"
        try:
            probe.write_bytes(b"")
            probe.unlink()
        except OSError as e:
            sys.exit(f"xmp: the photo folder cannot be written to ({e.strerror}). Nothing was written. "
                     "If it is mounted read-only, mount it writable first.")
    done = failed = 0
    todo = create + update
    for at in range(0, len(todo), 200):
        batch = [(path, names, xmp_packet(names, tag_root, stars_of(path))) for path, names in todo[at:at + 200]]
        # Note what is about to be written before writing it, so that a run that is
        # stopped halfway still recognises its own files next time.
        for path, names, data in batch:
            sha = hashlib.sha256(data).hexdigest()
            if path in mine:
                con.execute("UPDATE xmp_written SET pending=? WHERE path=?", (sha, path))
            else:
                con.execute("INSERT INTO xmp_written(path, sha, size, names) VALUES(?,?,?,?)",
                            (path, sha, len(data), "\n".join(names)))
        con.commit()
        for path, names, data in batch:
            p = top / path
            tmp = p.with_name(p.name + ".dog-index-tmp")
            try:
                if path not in mine and p.exists():   # appeared since the plan was made: not ours
                    con.execute("DELETE FROM xmp_written WHERE path=?", (path,))
                    continue
                tmp.write_bytes(data)
                os.replace(tmp, p)
                st = p.stat()
            except OSError as e:
                failed += 1
                print(f"xmp: could not write {path}: {e.strerror}", flush=True)
                continue
            con.execute("UPDATE xmp_written SET sha=?, size=?, mtime=?, names=?, pending=NULL WHERE path=?",
                        (hashlib.sha256(data).hexdigest(), st.st_size, st.st_mtime_ns, "\n".join(names), path))
            done += 1
        con.commit()
        if len(todo) > 200:
            print(f"  {min(at + 200, len(todo))}/{len(todo)} written", flush=True)
    for folder, names in listings.items():   # half-written files left by a stopped run
        for n in names.values():
            if n.endswith(".xmp.dog-index-tmp"):
                try:
                    (top / folder / n).unlink()
                except OSError:
                    pass
    gone = 0
    for path in remove:
        try:
            (top / path).unlink()
            gone += 1
            forget.append(path)
        except OSError as e:
            failed += 1
            print(f"xmp: could not remove {path}: {e.strerror}", flush=True)
    con.executemany("DELETE FROM xmp_written WHERE path=?", [(p,) for p in forget])
    con.commit()
    print(f"xmp: {done} sidecars written, {gone} removed" + (f", {failed} failed" if failed else ""))


def cmd_stack(args):
    import dogselect
    import dogweb

    dogselect.cmd_stack(args, db_open, dogweb.edited_name, RAW_EXT)


def cmd_quality(args):
    import dogselect

    if not args.folder:
        sys.exit("quality: pass --folder: the folder that holds the photos")
    dogselect.cmd_quality(args, db_open, Folder(args.folder).load, prepare, HERE / "models")


def cmd_serve(args):
    import dogweb

    render = None
    if args.folder:  # browsers cannot show NEF: serve an upright JPEG of the photo instead
        src, refs = Folder(args.folder), Folder(args.work)

        def render(ref: str, side: int = 2560) -> bytes:
            buf = io.BytesIO()
            prepare((refs if ref.startswith("refs/") else src).load(ref), side).save(buf, "JPEG", quality=85)
            return buf.getvalue()

    def recluster() -> str:
        # run the grouping as a fresh process, so it always uses the current code
        # (and its memory is returned when it finishes)
        import subprocess

        # low priority: the page must stay quick while a re-learn is working
        cmd = ["nice", "-n", "10", sys.executable, str(Path(__file__).resolve()), "cluster", "--work", str(args.work)]
        if args.folder:
            cmd += ["--folder", args.folder]
        import tempfile

        cores = str(max(1, (os.cpu_count() or 2) - 1))  # all cores but one
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": cores, "OPENBLAS_NUM_THREADS": cores}
        lines = []
        recluster.progress.update(pct=0, step="starting")
        try:
            with tempfile.TemporaryFile("w+") as err:
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, text=True, env=env)
                for line in p.stdout:  # "progress: 42 purity" lines feed the page's percentage
                    if line.startswith("progress: "):
                        pct, _, step = line[10:].strip().partition(" ")
                        recluster.progress.update(pct=int(pct), step=step)
                    else:
                        lines.append(line)
                if p.wait():
                    err.seek(0)
                    tail = err.read().strip()
                    raise SystemExit(tail.splitlines()[-1] if tail else "regroup failed")
        finally:
            recluster.progress.update(pct=None, step="")
        lines = [l for l in lines if l.startswith("cluster: ") and "dog crops ->" in l]
        return lines[-1][9:].strip() if lines else "regrouped"
    recluster.progress = {"pct": None, "step": ""}

    dogweb.serve(args, db_open, recluster, HIDDEN, render, RAW_EXT)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["scan", "analyze", "faces", "dates", "cluster", "report", "serve", "ref", "xmp", "stack", "quality", "all"])
    p.add_argument("photos", nargs="*", help="ref: reference photos of one dog")
    p.add_argument("--name", help="ref: the dog these photos show")
    p.add_argument("--work", type=Path, default=HERE / "work", help="index + crops + report")
    p.add_argument("--folder", help="the folder that holds the photos (only read, except by the xmp stage with --apply)")
    p.add_argument("--apply", action="store_true",
                   help="xmp: really write the sidecar files (default: only show the plan)")
    p.add_argument("--xmp-root", default="Dogs", help="xmp: keyword the dog names are filed under")
    p.add_argument("--xmp-naming", choices=["stem", "ext"], default="stem",
                   help="xmp: 'stem' writes photo.xmp (Lightroom; Immich reads it too); "
                        "'ext' writes photo.jpg.xmp (darktable, digiKam, Immich)")
    p.add_argument("--if-changed", action="store_true",
                   help="cluster: skip when there are no new dogs or edits since the last run")
    p.add_argument("--burst-gap", type=float, default=3.0, help="stack: seconds between frames of one burst")
    p.add_argument("--burst-sim", type=float, default=0.6, help="stack: likeness needed inside a burst")
    p.add_argument("--near-gap", type=float, default=10.0, help="stack: a short pause, still the same moment")
    p.add_argument("--near-sim", type=float, default=0.8, help="stack: likeness needed across a short pause")
    p.add_argument("--pose-gap", type=float, default=120.0,
                   help="stack: a later frame within this many seconds joins if it is the same pose")
    p.add_argument("--pose-sim", type=float, default=0.9, help="stack: likeness that counts as the same pose")
    p.add_argument("--same-shot-sim", type=float, default=0.9,
                   help="stack: likeness needed to call two files the same shot (with matching time)")
    p.add_argument("--name-match", help="analyze only files whose path matches this regex, "
                   "e.g. '\\.(jpe?g|png|psd)$'")
    p.add_argument("--match", help="scan only folders whose path matches this regex, e.g. '(^|/)202\\d'")
    p.add_argument("--limit", type=int, help="analyze at most N photos this run")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--conf", type=float, default=0.35, help="dog detector confidence")
    p.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    p.add_argument("--io-threads", type=int, default=8)
    p.add_argument("--detector", default="yolo11m.pt")
    p.add_argument("--embedder", default="facebook/dinov2-base")
    p.add_argument("--min-cluster", type=int, default=8, help="fewest photos that make an unnamed dog")
    p.add_argument("--min-labeled", type=int, default=5,
                   help="single-dog photos a folder name needs before it trains the model")
    p.add_argument("--junk", type=float, default=0.5,
                   help="crops scoring above this as fur close-up / blur are set aside")
    p.add_argument("--split-sim", type=float, default=0.4,
                   help="a named dog whose photos fall into two halves less alike than this is split")
    p.add_argument("--min-group", type=int, default=15,
                   help="unnamed groups smaller than this are left in Unsorted")
    p.add_argument("--join-tight", type=float, default=0.85,
                   help="unnamed groups whose average look is at least this alike are joined")
    p.add_argument("--suggest-sim", type=float, default=0.6,
                   help="how alike an unnamed group must look to a named dog to be suggested for merging")
    p.add_argument("--join-sim", type=float,
                   help="similarity at which two unnamed groups are joined as one dog "
                        "(default: calibrated; lower = fewer, larger groups)")
    p.add_argument("--coat-gap", type=float, default=14.0,
                   help="how much warmer (more tan) a coat must be to count as a different dog")
    p.add_argument("--fault-margin", type=float, default=0.1,
                   help="how much better a hand-named photo must match another dog to be moved")
    p.add_argument("--merge-sim", type=float,
                   help="similarity at which a photo session joins a named dog; default: "
                        "calibrated on the named dogs (1 = never join)")
    p.add_argument("--radius-pct", type=float, default=80,
                   help="lower = stricter about naming dogs outside their folder")
    p.add_argument("--assign-conf", type=float, default=0.8,
                   help="confidence needed to give a name to a dog outside its folder")
    p.add_argument("--min-samples", type=int, default=3)
    p.add_argument("--smb-base", help="serve: SMB address of the photo folder, for file links, "
                                      "e.g. smb://nas.local/photos")
    p.add_argument("--host", default="127.0.0.1", help="review page bind address")
    p.add_argument("--allow-host", action="append",
                   help="serve: extra DNS name the page may be opened under (numeric addresses, "
                        "localhost and this computer's own name are always allowed)")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    stages = ["scan", "analyze", "faces", "cluster", "report"] if args.stage == "all" else [args.stage]
    for s in stages:
        globals()[f"cmd_{s}"](args)


if __name__ == "__main__":
    main()
