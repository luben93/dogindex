"""Choosing photos: fold copies and bursts into stacks, and rank the frames of a stack.

The unit here is the photo, not the dog crop. Stage `stack` works only from what the
index already holds (capture time, file names, dog boxes and their embeddings); it never
opens a photo.
"""
from __future__ import annotations

import os
import re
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
CREATE TABLE IF NOT EXISTS star_batches(id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, n INTEGER);
CREATE TABLE IF NOT EXISTS star_batch_items(batch INTEGER, asset_id TEXT, PRIMARY KEY(batch, asset_id));
"""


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


def cmd_stack(args, db_open, edited_name):
    """Fold photos into stacks: copies of the same shot, bursts, and later frames of the
    same pose. Fills the `photo` table from scratch each time; stars are kept elsewhere."""
    con = db_open(args.work)
    con.executescript(SCHEMA)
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
    edited = np.array([bool(a["edited"]) if a["edited"] is not None else edited_name(nm)
                       for a, nm in zip(assets, name)])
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
                        and (edited[a] or edited[b] or folder[a] != folder[b]):
                    # the same picture, as far as the index can tell
                    parent[top(a)] = top(b)
                    by_twin += 1
        # an edit whose name no longer shows the frame number
        for a in group:
            if not edited[a] or top(a) != a or any(top(b) == a for b in group if b != a):
                continue
            cand = [b for b in group if b != a and not edited[b] and n_dogs[b] == n_dogs[a]]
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
        original = sorted(members, key=lambda i: (edited[i], len(ids[i]), ids[i]))[0]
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
            if prev is not None and n_dogs[i] == n_dogs[prev]:
                gap = None if when[i] is None or when[prev] is None else when[i] - when[prev]  # type: ignore[operator]
                near, start = float(E[i] @ E[prev]), float(E[i] @ E[first])
                if gap is not None and gap <= args.burst_gap:
                    join = near >= args.burst_sim
                elif gap is not None and gap <= args.near_gap:
                    join = near >= args.near_sim
                elif gap is None or gap <= args.pose_gap:
                    join = near >= args.pose_sim and start >= args.pose_sim - 0.1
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
        "INSERT INTO photo(asset_id, shoot, day, stack_id, pos, same_as, edited_any, n_dogs, pre)"
        " VALUES(?,?,?,?,?,?,?,?,?)",
        [(ids[i], folder[lead[i]] + "\x1f" + day[lead[i]], day[lead[i]], int(stack_of[i]), int(pos[i]),
          None if lead[i] == i else ids[lead[i]], int(edited_any[lead[i]]), int(n_dogs[i]), float(pre[i]))
         for i in range(n)])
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
