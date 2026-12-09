# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pyarrow"]
# ///
"""Ground-truth test for the individual-dog grouping, built from DogFaceNet.

build  lay the dataset out the way a real library looks:
         <Name>/        60% of each known dog's photos  (the folder-name hint)
         2024-01-01/    the other 40%, plus dogs that have no folder at all
       The true dog is kept in the file name only, which the indexer never reads.
score  compare what the indexer decided with the truth.
"""
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

MIXED = "2024-01-01"


def name_for(i: int) -> str:
    return "Rex" + chr(97 + i // 26) + chr(97 + i % 26)  # letters only: survives name guessing


def build(src: Path, out: Path, n_known: int, n_unknown: int):
    import pyarrow.parquet as pq

    files = sorted(src.glob("*.parquet"))
    counts = Counter()
    for f in files:
        counts.update(pq.read_table(f, columns=["label"])["label"].to_pylist())
    top = [lab for lab, _ in counts.most_common(n_known + n_unknown)]
    known = {lab: name_for(i) for i, lab in enumerate(top[:n_known])}
    unknown = {lab: f"unk{i:02d}" for i, lab in enumerate(top[n_known:])}
    print(f"build: {len(known)} named dogs with {counts[top[n_known - 1]]}-{counts[top[0]]} photos, "
          f"{len(unknown)} dogs without a folder ({counts[top[-1]]}-{counts[top[n_known]]} photos)")
    images = defaultdict(list)
    for f in files:
        t = pq.read_table(f)
        for lab, img in zip(t["label"].to_pylist(), t["image"].to_pylist()):
            if lab in known or lab in unknown:
                images[lab].append(img["bytes"])
    rng = random.Random(0)
    (out / MIXED).mkdir(parents=True, exist_ok=True)
    n_named = n_held = n_unk = 0
    for lab, blobs in images.items():
        rng.shuffle(blobs)
        if lab in known:
            name, cut = known[lab], round(len(blobs) * 0.6)
            (out / name).mkdir(exist_ok=True)
        else:
            name, cut = unknown[lab], 0
        for k, b in enumerate(blobs):
            folder = name if k < cut else MIXED
            (out / folder / f"{name}__{k:03d}.jpg").write_bytes(b)
            n_named += k < cut
            n_held += k >= cut and lab in known
            n_unk += lab in unknown
    print(f"build: {n_named} photos in named folders, {n_held} held-out photos of those dogs "
          f"and {n_unk} photos of folder-less dogs in {MIXED}/")


def score(work: Path):
    con = sqlite3.connect(f"file:{work / 'index.db'}?mode=ro", uri=True)
    assets = con.execute("SELECT ref, folder, n_dogs FROM assets").fetchall()
    held = [a for a in assets if a[1] == MIXED]
    print(f"photos: {len(assets)} total; dog found in "
          f"{sum(1 for a in assets if a[2])}/{len(assets)}; "
          f"more than one dog found in {sum(1 for a in assets if (a[2] or 0) > 1)}")
    rows = con.execute(
        "SELECT a.ref, a.folder, d.label, d.suspect FROM dogs d JOIN assets a ON a.id=d.asset_id"
        " WHERE a.n_dogs=1").fetchall()
    truth = lambda ref: Path(ref).name.split("__")[0]
    names = {r[2] for r in rows if r[1] != MIXED}

    k = Counter()
    confused = Counter()
    for ref, folder, label, _ in rows:
        if folder != MIXED or truth(ref).startswith("unk"):
            continue
        t = truth(ref)
        if label == t:
            k["right"] += 1
        elif label in names:
            k["wrong"] += 1
            confused[(t, label)] += 1
        else:
            k["unnamed"] += 1
    n = sum(k.values())
    print(f"\nheld-out photos of named dogs ({n} single-dog photos of {len(held)} in {MIXED}/):")
    for key, text in (("right", "given the right name"), ("wrong", "given another dog's name"),
                      ("unnamed", "left unnamed (Unknown/Unsorted)")):
        print(f"  {k[key]:5d}  {100 * k[key] / max(1, n):5.1f}%  {text}")
    if k["right"] + k["wrong"]:
        print(f"  => of the photos it did name, {100 * k['right'] / (k['right'] + k['wrong']):.1f}% are correct")
    for (t, l), c in confused.most_common(5):
        print(f"       {c} x {t} called {l}")

    u = Counter()
    clusters = defaultdict(Counter)
    for ref, folder, label, _ in rows:
        t = truth(ref)
        if not t.startswith("unk"):
            if folder == MIXED and label.startswith("Unknown dog"):
                clusters[label][t] += 1
            continue
        if label in names:
            u["named"] += 1
        elif label.startswith("Unknown dog"):
            u["grouped"] += 1
            clusters[label][t] += 1
        else:
            u["unsorted"] += 1
    n = sum(u.values())
    print(f"\nphotos of dogs that have no folder ({n}):")
    for key, text in (("named", "wrongly given a named dog's name"),
                      ("grouped", "put in an 'Unknown dog' group"), ("unsorted", "left Unsorted")):
        print(f"  {u[key]:5d}  {100 * u[key] / max(1, n):5.1f}%  {text}")
    if clusters:
        pure = sum(c.most_common(1)[0][1] for c in clusters.values())
        total = sum(sum(c.values()) for c in clusters.values())
        mixed = sum(1 for c in clusters.values() if len(c) > 1)
        print(f"  'Unknown dog' groups: {len(clusters)}, {100 * pure / total:.1f}% of their photos "
              f"belong to the group's main dog; {mixed} groups mix two or more dogs")

    sus = [(truth(r[0]), r[2]) for r in rows if r[3]]
    print(f"\nphotos flagged 'check' inside named folders: {len(sus)} "
          f"(all are in fact correctly filed, so each one is a false alarm)")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    else:
        score(Path(sys.argv[2]))
