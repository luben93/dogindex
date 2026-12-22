# dog-index

Find every dog in a large photo library, work out **which individual dog** each one is,
rank the photos by quality, and fix the mistakes on a review page in your browser.

It runs on your own computer. The photo folder is only read; everything the tool
produces (index, dog crops, your names) lives in one work folder next to the code. The
one exception is switched off until you turn it on: writing the dog names as keywords
next to the photos, for other photo programs.

Not comfortable in a terminal? Open this folder in an AI coding assistant and ask it to
set the tool up for your photos. [AGENTS.md](AGENTS.md) tells it how.

## What you get

- A group per dog. Folder names such as `rex 9th birthday/` are used as a first hint; you
  name the rest on the review page.
- A review page: name, merge and split groups, mark photos that are not that dog, undo any
  edit, and restore the grouping from before a re-learn.
- Photos that look wrongly grouped are marked with the reason and sorted first: wrong coat
  colour, two "same" dogs in one photo, looks more like another named dog, taken before
  the dog was born.
- A by-day view, filters for JPG / edited JPG / RAW, and the best photos first.

## Requirements

- Linux or macOS, [uv](https://docs.astral.sh/uv/). `uv` installs Python 3.12 and all
  dependencies on first run; there is nothing else to install.
- A GPU helps a lot (developed on a 6 GB NVIDIA card). It runs on CPU, slowly.
- About 1.5 GB for the models, downloaded to `models/` on first run, plus roughly 20 MB of
  work folder per 1,000 dogs found.
- The photos as a folder this computer can read. See "Where the photos are" below.

Reads JPG, PNG, HEIC, PSD and camera RAW files.

## Getting started

```bash
cp config.example.env config.env     # then set PHOTOS_DIR to your photo folder
./dog.sh scan                        # list the photos
./dog.sh jpg                         # quick first pass: JPG/PNG/PSD only
./dog.sh cluster                     # group the dogs
./dog.sh page                        # review page, by default http://127.0.0.1:8766/
```

Then, when you have time, `./dog.sh all` analyses the remaining files (RAW files are
slow: expect hours for a library of several hundred thousand photos). Every step can be
stopped and started again; finished photos are never redone. Run `./dog.sh` for the list
of steps.

The review page has no login. Keep `PAGE_HOST` at `127.0.0.1`, or set it to a LAN address
on a network you trust. Do not expose it to the internet.

## Docker (TrueNAS and other servers)

`ghcr.io/luben93/dogindex` is a CPU image for x86-64 servers, built by GitHub on every
push to `main`. `compose.yaml` starts two containers: the review page, and a scheduler
that runs `./dog.sh nightly` once a day. It re-learns only when there are new dogs or edits.

1. Create the `work` and `models` folders, owned by the user in `compose.yaml` (568 is
   the TrueNAS `apps` user). That user must also be able to read the photos. To keep an
   existing index, use its `work` folder; the photo folder must have the same structure
   inside.
2. Set the paths, time zone and host name in `compose.yaml`, then `docker compose up -d`.
   On TrueNAS, paste the file under Apps > Install via YAML instead.
3. Run any other step by hand in the page container:
   `docker compose exec page ./dog.sh jpg`.

Run only one scheduler per index: remove an older cron job first. Settings from
`config.env` go under `environment:`. The photos are mounted read-only; `WRITE_XMP` needs
`read_only: false` on that mount.

## Where the photos are

`PHOTOS_DIR` is any folder this computer can read. The tool does not care how it got there:

- **A local disk or USB drive.** Point `PHOTOS_DIR` at it. Nothing else to set up.
- **A network share (SMB/NFS).** Mount it the way you normally do, read-only if you can,
  and point `PHOTOS_DIR` at the mount point.
- **Another machine over SSH.** Set `PHOTOS_REMOTE` (`host:/path`) and run `./dog.sh mount`,
  which attaches it read-only with `sshfs`.

Photos are remembered by their path relative to `PHOTOS_DIR`, so the same library can
later be reached another way (a USB drive today, a share tomorrow) without re-indexing,
as long as the folder structure inside is the same. Over a network, reading RAW files is
the slow part; a wired connection makes a big difference.

## Adapting it to your collection

All of this is in your work folder (`WORK_DIR`, default `work/`), none of it in git:

| File | What it does |
|---|---|
| `names.txt` | One dog name per line. A folder gets a name only when exactly one of these names appears in its path. Without the file, names are guessed from folder names. |
| `hints.csv` | Written by `cluster`: `folder,dog_crops,dog`. Correct or clear the `dog` column by hand where a folder name misleads. |
| `born.csv` | `name,first day[,last day]`, e.g. `Rex,2019-05-01`. Photos outside those dates are not given that name. |

The names you give on the review page always win over folder hints, and a re-learn never
takes a hand-given name away; it only marks it for you to check.

Things you will probably want to change:

- **Which folders to analyse first.** `RECENT_MATCH` and `SHOOTS_MATCH` in `config.env`
  are regular expressions on the folder path, used by `./dog.sh new` and `./dog.sh shoots`.
  `./dog.sh match '<regex>'` does the same for a one-off.
- **"Edited" photos.** `edited_name()` in `dogweb.py` decides from the file name whether a
  JPG was exported from an editor rather than straight from the camera. It knows common
  camera naming (`DSC_1234`, `IMG_1234`, …); add your own camera's pattern there.
- **How eagerly groups are split or joined.** `--coat-gap`, `--min-group`, `--assign-conf`
  and the other `cluster` options: `uv run dogindex.py --help`.
- **Other animals.** The detector keeps the COCO class "dog". The rest (embedding,
  grouping, review page) does not care what the animal is.

## How it works

`dogindex.py` is a single script with one stage per step:

| Stage | What happens |
|---|---|
| `scan` | Lists the photos into a SQLite index. |
| `analyze` | YOLO11 finds the dogs; each dog crop gets a DINOv2 embedding and focus/framing measurements. |
| `faces` | CLIP scores whether the face is visible and filters out crops that are not really a dog. |
| `dates` | Reads the capture date and whether a JPG came from an editor. |
| `cluster` | Learns from folder hints and hand names (LDA), groups the rest (HDBSCAN), then checks its own work: coat colour, same-photo rule, nearest named neighbours, birth dates. |
| `stack` | Folds look-alike frames into stacks for the Select page. A minute; reads no photos. |
| `quality` | Optional: measures face focus, light and background for the Select page. Hours; resumable. |
| `xmp` | Optional, off by default: dog names as keywords in `.xmp` files next to the photos. |
| `serve` | The review page (`dogweb.py`). "Re-learn" on the page runs `cluster` again with your corrections. |

`evalset.py` builds a test library with known answers from the DogFaceNet dataset, to
measure the grouping when changing the algorithm.

## Choosing photos

The **Select** button on the page is for picking the photos worth keeping.

1. Run `./dog.sh stack` once (and again after new photos; `./dog.sh nightly` does it).
   It folds frames that look alike into one **stack**: a burst, the same pose a moment
   later, and copies of the same shot such as an exported JPG next to its original. It
   uses what the index already knows and takes about a minute.
2. On the page, press **Select** and open a shoot (a folder on one day) or a dog. Each
   picture stands for a whole stack and shows how many frames it holds, and whether one
   of them was already edited.
3. Click a picture to see every frame of the stack, best first. Click the star to keep
   a photo. A stack holds one star: giving it to another frame moves it.
4. **Download all** fetches the original files of everything starred as one zip, RAW
   files included, with their folders. The stars are then reset; the set stays under
   **Earlier selections**, where it can be downloaded again or starred again.

5. Optional, and slow: `./dog.sh quality` opens the frames worth choosing between and
   measures what makes a photo of a dog good: is the face in focus and well lit, and
   does the background stay out of the way. It learns what you prefer from the photos
   you edited before and the ones you star, and reports how often it would have put
   your earlier choice first. Only if that beats the old order are the stacks
   re-ordered. It needs at least 100 stacks in which an earlier choice is visible;
   until then it only collects measurements. A graphics card makes it practical. It reads
   the photos again (hours for a big library) and can be stopped and started. It
   downloads one more model (about 600 MB) the first time.

Nothing here changes the photo folder. The whole-photo previews are made the first time
a shoot is opened, so the first visit is slower than the next.

With `WRITE_XMP=on` (next section), photos that were starred and downloaded also get a
five-star rating in their `.xmp` file.

## Dog names in other photo programs (off by default)

`./dog.sh xmp` writes a small `.xmp` file next to each photo of a named dog, holding the
name as a keyword (`Dogs > Rex`). Lightroom Classic, darktable, digiKam and Immich read
such files, so you can then search for a dog by name there.

It is the only part of this tool that writes into your photo folder, so it starts
switched off:

1. Run `./dog.sh xmp`. With the switch off it only reports what it would write.
2. If that looks right, set `WRITE_XMP=on` in `config.env`.
3. Run `./dog.sh xmp` again. Repeat it whenever you have named or corrected dogs;
   `./dog.sh nightly` does it for you while the switch is on.

To stop, set `WRITE_XMP=off`. Files already written stay where they are.

What it will and will not do:

- It only adds new `.xmp` files. Your photos are never changed.
- A photo that already has an `.xmp` file from another program is skipped, so edits
  saved there by Lightroom or darktable are safe. This also means those photos do not
  get the dog keyword.
- It later updates or removes only files that are still exactly as it wrote them. Once
  another program has saved into one, the tool leaves it alone for good.
- Every photo that carries a dog's name is written: named by you, named after its
  folder, or recognised by the tool as a dog it already knows. Unnamed groups and photos
  marked "check" are not. Go through the "to check" photos on the page first.
- The photo folder must be writable. `./dog.sh mount` attaches it read-only, so mount it
  yourself if you want this.

Limits and cautions:

- Lightroom Classic reads `.xmp` files for RAW photos only, not for JPG or PSD, and
  normally only when a photo is imported.
- For photos already in a Lightroom catalogue, Lightroom has a command to re-read
  metadata from the file. It replaces what the catalogue holds for that photo with what
  is in the file, which can discard keywords, ratings or edits that exist only in the
  catalogue. Find out what it does in your version, and try it on a copy first.
- darktable and digiKam expect `photo.jpg.xmp` naming: set `XMP_NAMING=ext`.
- Tested here on the files themselves, not yet inside each of those programs.

## Future plans: albums in Immich or Google Photos

Today the result lives only in this tool. The plan is to push it out as albums, one per
dog plus a "best of" per dog, so the grouping is useful where the photos are actually
looked at, and stays up to date when new photos arrive.

- **Immich.** A first, untested version exists on an `immich` branch (if it is published
  alongside this one): album sync through the
  Immich API, setup of the photo folder as an external library, and Immich's
  machine-learning container running on this computer's GPU.
- **Google Photos.** Not started. As far as we know its API is limited to albums and
  photos that the app itself uploaded, which would mean uploading the chosen photos
  rather than labelling the ones already there. To be checked before any work starts.

## Privacy

`.gitignore` keeps `config.env`, the work folders, models, logs and key files out of the
repository. If you fork this, check `git status` before your first commit: your index
contains folder names and thumbnails of your photos.

## Third-party models

Downloaded at first run, each under its own licence; check them before reusing this:
Ultralytics YOLO11 (AGPL-3.0), DINOv2 (Apache-2.0), OpenAI CLIP (MIT), and for the optional
`quality` step Google OWLv2 (Apache-2.0).

## Licence

AGPL-3.0-or-later, see [LICENSE](LICENSE). The dog detector this tool is built on
(Ultralytics YOLO) is AGPL-3.0, so this code carries the same licence.
