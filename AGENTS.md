# Notes for AI assistants

You are helping someone sort the dogs in their photo library. Assume they are not
technical: you run the commands, they look at the review page in their browser and tell
you what they see. Explain what you are about to do in plain words, and say how long it
will take before starting anything slow.

## What this is

One Python script (`dogindex.py`) with a review page (`dogweb.py`), driven through
`./dog.sh`. Settings are in `config.env`. `uv` installs Python and every dependency on
first use; do not create virtual environments or install packages yourself.

## First-time setup

1. Check `uv --version`. If it is missing, ask before installing it
   (https://docs.astral.sh/uv/).
2. `cp config.example.env config.env`
3. Ask the person where their photos are and set `PHOTOS_DIR` to that folder. A USB
   drive or an already-mounted network share is just a path. Only use `PHOTOS_REMOTE`
   and `./dog.sh mount` for a machine reached over SSH.
4. Leave every other setting as it is unless asked.

## Normal run

| Step | Command | What to expect |
|---|---|---|
| 1 | `./dog.sh scan` | Lists the photos. Seconds to minutes. |
| 2 | `./dog.sh jpg` | Finds the dogs in JPG/PNG/PSD files. First run downloads about 1.5 GB of models. Roughly 1 s per photo without a graphics card, many times faster with one. |
| 3 | `./dog.sh cluster` | Groups the dogs. Seconds for a small library, minutes for a big one. |
| 4 | `./dog.sh page` | Starts the review page and keeps running. Give the person the address it prints. |
| 5 | `./dog.sh all` | Later: the remaining files, including RAW. Can take many hours. |

- `./dog.sh stack` prepares the **Select** view (choosing photos, stars, download). It
  takes about a minute, reads no photos, and is safe to repeat. Run it after `cluster`
  when the person wants to choose photos. Stars are kept across runs.
- `./dog.sh quality` improves the order inside stacks. It reads the photos again and
  takes hours for a big library: say so first, run it in the background, and not at the
  same time as `all`. It can be stopped and started; finished frames are not redone.
- Start `page` and `all` as background jobs; `page` never exits on its own.
- Every step can be stopped and started again. Finished photos are not redone, so never
  delete anything to "start clean".
- After new photos have been analysed, run `./dog.sh cluster` again, or have the person
  press **Re-learn** on the page. Both do the same thing.
- `./dog.sh` with no argument lists all steps.

## What the person does on the page

Under **Select** they open a shoot or a dog, star the photos to keep and press Download
all, which gives them one zip of the original files and resets the stars. Past sets are
under Earlier selections; never delete them from the index.

They name groups, merge groups that are the same dog, mark photos that are not that dog,
and press Re-learn. Photos the tool is unsure about are shown first with the reason.
"Undo" reverts the last edits; "Restore" brings back the grouping from before a Re-learn.
You do not need to edit names for them, and should not change the index by hand.

Files in `WORK_DIR` they may ask you to edit instead (plain text, see README):
`names.txt`, `hints.csv`, `born.csv`. Run `./dog.sh cluster` afterwards.

## Rules

- **Never write to, move, rename or delete anything in the photo folder.** The only
  thing allowed to write there is `./dog.sh xmp`, and only after the person has said yes
  (see below).
- **Never delete `WORK_DIR`** (default `work/`) or `index.db`. It holds every name the
  person has given, and hours of computing.
- **Keep the page private.** `PAGE_HOST=127.0.0.1` means this computer only. Change it to
  the computer's own network address only if the person asks to open the page from
  another device at home. It has no password: never put it on the internet, and do not
  set up tunnels or port forwarding to it.
- **Do not commit or upload** `config.env`, `WORK_DIR`, `models/` or anything from the
  photo folder. `.gitignore` already excludes them; do not override it.
- If a step fails, read the message and report it. Do not work around a failure by
  deleting data, and do not edit `index.db` directly.

## Writing dog names next to the photos (`WRITE_XMP`)

Off by default. It creates `.xmp` keyword files in the photo folder so other photo
programs can search by dog name. The README section "Dog names in other photo programs"
has the details.

1. Run `./dog.sh xmp`. While the switch is off this only prints a plan.
2. Show the person the numbers and explain that this adds files next to their photos.
3. Only if they agree, set `WRITE_XMP=on` in `config.env` and run `./dog.sh xmp` again.

Never turn it on by yourself, and never pass `--apply` to `dogindex.py xmp` directly.

## Checking progress

- Running steps print a counter such as `1200/5400 photos, 800 dogs`.
- `./dog.sh scan` prints how many photos are in the index.
- If `./dog.sh scan` reports 0 photos, the drive or share is probably not attached or
  `PHOTOS_DIR` is wrong: ask the person, do not guess another path.

## Changing the code

- Keep `dogindex.py` importable at all times: the running page reloads itself when the
  file changes.
- Nothing personal belongs in tracked files: no addresses, host names, folder paths or
  dog names. Put them in `config.env`.
- To measure a change to the grouping, `evalset.py` builds a test library with known
  answers from the public DogFaceNet dataset.
- Checked from a clean copy with a small test library: `scan`, `jpg`, `cluster`, `page`,
  `xmp`. The other steps reuse the same code with different filters and are not checked
  separately.
