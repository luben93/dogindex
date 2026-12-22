#!/usr/bin/env bash
# Run the dog index. Every step is resumable; nothing is redone. Settings: config.env
#   ./dog.sh mount     attach PHOTOS_REMOTE read-only over sshfs (only if the photos are on another machine)
#   ./dog.sh page      start the review page
#   ./dog.sh scan      list the photos
#   ./dog.sh jpg       quick first pass: only JPG, PNG and PSD files (edited ones first), then faces + dates
#   ./dog.sh all       analyse everything that is left (hours for a big library), then score faces
#   ./dog.sh match RE  analyse only folders whose path matches the regex RE
#   ./dog.sh new       analyse the folders matching RECENT_MATCH
#   ./dog.sh shoots    analyse the folders matching SHOOTS_MATCH
#   ./dog.sh named     analyse folders whose name contains a dog name from WORK_DIR/names.txt
#   ./dog.sh dates     read the capture date of every dog photo, for the per-day view
#   ./dog.sh cluster   group the dogs (same as "Re-learn" on the page)
#   ./dog.sh stack     fold look-alike frames into stacks for the Select page (a minute; reads no photos)
#   ./dog.sh quality   score the frames for the Select page: face focus, light, background.
#                      Reads the photos again: hours for a big library, can be stopped and resumed
#   ./dog.sh xmp       dog names as keywords in .xmp files next to the photos, for other photo
#                      programs. Shows the plan; writes only when WRITE_XMP=on in config.env
#   ./dog.sh nightly   pick up new photos end to end: list, analyse, dates, regroup, stack (+ xmp if on).
#                      Regroups only when there are new dogs or edits since the last time
#   ./dog.sh schedule  run nightly every day at NIGHTLY_AT (default 02:00); used by the Docker setup
set -euo pipefail
cd "$(dirname "$0")"
# in Docker the settings come from the environment instead of config.env
[ -f config.env ] || [ -n "${DOG_PYTHON:-}" ] || { echo "no config.env: cp config.example.env config.env and fill it in" >&2; exit 1; }
if [ -f config.env ]; then set -a; . ./config.env; set +a; fi
: "${PHOTOS_DIR:?set PHOTOS_DIR in config.env}" "${WORK_DIR:=work}" "${PAGE_HOST:=127.0.0.1}" "${PAGE_PORT:=8766}"

# DOG_PYTHON: a Python that already has the packages (the Docker image); otherwise uv provides one
py=(uv run --python 3.12)
[ -z "${DOG_PYTHON:-}" ] || py=("$DOG_PYTHON")
index() { "${py[@]}" dogindex.py "$@" --folder "$PHOTOS_DIR" --work "$WORK_DIR"; }
# batch work runs at low priority so the review page always gets a CPU first
run() { nice -n 15 "${py[@]}" dogindex.py "$@" --folder "$PHOTOS_DIR" --work "$WORK_DIR"; }
analyze() { run analyze "$@" --batch "${BATCH:-16}" --io-threads "${IO_THREADS:-12}"; }
xmp() {
  local apply=()
  [ "${WRITE_XMP:-off}" = on ] && apply=(--apply)
  run xmp --xmp-root "${XMP_ROOT:-Dogs}" --xmp-naming "${XMP_NAMING:-stem}" ${apply[@]+"${apply[@]}"}
  [ "${WRITE_XMP:-off}" = on ] || echo "To write these files, set WRITE_XMP=on in config.env and run ./dog.sh xmp again."
}
need() { [ -n "${!1:-}" ] || { echo "set $1 in config.env" >&2; exit 1; }; }

case "${1:-}" in
  mount)
    need PHOTOS_REMOTE
    mkdir -p "$PHOTOS_DIR"
    mountpoint -q "$PHOTOS_DIR" || sshfs -o ro,reconnect,ServerAliveInterval=15,ServerAliveCountMax=3,kernel_cache,max_conns=12 \
      "$PHOTOS_REMOTE" "$PHOTOS_DIR"
    ls "$PHOTOS_DIR" >/dev/null && echo "mounted" ;;
  page)  index serve --host "$PAGE_HOST" --port "$PAGE_PORT" ${SMB_BASE:+--smb-base "$SMB_BASE"} \
           ${PAGE_ALLOW_HOST:+--allow-host "$PAGE_ALLOW_HOST"} ;;
  scan)  run scan ;;
  jpg)   run scan
         analyze --name-match '\.(jpe?g|png|psd)$' && run faces && run dates --io-threads "${IO_THREADS:-12}" ;;
  all)   analyze && run faces ;;
  match) [ -n "${2:-}" ] || { echo "usage: ./dog.sh match REGEX" >&2; exit 1; }
         analyze --match "$2" && run faces ;;
  new)    need RECENT_MATCH; analyze --match "$RECENT_MATCH" && run faces ;;
  shoots) need SHOOTS_MATCH; analyze --match "$SHOOTS_MATCH" && run faces ;;
  named)
    names=$(grep -v '^[[:space:]]*$' "$WORK_DIR/names.txt" | paste -sd'|')
    analyze --match "(^|.*[^a-zA-Zà-ÿ])(?i:$names)([^a-zA-Zà-ÿ]|\$)" && run faces ;;
  dates)   run dates --io-threads "${IO_THREADS:-12}" ;;
  cluster) run cluster ;;
  stack)   run stack ;;
  quality) run quality --io-threads "${IO_THREADS:-12}" ;;
  xmp)     xmp ;;
  nightly)
    [ -z "${PHOTOS_REMOTE:-}" ] || ./dog.sh mount
    # with the photos detached, every photo still waiting would be marked as unreadable for good
    [ -n "$(ls -A "$PHOTOS_DIR")" ] || { echo "$PHOTOS_DIR is empty: are the photos attached?" >&2; exit 1; }
    run scan && analyze && run faces && run dates --io-threads "${IO_THREADS:-12}" \
      && run cluster --if-changed && run stack && { [ "${WRITE_XMP:-off}" != on ] || xmp; } ;;
  schedule)
    at="${NIGHTLY_AT:-02:00}"
    while :; do
      next=$(date -d "today $at" +%s)
      [ "$next" -gt "$(date +%s)" ] || next=$(date -d "tomorrow $at" +%s)
      echo "next run: $(date -d "@$next")"
      sleep $((next - $(date +%s)))
      ./dog.sh nightly || echo "nightly run failed; trying again tomorrow" >&2
    done ;;
  *) sed -n '2,21p' "$0" ;;
esac
