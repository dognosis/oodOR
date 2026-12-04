#!/usr/bin/env bash
# One-way export: the working monorepo -> this public-facing repo.
#
# The direction is deliberate and must stay one-way. The monorepo holds 1.7 TB of
# receptor data, internal issue threads and unreleased work; this repo holds the
# benchmark only. Syncing the other way would drag that in. Edit code in the
# monorepo, run this, commit here.
#
# Usage: tools/sync_from_monorepo.sh [/path/to/monorepo]   (default /mnt/e/or)
set -euo pipefail

SRC="${1:-/mnt/e/or}"
DST="$(cd "$(dirname "$0")/.." && pwd)"
[ -d "$SRC/olfbench" ] || { echo "no $SRC/olfbench"; exit 1; }

# The package. Caches are regenerable, logs carry absolute paths and noise.
#
# results/ is NOT swept in wholesale. rsync does not consult git, so a --delete sync
# publishes whatever is sitting in the directory -- untracked files, aborted sweeps,
# superseded runs -- next to the current ones, under names that differ only in a
# ten-digit timestamp. Published results come from the allowlist below instead.
#
# The driver scripts do not ship. They hardcode /home and /mnt paths and a conda
# environment nobody else has, and they carry internal operational notes.
rsync -a --delete \
  --exclude '__pycache__/' --exclude '.cache/' --exclude '*.pyc' --exclude '*.log' \
  --exclude 'results/' \
  --exclude 'run_*.sh' --exclude 'queued_sweep.sh' \
  "$SRC/olfbench/" "$DST/olfbench/"

# Published results, by explicit allowlist. --delete so a file dropped from the list
# leaves the repo, and --ignore-missing-args so a typo or a not-yet-run file is a
# warning here rather than a silent omission nobody sees.
LIST="$DST/tools/published_results.txt"

# The allowlist is authoritative, so the directory is rebuilt from it rather than
# merged into. rsync --delete does NOT prune here: with --files-from it is given a
# file list, not a directory to recurse, so extraneous files on the receiver are
# never considered. Clearing first is what actually makes a file dropped from the
# list leave the repo. Nothing is lost -- every published file is a copy.
# results/README.md is written and maintained HERE, not in the monorepo -- it
# describes this repository's published subset, which is a different set of files
# from the monorepo's results directory. So it is the one thing the rebuild spares.
mkdir -p "$DST/olfbench/results"
find "$DST/olfbench/results" -type f ! -name 'README.md' -delete
grep -v -e '^[[:space:]]*#' -e '^[[:space:]]*$' "$LIST" > /tmp/olfbench_published.$$
missing=0
while IFS= read -r f; do
  [ -f "$SRC/olfbench/results/$f" ] || { echo "  MISSING from monorepo: $f"; missing=$((missing+1)); }
done < /tmp/olfbench_published.$$
rsync -a --ignore-missing-args \
  --files-from=/tmp/olfbench_published.$$ \
  "$SRC/olfbench/results/" "$DST/olfbench/results/"
rm -f /tmp/olfbench_published.$$
[ "$missing" -eq 0 ] || echo "  ($missing allowlisted file(s) not found -- results/ is incomplete)"

# Frozen splits travel with the code; that is the point of freezing them.
rsync -a --delete "$SRC/olfbench/splits_frozen/" "$DST/olfbench/splits_frozen/"

# Design docs. `#NN` means a GitLab issue in the monorepo and would silently
# become a link to an unrelated GitHub issue here, so it is rewritten on export.
for f in BENCHMARK_DESIGN.md DATASETS_AND_PRIOR_ART.md GLOSSARY.md; do
  [ -f "$SRC/docs/$f" ] || continue
  sed -E 's/(^|[^A-Za-z0-9_#/])#([0-9]{1,4})\b/\1internal issue \2/g' \
    "$SRC/docs/$f" > "$DST/docs/$f"
done

# An --exclude also protects a file already on the receiver from --delete, so the
# driver scripts excluded above would simply survive. They are removed explicitly.
rm -f "$DST/olfbench"/run_*.sh "$DST/olfbench/queued_sweep.sh"

echo "synced from $SRC"
git -C "$DST" status --short
