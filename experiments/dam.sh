#!/usr/bin/env bash
# The Dam experiment end to end: four lawnmower passes at 0/45/90/135 deg, a
# figure-8 test track, the map fitted on the passes, and the map scored on the
# track. Seeds are those of the original flights. The map fit takes ~14 h.
#
#     experiments/dam.sh ~/data/auv_pose/dam
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:?usage: experiments/dam.sh OUT_DIR}
mkdir -p "$OUT"

fly() {  # name, survey arguments
  nix run .#sim -- -c "python -u experiments/survey.py --out $OUT/$1 --headless $2"
}
place() {  # name, pose
  nix develop --command python experiments/georeference.py "$OUT/$1" --pose "$2" --out "$OUT/$1_$2.csv"
}

fly pass0 "--yaw 0 --seed 10"
fly pass45 "--yaw 45 --seed 12"
fly pass90 "--yaw 90 --seed 11"
fly pass135 "--yaw 135 --seed 13"
fly track8 "--route figure8 --seed 1"
for pass in pass0 pass45 pass90 pass135 track8; do place $pass smoothed; done

nix develop --command python -u experiments/train_map.py \
  "$OUT"/pass{0,45,90,135}_smoothed.csv --out "$OUT/dam.npz"
nix develop --command python experiments/score_track.py "$OUT/track8_smoothed.csv" \
  --track-log "$OUT/track8" --survey-log "$OUT"/pass{0,45,90,135} \
  --map "$OUT/dam.npz" vecchia
