#!/usr/bin/env bash
# All-atom polyethylene: build with Moltemplate, then run the Tg and Tm scans.
#
#   ./run_example.sh smoke   # a few minutes: checks the build and both decks run
#   ./run_example.sh full    # the real protocol (~90 ns + ~40 ns of MD; needs a
#                            # GPU or many cores)
#
# Environment:
#   LMP        LAMMPS executable (default: lmp)
#   LMP_FLAGS  extra flags, e.g. "-sf omp -pk omp 16" or "-sf gpu -pk gpu 1"
#   OUT        output folder (default: runs/<preset>)
#   SEED       velocity seed (default: 4928459)
#   ONLY       "tg" or "tm" to run just one scan
#
# Needs: moltemplate (pip install moltemplate), LAMMPS with the MOLECULE package.
set -euo pipefail

PRESET="${1:-smoke}"
LMP="${LMP:-lmp}"
LMP_FLAGS="${LMP_FLAGS:-}"
SEED="${SEED:-4928459}"
ONLY="${ONLY:-}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT:-$HERE/runs/$PRESET}"

case "$PRESET" in
  smoke)  # tiny run lengths: only checks that everything runs
    TG_ARGS=(-var n_min 50 -var n_melt 500 -var n_equil 100 -var n_prod 100 -var T_step 80)
    TM_ARGS=(-var n_min 50 -var n_settle 200 -var n_equil 100 -var n_prod 100 -var T_step 90) ;;
  full)   # the deck defaults: 2 ns per stage, 20 K steps
    TG_ARGS=(); TM_ARGS=() ;;
  *)
    echo "unknown preset '$PRESET' (use smoke or full)" >&2; exit 1 ;;
esac

mkdir -p "$OUT"
cd "$OUT"

# ---- build (Moltemplate finds loplsaa2024.lt in its own force_fields folder)
cp "$HERE"/moltemplate/*.lt .
for system in amorphous crystal; do
  if [[ "$ONLY" == "tm" && $system == amorphous ]] || [[ "$ONLY" == "tg" && $system == crystal ]]; then
    continue
  fi
  if [[ ! -f $system.data ]]; then
    echo ">> moltemplate $system.lt"
    moltemplate.sh "$system.lt" > "moltemplate_$system.log" 2>&1
  fi
done

run_deck() {
  local deck="$1" log="$2"; shift 2
  echo ">> $deck"
  # shellcheck disable=SC2086
  "$LMP" $LMP_FLAGS -in "$HERE/$deck" -log "$log" -screen none -var seed "$SEED" "$@"
}

if [[ "$ONLY" != "tm" ]]; then
  run_deck cool_tg.in cool_tg.log ${TG_ARGS[@]+"${TG_ARGS[@]}"}
  # Did the melt reach a steady density before cooling? (run 0 = minimize, run 1 = melt)
  [[ $PRESET == full ]] && polymd plateau cool_tg.log --run 1 --column Density --window 500000 --json plateau_melt.json
  polymd tg cooling.dat --units real --json tg.json --plot cooling.png
fi
if [[ "$ONLY" != "tg" ]]; then
  run_deck heat_tm.in heat_tm.log ${TM_ARGS[@]+"${TM_ARGS[@]}"}
  [[ $PRESET == full ]] && polymd plateau heat_tm.log --run 1 --column Density --window 500000 --json plateau_crystal.json
  polymd tm heating.dat --units real --json tm.json --plot heating.png
fi
echo "done: results in $OUT"
