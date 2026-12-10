#!/usr/bin/env bash
# Run every protocol in order and analyse the results.
#
#   ./run_pipeline.sh smoke   # tiny system, seconds; used by the tests
#   ./run_pipeline.sh demo    # 100 chains x 20 beads; produces the README figures
#
# Environment:
#   LMP        LAMMPS executable (default: lmp)
#   LMP_FLAGS  extra flags, e.g. "-sf omp -pk omp 4"
#   OUT        output folder (default: runs/<preset>)
#   SEED       random seed for the build and every run (default: 12345).
#              Repeat with 2-3 seeds to measure run-to-run scatter.
set -euo pipefail

PRESET="${1:-demo}"
LMP="${LMP:-lmp}"
LMP_FLAGS="${LMP_FLAGS:-}"
SEED="${SEED:-12345}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DECKS="$REPO/lammps"
OUT="${OUT:-$REPO/runs/$PRESET}"

case "$PRESET" in
  smoke)
    CHAINS=10;  LEN=10
    NSOFT=2000; NRELAX=500;  NEQ=2000; THERMO=100; MELT_WINDOW=1000
    THI=0.8; TLO=0.2; DT=0.1; NEQ_T=500; NPROD=500
    RATE=0.01; STRAIN=0.1; NEQ_TENS=500; TENS_THERMO=50; GLASS_WINDOW=250
    NMSD=2000; MSD_EVERY=100
    NRDF_EQ=500; NRDF=500; RDF_EVERY=50 ;;
  demo)
    CHAINS=100; LEN=20
    NSOFT=20000; NRELAX=5000; NEQ=100000; THERMO=1000; MELT_WINDOW=50000
    THI=0.8; TLO=0.2; DT=0.05; NEQ_T=10000; NPROD=10000
    RATE=0.001; STRAIN=0.3; NEQ_TENS=10000; TENS_THERMO=500; GLASS_WINDOW=5000
    NMSD=500000; MSD_EVERY=1000
    NRDF_EQ=5000; NRDF=20000; RDF_EVERY=100 ;;
  *)
    echo "unknown preset '$PRESET' (use smoke or demo)" >&2; exit 1 ;;
esac

mkdir -p "$OUT"
cd "$OUT"

run_deck() {
  local deck="$1" log="$2"; shift 2
  echo ">> $deck ($log)"
  # shellcheck disable=SC2086
  "$LMP" $LMP_FLAGS -in "$DECKS/$deck" -log "$log" -screen none \
    -var ff "$DECKS/kg_forcefield.lmp" -var seed "$SEED" "$@"
}

polymd build --chains "$CHAINS" --length "$LEN" --seed "$SEED" -o melt_init.data

run_deck in.equilibrate.lmp equilibrate.log -var nsoft "$NSOFT" -var nrelax "$NRELAX" \
         -var neq "$NEQ" -var thermo_every "$THERMO"
polymd plateau equilibrate.log --column Density --window "$MELT_WINDOW" --json plateau_melt.json

run_deck in.cooling_scan.lmp cooling_scan.log -var Thi "$THI" -var Tlo "$TLO" -var dT "$DT" \
         -var neq "$NEQ_T" -var nprod "$NPROD"

run_deck in.tensile.lmp tensile.log -var T "$TLO" -var rate "$RATE" -var strain_max "$STRAIN" \
         -var nequil "$NEQ_TENS" -var thermo_every "$TENS_THERMO"
# The glass must be settled before the strain starts: check the pre-test run (run 0).
polymd plateau tensile.log --run 0 --column Density --window "$GLASS_WINDOW" --json plateau_glass.json

run_deck in.msd.lmp msd.log -var T 1.0 -var nrun "$NMSD" -var nevery "$MSD_EVERY"

run_deck in.rdf.lmp rdf_melt.log  -var data melt.data  -var T 1.0    -var table rdf_melt.dat \
         -var nequil "$NRDF_EQ" -var nrun "$NRDF" -var nevery "$RDF_EVERY"
run_deck in.rdf.lmp rdf_glass.log -var data glass.data -var T "$TLO" -var table rdf_glass.dat \
         -var nequil "$NRDF_EQ" -var nrun "$NRDF" -var nevery "$RDF_EVERY"

polymd tg        cooling.dat       --json tg.json        --plot cooling.png
polymd tensile   stress_strain.dat --json tensile.json   --plot tensile.png
polymd diffusion msd.dat           --json diffusion.json --plot msd.png
polymd rdf rdf_melt.dat rdf_glass.dat --labels "melt (T = 1.0)" "glass (T = $TLO)" \
           --json rdf.json --plot rdf.png
echo "done: results in $OUT"
