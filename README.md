# Polymer MD protocols

LAMMPS workflows for simulating standard polymer property tests, plus a small Python package that analyzes the results.

The idea is to run the same tests you'd do in a lab, like DSC and tensile testing, but in molecular dynamics. The usual numbers (glass transition, melting point, modulus, yield, diffusion) then come out automatically and reproducibly.

## What's here

- **Coarse-grained polymer** (bead-spring model). It's fast enough to run on a laptop and covers every test below.
- **All-atom polyethylene**: 24 PE chains (about 7,000 atoms) built with Moltemplate and the L-OPLS force field, set up for Tg and Tm scans. [More here](examples/polyethylene/README.md).

| Simulated test | What it gives |
|---|---|
| DSC cooling scan | Glass transition (Tg), thermal expansion |
| DSC heating scan (PE) | Melting point (Tm) |
| Tensile test | Modulus, yield, Poisson's ratio, toughness |
| Diffusion (MSD) | How fast whole chains move |
| Structure (RDF) | How neighbors pack around each other |

## Results (coarse-grained demo)

<p>
  <img src="docs/figures/cooling.png" width="49%" alt="Specific volume vs temperature; the kink marks Tg">
  <img src="docs/figures/tensile.png" width="49%" alt="Stress-strain curve with modulus fit and yield point">
  <img src="docs/figures/msd.png" width="49%" alt="Chain mean-squared displacement vs time">
  <img src="docs/figures/rdf.png" width="49%" alt="g(r) of the melt and the glass">
</p>

- **Tg** is the kink where specific volume vs. temperature changes slope, the same thing a DSC picks up.
- **The tensile curve** shows the elastic region, a yield peak around 5% strain, then plastic flow.
- **In g(r)**, the glass has a sharper first-neighbor peak than the melt, so it's more tightly packed.

In reduced LJ units: Tg ≈ 0.46, modulus ≈ 43, yield ≈ 1.4, Poisson's ratio ≈ 0.38.

## Things I paid attention to

- **Equilibration first.** Each run checks that density has leveled off before anything gets measured.
- **Clean averaging.** Values are averaged over the full sampling window, not just snapshots, which cuts down on noise.
- **Replicates.** Two random seeds gave a modulus of 36 and 43, so single runs aren't enough for mechanical properties.
- **Reproducibility.** Every result saves the exact command that produced it.
- **Tests.** Each analysis is checked against data with a known answer, and GitHub Actions reruns everything on each push.

## Try it

```bash
pip install -e ".[dev]" lammps mpich
./run_pipeline.sh smoke    # quick check, a few seconds
./run_pipeline.sh demo     # full demo, under 15 minutes
```

If the pip version of LAMMPS can't find `libmpi`, run `export LD_LIBRARY_PATH=$(python -c 'import sys; print(sys.prefix)')/lib` first.

## Layout

- `lammps/`: simulation input files
- `src/polymd/`: analysis code
- `examples/polyethylene/`: all-atom PE setup
- `tests/`: tests

MIT license.
