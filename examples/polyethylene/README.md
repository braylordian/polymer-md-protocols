# All-atom polyethylene: Tg and Tm

Simulated DSC on a real polymer: 24 chains of PE100 (7,248 atoms), built with Moltemplate using the L-OPLS force field.

- **Tg:** start from a melt at 500 K and cool to 100 K in 20 K steps while tracking density. The glass transition is where the slope changes.
- **Tm:** start from a crystal at 300 K and heat to 480 K. Melting shows up as a jump in volume.

Each temperature step gets 2 ns to equilibrate and 2 ns to average. To keep it affordable, the atomic charges are switched off. They're tiny for PE and barely affect Tg, and leaving them out skips the most expensive part of the calculation.

## Run it

```bash
pip install moltemplate
./run_example.sh smoke    # quick check that everything runs
./run_example.sh full     # the real thing: about 130 ns of MD, so it needs a GPU or lots of cores
```

## Results

Results will be added once the full-length scans have been run.

## Notes

- MD cools about ten orders of magnitude faster than a real DSC, so simulated Tg comes out higher than experiment. It's best for comparing systems, not for matching literature values exactly.
- 24 chains is a small crystal, so treat Tm as a rough estimate.

Force field: L-OPLS, Siu, Pluhackova and Böckmann, *J. Chem. Theory Comput.* 8, 1459 (2012).
