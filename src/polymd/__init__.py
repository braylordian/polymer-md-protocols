"""Analysis tools for generic coarse-grained polymer MD protocols.

Modules
-------
build      random-walk bead-spring chains written as a LAMMPS data file
io         read the whitespace-delimited tables the LAMMPS decks write
tg         glass transition temperature from a cooling scan (hinge fit)
tm         melting temperature from a heating scan (volume jump)
mechanics  modulus, yield, toughness, Poisson's ratio from a stress-strain curve
diffusion  diffusion coefficient from mean-squared displacement
rdf        first-shell structure from g(r)
plateau    check a thermo quantity has stopped drifting before measuring
"""

__version__ = "0.1.0"
