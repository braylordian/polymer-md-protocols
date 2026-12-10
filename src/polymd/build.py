"""Build a melt of linear bead-spring chains as a LAMMPS data file.

Each chain is a random walk with fixed bond length. Steps that fold back onto
the bead two positions earlier are rejected, so chains start without
immediate overlaps along the backbone. Overlaps between different chains are
removed later by the soft push-off stage in ``lammps/in.equilibrate.lmp``.

All quantities are in reduced Lennard-Jones units.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Melt:
    positions: np.ndarray  # (n_atoms, 3), wrapped into the box
    images: np.ndarray  # (n_atoms, 3) integer image flags
    molecule: np.ndarray  # (n_atoms,) 1-based chain id
    bonds: np.ndarray  # (n_bonds, 2) 1-based atom ids
    box_length: float

    @property
    def n_atoms(self) -> int:
        return len(self.positions)

    def unwrapped(self) -> np.ndarray:
        return self.positions + self.images * self.box_length


def _random_unit_vectors(rng: np.random.Generator, n: int) -> np.ndarray:
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def build_melt(
    n_chains: int,
    chain_length: int,
    density: float = 0.85,
    bond_length: float = 0.97,
    min_backfold: float = 1.02,
    seed: int = 1,
) -> Melt:
    """Generate ``n_chains`` random-walk chains of ``chain_length`` beads.

    ``min_backfold`` is the smallest allowed distance between bead i and bead
    i-2, which prevents sharp reversals of the backbone.
    """
    if n_chains < 1 or chain_length < 2:
        raise ValueError("need at least one chain of at least two beads")
    if density <= 0:
        raise ValueError("density must be positive")

    rng = np.random.default_rng(seed)
    n_atoms = n_chains * chain_length
    box = (n_atoms / density) ** (1.0 / 3.0)

    unwrapped = np.empty((n_atoms, 3))
    molecule = np.repeat(np.arange(1, n_chains + 1), chain_length)
    idx = 0
    for _ in range(n_chains):
        unwrapped[idx] = rng.uniform(0.0, box, size=3)
        for k in range(1, chain_length):
            while True:
                step = _random_unit_vectors(rng, 1)[0] * bond_length
                trial = unwrapped[idx + k - 1] + step
                if k < 2 or np.linalg.norm(trial - unwrapped[idx + k - 2]) >= min_backfold:
                    break
            unwrapped[idx + k] = trial
        idx += chain_length

    images = np.floor(unwrapped / box).astype(int)
    positions = unwrapped - images * box

    starts = np.arange(n_chains) * chain_length
    first = (starts[:, None] + np.arange(chain_length - 1)[None, :]).ravel() + 1
    bonds = np.column_stack([first, first + 1])

    return Melt(positions, images, molecule, bonds, box)


def write_lammps_data(melt: Melt, path: str, title: str = "bead-spring melt") -> None:
    """Write ``melt`` in LAMMPS ``atom_style bond`` format (one atom and bond type)."""
    L = melt.box_length
    lines = [
        f"LAMMPS data file: {title}",
        "",
        f"{melt.n_atoms} atoms",
        f"{len(melt.bonds)} bonds",
        "1 atom types",
        "1 bond types",
        "",
        f"0.0 {L:.6f} xlo xhi",
        f"0.0 {L:.6f} ylo yhi",
        f"0.0 {L:.6f} zlo zhi",
        "",
        "Masses",
        "",
        "1 1.0",
        "",
        "Atoms # bond",
        "",
    ]
    for i, ((x, y, z), (ix, iy, iz), mol) in enumerate(
        zip(melt.positions, melt.images, melt.molecule), start=1
    ):
        lines.append(f"{i} {mol} 1 {x:.6f} {y:.6f} {z:.6f} {ix} {iy} {iz}")
    lines += ["", "Bonds", ""]
    for j, (a, b) in enumerate(melt.bonds, start=1):
        lines.append(f"{j} 1 {a} {b}")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
