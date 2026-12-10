"""Read the files LAMMPS writes.

``read_table``          whitespace tables with a ``#`` header (``fix ave/time``
                        scalar output, or tables written with ``print``)
``read_vector_blocks``  ``fix ave/time ... mode vector`` output (e.g. an RDF);
                        returns the last block
``read_log_thermo``     the thermo columns of one ``run`` in a LAMMPS log

In ``read_table`` the LAMMPS prefixes are stripped from column names
(``v_strain`` -> ``strain``, ``c_msd[4]`` -> ``msd``), so analysis code can
ask for columns by name.
"""

from __future__ import annotations

import re

import numpy as np


def _clean(name: str) -> str:
    name = re.sub(r"^(v_|c_|f_)", "", name)
    return re.sub(r"\[\d+\]$", "", name)


def _is_number(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def read_table(path: str) -> dict[str, np.ndarray]:
    """Return ``{column_name: values}`` for a LAMMPS-style table file."""
    header: list[str] | None = None
    rows: list[list[float]] = []
    with open(path) as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                if not rows:
                    header = stripped.lstrip("#").split()
                continue
            rows.append([float(v) for v in stripped.split()])
    if not rows:
        raise ValueError(f"{path}: no data rows")
    data = np.array(rows)
    if header is None or len(header) != data.shape[1]:
        header = [f"col{i}" for i in range(data.shape[1])]
    return {_clean(name): data[:, i] for i, name in enumerate(header)}


def read_vector_blocks(path: str) -> np.ndarray:
    """Return the last block of a ``mode vector`` file as an array (rows x columns).

    Column 0 is the row index; the remaining columns are the vector values in
    the order they were listed in the fix.
    """
    blocks: list[list[list[float]]] = []
    remaining = 0
    with open(path) as fh:
        for line in fh:
            tokens = line.split()
            if not tokens or tokens[0].startswith("#"):
                continue
            if remaining == 0:
                if len(tokens) != 2:
                    raise ValueError(f"{path}: expected a 'timestep nrows' line, got {line!r}")
                remaining = int(tokens[1])
                blocks.append([])
                continue
            blocks[-1].append([float(t) for t in tokens])
            remaining -= 1
    if not blocks or not blocks[-1]:
        raise ValueError(f"{path}: no data blocks")
    return np.array(blocks[-1])


def read_log_thermo(path: str, run: int = -1) -> dict[str, np.ndarray]:
    """Return the thermo columns of one ``run`` from a LAMMPS log (default: the last)."""
    runs: list[tuple[list[str], list[list[float]]]] = []
    header: list[str] | None = None
    with open(path) as fh:
        for line in fh:
            tokens = line.split()
            if tokens and tokens[0] == "Step" and len(tokens) > 1:
                header = tokens
                runs.append((header, []))
                continue
            if header is None:
                continue
            if line.startswith("Loop time"):
                header = None
                continue
            if len(tokens) == len(header) and all(_is_number(t) for t in tokens):
                runs[-1][1].append([float(t) for t in tokens])
    runs = [r for r in runs if r[1]]
    if not runs:
        raise ValueError(f"{path}: no thermo output found")
    names, rows = runs[run]
    data = np.array(rows)
    return {name: data[:, i] for i, name in enumerate(names)}


def column(data: dict[str, np.ndarray], name: str) -> np.ndarray:
    """Look up a column by name, ignoring case (thermo headers are capitalised)."""
    for key, values in data.items():
        if key.lower() == name.lower():
            return values
    raise KeyError(f"column {name!r} not found; available: {', '.join(data)}")
