"""End-to-end check: run every LAMMPS deck on a tiny system.

This only checks that the decks run and the outputs are well formed. The
numbers from a 100-bead system are not physically meaningful.
"""

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LMP = os.environ.get("LMP", "lmp")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(shutil.which(LMP) is None, reason="LAMMPS executable not found"),
]


def test_smoke_pipeline(tmp_path):
    env = dict(os.environ, OUT=str(tmp_path))
    subprocess.run(["bash", str(REPO / "run_pipeline.sh"), "smoke"], check=True, env=env)

    for name in ("melt.data", "glass.data", "cooling.dat", "stress_strain.dat", "msd.dat",
                 "rdf_melt.dat", "rdf_glass.dat", "plateau_melt.json", "plateau_glass.json",
                 "cooling.png", "tensile.png", "msd.png", "rdf.png"):
        assert (tmp_path / name).is_file(), name

    tg = json.loads((tmp_path / "tg.json").read_text())
    assert 0.2 <= tg["Tg"] <= 0.8 and tg["n_points"] == 7
    tensile = json.loads((tmp_path / "tensile.json").read_text())
    assert math.isfinite(tensile["modulus"])
    assert tensile["poisson_ratio"] is not None
    diffusion = json.loads((tmp_path / "diffusion.json").read_text())
    assert diffusion["D"] > 0
    rdf = json.loads((tmp_path / "rdf.json").read_text())
    assert set(rdf) >= {"melt (T = 1.0)", "glass (T = 0.2)"}

    for log in tmp_path.glob("*.log"):
        assert "ERROR" not in log.read_text(), log.name
