"""End-to-end check of the all-atom polyethylene example (build + both scans).

Runs Moltemplate and both LAMMPS decks with tiny run lengths. It only checks
that everything runs and the outputs are well formed; the numbers from such
short runs are not meaningful. Takes a few minutes.
"""

import json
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
    pytest.mark.skipif(shutil.which("moltemplate.sh") is None, reason="moltemplate not installed"),
]


def test_polyethylene_smoke(tmp_path):
    env = dict(os.environ, OUT=str(tmp_path))
    script = REPO / "examples" / "polyethylene" / "run_example.sh"
    subprocess.run(["bash", str(script), "smoke"], check=True, env=env)

    for name in ("amorphous.data", "crystal.data", "cooling.dat", "heating.dat",
                 "pe_glass.data", "pe_melted.data", "cooling.png", "heating.png"):
        assert (tmp_path / name).is_file(), name

    header = (tmp_path / "amorphous.data").read_text().splitlines()[:4]
    assert any("7248" in line and "atoms" in line for line in header)

    tg = json.loads((tmp_path / "tg.json").read_text())
    assert tg["n_points"] == 6 and tg["units"] == "real"
    tm = json.loads((tmp_path / "tm.json").read_text())
    assert tm["n_points"] == 3
    # The crystal seed should still be dense at the first heating stage.
    assert tm["start_density"] > 0.85

    for log in ("cool_tg.log", "heat_tm.log"):
        assert "ERROR" not in (tmp_path / log).read_text()
