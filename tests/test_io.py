import numpy as np
import pytest

from polymd.io import read_table


def test_fix_ave_time_format(tmp_path):
    p = tmp_path / "ss.dat"
    p.write_text(
        "# Time-averaged data for fix avg\n"
        "# TimeStep v_strain v_stress\n"
        "100 0.001 0.02\n"
        "200 0.002 0.04\n"
    )
    d = read_table(str(p))
    assert set(d) == {"TimeStep", "strain", "stress"}
    np.testing.assert_allclose(d["stress"], [0.02, 0.04])


def test_print_format_and_compute_columns(tmp_path):
    p = tmp_path / "t.dat"
    p.write_text("# T density c_msd[4]\n0.8 0.9 1.0\n\n0.7 0.95 2.0\n")
    d = read_table(str(p))
    assert list(d) == ["T", "density", "msd"]
    assert len(d["T"]) == 2


def test_missing_header_gets_generic_names(tmp_path):
    p = tmp_path / "n.dat"
    p.write_text("1 2\n3 4\n")
    assert list(read_table(str(p))) == ["col0", "col1"]


def test_empty_file_raises(tmp_path):
    p = tmp_path / "e.dat"
    p.write_text("# only a header\n")
    with pytest.raises(ValueError):
        read_table(str(p))


def test_vector_blocks_returns_last_block(tmp_path):
    from polymd.io import read_vector_blocks

    p = tmp_path / "rdf.dat"
    p.write_text(
        "# Time-averaged data for fix avg\n"
        "# TimeStep Number-of-rows\n"
        "# Row c_gr[1] c_gr[2] c_gr[3]\n"
        "100 2\n1 0.5 0.0 0.0\n2 1.0 2.0 1.5\n"
        "200 2\n1 0.5 0.1 0.0\n2 1.0 2.5 1.7\n"
    )
    block = read_vector_blocks(str(p))
    assert block.shape == (2, 4)
    np.testing.assert_allclose(block[:, 2], [0.1, 2.5])


def test_log_thermo_picks_requested_run(tmp_path):
    from polymd.io import column, read_log_thermo

    p = tmp_path / "log.lammps"
    p.write_text(
        "LAMMPS (22 Jul 2025)\n"
        "   Step          Temp          Density   \n"
        "         0   1.0   0.80\n"
        "      1000   1.0   0.82\n"
        "Loop time of 1.0 on 1 procs for 1000 steps with 10 atoms\n"
        "WARNING: something harmless\n"
        "   Step          Temp          Density   \n"
        "         0   0.2   1.00\n"
        "WARNING: interleaved warning line\n"
        "       500   0.2   1.01\n"
        "Loop time of 1.0 on 1 procs for 500 steps with 10 atoms\n"
    )
    last = read_log_thermo(str(p))
    np.testing.assert_allclose(column(last, "density"), [1.00, 1.01])
    first = read_log_thermo(str(p), run=0)
    np.testing.assert_allclose(column(first, "Step"), [0, 1000])
    with pytest.raises(KeyError):
        column(first, "PotEng")
