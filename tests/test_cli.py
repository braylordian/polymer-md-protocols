import json

import numpy as np

from polymd.cli import main


def test_build_command(tmp_path):
    out = tmp_path / "m.data"
    assert main(["build", "--chains", "3", "--length", "5", "-o", str(out)]) == 0
    assert "15 atoms" in out.read_text()


def test_tg_command(tmp_path):
    T = np.arange(0.2, 0.81, 0.05)
    v = 1.0 + 0.15 * (T - 0.45) + 0.4 * np.maximum(T - 0.45, 0)
    table = tmp_path / "cooling.dat"
    table.write_text("# T density volume pe\n" + "".join(f"{t} {1/x} 0 0\n" for t, x in zip(T, v)))
    js, png = tmp_path / "tg.json", tmp_path / "tg.png"
    main(["tg", str(table), "--json", str(js), "--plot", str(png)])
    assert abs(json.loads(js.read_text())["Tg"] - 0.45) < 0.01
    assert png.stat().st_size > 1000


def test_tensile_command(tmp_path):
    e = np.linspace(0, 0.2, 200)
    s = np.minimum(25 * e, 0.9)
    table = tmp_path / "ss.dat"
    table.write_text("# TimeStep v_strain v_stress\n" + "".join(f"{i} {a} {b}\n" for i, (a, b) in enumerate(zip(e, s))))
    js = tmp_path / "t.json"
    main(["tensile", str(table), "--json", str(js), "--plot", str(tmp_path / "t.png")])
    assert abs(json.loads(js.read_text())["modulus"] - 25) < 0.5


def test_diffusion_command(tmp_path):
    t = np.linspace(0, 100, 101)
    table = tmp_path / "msd.dat"
    table.write_text("# TimeStep v_time v_msd v_msd_com\n"
                     + "".join(f"{i} {x} {12*x} {0.6*x}\n" for i, x in enumerate(t)))
    js = tmp_path / "d.json"
    main(["diffusion", str(table), "--json", str(js), "--plot", str(tmp_path / "d.png")])
    assert abs(json.loads(js.read_text())["D"] - 0.1) < 1e-9


def test_command_is_recorded(tmp_path):
    e = np.linspace(0, 0.2, 200)
    table = tmp_path / "ss.dat"
    table.write_text("# TimeStep v_strain v_stress v_strain_y v_strain_z\n"
                     + "".join(f"{i} {a} {25 * a} {-0.4 * a} {-0.4 * a}\n" for i, a in enumerate(e)))
    js = tmp_path / "t.json"
    main(["tensile", str(table), "--modulus-strain", "0.03", "--json", str(js)])
    out = json.loads(js.read_text())
    assert out["command"] == f"polymd tensile {table} --modulus-strain 0.03 --json {js}"
    assert abs(out["poisson_ratio"] - 0.4) < 1e-6


def test_tm_command_real_units(tmp_path):
    T = np.arange(300, 481, 20.0)
    rho = 1.0 / (1.0 + 4e-4 * (T - 300) + 0.12 * (T > 410))
    table = tmp_path / "heating.dat"
    table.write_text("# T density volume enthalpy\n" + "".join(f"{t} {d} 0 0\n" for t, d in zip(T, rho)))
    js, png = tmp_path / "tm.json", tmp_path / "tm.png"
    main(["tm", str(table), "--units", "real", "--json", str(js), "--plot", str(png)])
    assert json.loads(js.read_text())["Tm"] == 410
    assert png.stat().st_size > 1000


def test_rdf_command_two_files(tmp_path):
    r = np.linspace(0.0125, 2.5, 200)
    paths = []
    for name, height in (("melt", 1.6), ("glass", 3.0)):
        g = np.where(r < 0.9, 0.0, 1 + height * np.exp(-((r - 1.1) / 0.08) ** 2)
                     - 0.45 * np.exp(-((r - 1.5) / 0.15) ** 2))
        rows = "".join(f"{i + 1} {a} {b} {i * 0.05}\n" for i, (a, b) in enumerate(zip(r, g)))
        p = tmp_path / f"{name}.dat"
        p.write_text(f"# Row c_gr[1] c_gr[2] c_gr[3]\n1000 {len(r)}\n" + rows)
        paths.append(str(p))
    js, png = tmp_path / "rdf.json", tmp_path / "rdf.png"
    main(["rdf", *paths, "--labels", "melt", "glass", "--json", str(js), "--plot", str(png)])
    out = json.loads(js.read_text())
    assert out["glass"]["g_peak"] > out["melt"]["g_peak"]
    assert png.stat().st_size > 1000


def test_plateau_command_strict_exit_code(tmp_path):
    log = tmp_path / "log.lammps"
    rows = "".join(f"{s} 1.0 {0.8 + 1e-6 * s}\n" for s in range(0, 20001, 1000))
    log.write_text("Step Temp Density\n" + rows + "Loop time of 1 on 1 procs\n")
    assert main(["plateau", str(log), "--window", "10000"]) == 0
    assert main(["plateau", str(log), "--window", "10000", "--strict"]) == 1
