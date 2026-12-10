"""Command-line entry point: ``polymd <command> ...``.

Commands
--------
build      write a random-walk melt as a LAMMPS data file
tg         Tg from a cooling-scan table (T, density)
tm         Tm from a heating-scan table (T, density)
tensile    modulus, yield, toughness, Poisson's ratio from a stress-strain table
diffusion  D from an MSD table
rdf        first-shell structure from one or more g(r) files
plateau    check that a thermo column (e.g. Density) has stopped drifting

Each analysis prints a JSON summary that includes the exact command used, so
every number can be reproduced. Use --json to save it and --plot for a figure.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys

import numpy as np

from . import build, diffusion, io, mechanics, plateau, rdf, tg, tm

# Plot styling: one data hue per series, a gray fit line, recessive grid.
SERIES = ["#257de0", "#f47230"]
DATA = SERIES[0]
FIT = "#666666"
TEXT = "#191919"
GRID = "#e6e6e6"

UNITS = {
    "lj": {"T": "Temperature (LJ units)", "v": "Specific volume (σ³ per bead)", "fmt": "{:.3f}"},
    "real": {"T": "Temperature (K)", "v": "Specific volume (cm³/g)", "fmt": "{:.0f} K"},
}


def _axes(title: str, xlabel: str, ylabel: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXT, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors="#444444", labelsize=8)
    return fig, ax


def _note(ax, text: str, x: float, y: float, ha: str = "left", va: str = "top") -> None:
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, color=TEXT, fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=GRID))


def _emit(summary: dict, args) -> None:
    summary = {**summary, "command": args.command_line}
    text = json.dumps(summary, indent=2)
    print(text)
    if getattr(args, "json", None):
        with open(args.json, "w") as fh:
            fh.write(text + "\n")


def _round(x, nd):
    return None if x is None else round(x, nd)


def cmd_build(args) -> None:
    melt = build.build_melt(args.chains, args.length, args.density, seed=args.seed)
    build.write_lammps_data(melt, args.output)
    print(f"wrote {args.output}: {melt.n_atoms} beads, box {melt.box_length:.3f}")


def cmd_tg(args) -> None:
    d = io.read_table(args.table)
    temp, vol = d["T"], 1.0 / d["density"]
    fit = tg.fit_tg(temp, vol)
    _emit({"Tg": round(fit.tg, 4), "alpha_glass": round(fit.alpha_glass, 6),
           "alpha_melt": round(fit.alpha_melt, 6), "rms_residual": fit.rms_residual,
           "n_points": int(len(temp)), "units": args.units}, args)
    if args.plot:
        u = UNITS[args.units]
        fig, ax = _axes("Specific volume on cooling", u["T"], u["v"])
        grid = np.linspace(temp.min(), temp.max(), 200)
        ax.plot(grid, fit.predict(grid), color=FIT, linewidth=1.2, linestyle="--", zorder=2)
        ax.plot(temp, vol, "o", color=DATA, markersize=5, markeredgecolor="white",
                markeredgewidth=1.0, zorder=3)
        ax.axvline(fit.tg, color=FIT, linewidth=0.8, linestyle=":")
        _note(ax, "Tg ≈ " + u["fmt"].format(fit.tg), 0.04, 0.96)
        fig.tight_layout()
        fig.savefig(args.plot)


def cmd_tm(args) -> None:
    d = io.read_table(args.table)
    temp, vol = d["T"], 1.0 / d["density"]
    fit = tm.fit_tm(temp, vol)
    _emit({"Tm": round(fit.tm, 4), "step_from": fit.t_below, "step_to": fit.t_above,
           "relative_volume_jump": round(fit.relative_jump, 5), "contrast": round(fit.contrast, 2),
           "start_density": float(d["density"][np.argmin(temp)]), "n_points": int(len(temp)),
           "units": args.units}, args)
    if args.plot:
        u = UNITS[args.units]
        fig, ax = _axes("Specific volume on heating", u["T"], u["v"])
        order = np.argsort(temp)
        ax.plot(temp[order], vol[order], color=DATA, linewidth=1.2, zorder=2)
        ax.plot(temp, vol, "o", color=DATA, markersize=5, markeredgecolor="white",
                markeredgewidth=1.0, zorder=3)
        ax.axvline(fit.tm, color=FIT, linewidth=0.8, linestyle=":")
        _note(ax, "Tm ≈ " + u["fmt"].format(fit.tm), 0.04, 0.96)
        fig.tight_layout()
        fig.savefig(args.plot)


def cmd_tensile(args) -> None:
    d = io.read_table(args.table)
    strain, stress = d["strain"], d["stress"]
    lateral = [d[k] for k in ("strain_y", "strain_z") if k in d] or None
    res = mechanics.analyze_tensile(strain, stress, lateral=lateral,
                                    modulus_max_strain=args.modulus_strain,
                                    smooth_window=args.smooth, break_fraction=args.break_fraction)
    _emit({"modulus": round(res.modulus, 3), "yield_stress": round(res.yield_stress, 4),
           "yield_strain": round(res.yield_strain, 4), "flow_stress": round(res.flow_stress, 4),
           "toughness": round(res.toughness, 4),
           "elongation_at_break": _round(res.elongation_at_break, 4),
           "poisson_ratio": _round(res.poisson_ratio, 3)}, args)
    if args.plot:
        stress_label = {"lj": "Stress (LJ units)", "real": "Stress (atm)"}[args.units]
        fig, ax = _axes("Uniaxial tension", "Engineering strain", stress_label)
        ax.plot(strain, stress, color=DATA, linewidth=0.8, alpha=0.3)
        ax.plot(strain, mechanics.moving_average(stress, args.smooth), color=DATA, linewidth=1.8)
        _, intercept = mechanics.modulus_fit(strain, stress, args.modulus_strain)
        e = np.linspace(0, 1.5 * args.modulus_strain, 20)
        ax.plot(e, intercept + res.modulus * e, color=FIT, linestyle="--", linewidth=1.4)
        ax.plot([res.yield_strain], [res.yield_stress], "o", color=DATA, markersize=8,
                markeredgecolor="white", markeredgewidth=2.0, zorder=4)
        lines = [f"E ≈ {res.modulus:.1f}  (fit to strain ≤ {args.modulus_strain:g})",
                 f"yield ≈ {res.yield_stress:.2f} at strain {res.yield_strain:.3f}"]
        if res.poisson_ratio is not None:
            lines.append(f"Poisson's ratio ≈ {res.poisson_ratio:.2f}")
        _note(ax, "\n".join(lines), 0.98, 0.04, ha="right", va="bottom")
        ax.set_ylim(bottom=min(0.0, float(stress.min())))
        fig.tight_layout()
        fig.savefig(args.plot)


def cmd_diffusion(args) -> None:
    d = io.read_table(args.table)
    t = d["time"]
    col = args.column
    fit = diffusion.fit_diffusion(t, d[col], fit_fraction=args.fit_fraction)
    _emit({"column": col, "D": fit.D, "alpha": round(fit.alpha, 3), "fit_from_time": fit.t_start}, args)
    if args.plot:
        title = "MSD of chain centers of mass" if col == "msd_com" else "MSD of beads"
        fig, ax = _axes(title, "Time (LJ units)", "MSD (σ²)")
        positive = (t > 0) & (d[col] > 0)
        ax.loglog(t[positive], d[col][positive], color=DATA, linewidth=1.5)
        tw = t[t >= fit.t_start]
        ax.loglog(tw, 6 * fit.D * tw + fit.intercept, color=FIT, linestyle="--", linewidth=1.2)
        _note(ax, f"D ≈ {fit.D:.2e}\nlog-log slope over fit window: {fit.alpha:.2f}", 0.04, 0.96)
        fig.tight_layout()
        fig.savefig(args.plot)


def cmd_rdf(args) -> None:
    labels = args.labels or [f"run {i + 1}" for i in range(len(args.files))]
    if len(labels) != len(args.files):
        raise SystemExit("give one --labels entry per file")
    results, curves = {}, []
    for path, label in zip(args.files, labels):
        block = io.read_vector_blocks(path)
        r, g = block[:, 1], block[:, 2]
        coord = block[:, 3] if block.shape[1] > 3 else None
        peaks = rdf.analyze_rdf(r, g, coord)
        results[label] = {"r_peak": round(peaks.r_peak, 4), "g_peak": round(peaks.g_peak, 3),
                          "r_min": _round(peaks.r_min, 4), "coordination": _round(peaks.coordination, 2)}
        curves.append((label, r, g))
    _emit(results, args)
    if args.plot:
        fig, ax = _axes("Radial distribution function", "r (σ)", "g(r)")
        for k, (label, r, g) in enumerate(curves):
            ax.plot(r, g, color=SERIES[k % len(SERIES)], linewidth=1.8, label=label)
        if len(curves) > 1:
            ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
        ax.axhline(1.0, color=FIT, linewidth=0.8, linestyle=":")
        fig.tight_layout()
        fig.savefig(args.plot)


def cmd_plateau(args) -> int:
    d = io.read_log_thermo(args.log, run=args.run)
    chk = plateau.check_plateau(io.column(d, "Step"), io.column(d, args.column),
                                window=args.window, tolerance=args.tolerance)
    _emit({"column": args.column, "window_steps": chk.window, "covered_steps": chk.covered,
           "mean": chk.mean, "relative_drift": chk.relative_drift, "tolerance": chk.tolerance,
           "passed": chk.passed, "note": chk.note}, args)
    return 1 if (args.strict and not chk.passed) else 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(prog="polymd", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="write a random-walk melt as a LAMMPS data file")
    b.add_argument("--chains", type=int, default=100)
    b.add_argument("--length", type=int, default=20)
    b.add_argument("--density", type=float, default=0.85)
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("-o", "--output", default="melt_init.data")
    b.set_defaults(func=cmd_build)

    def analysis(name, func, helptext, positional="table"):
        s = sub.add_parser(name, help=helptext)
        if positional:
            s.add_argument(positional)
        s.add_argument("--json", help="also save the JSON summary here")
        s.set_defaults(func=func)
        return s

    for name, func, helptext in (("tg", cmd_tg, "Tg from a cooling-scan table"),
                                 ("tm", cmd_tm, "Tm from a heating-scan table")):
        s = analysis(name, func, helptext)
        s.add_argument("--plot")
        s.add_argument("--units", choices=sorted(UNITS), default="lj", help="axis labels only")

    s = analysis("tensile", cmd_tensile, "mechanical properties from a stress-strain table")
    s.add_argument("--plot")
    s.add_argument("--modulus-strain", type=float, default=0.02, help="fit the modulus up to this strain")
    s.add_argument("--smooth", type=int, default=21, help="moving-average window (points) for the yield peak")
    s.add_argument("--break-fraction", type=float, default=0.5,
                   help="break = stress falls below this fraction of the peak")
    s.add_argument("--units", choices=sorted(UNITS), default="lj", help="axis labels only")

    s = analysis("diffusion", cmd_diffusion, "diffusion coefficient from an MSD table")
    s.add_argument("--plot")
    s.add_argument("--column", default="msd_com", help="msd (beads) or msd_com (chain centers)")
    s.add_argument("--fit-fraction", type=float, default=0.5)

    s = analysis("rdf", cmd_rdf, "first-shell structure from g(r) files", positional=None)
    s.add_argument("files", nargs="+")
    s.add_argument("--labels", nargs="+")
    s.add_argument("--plot")

    s = analysis("plateau", cmd_plateau, "check a thermo column has stopped drifting", positional="log")
    s.add_argument("--column", default="Density")
    s.add_argument("--window", type=float, required=True, help="number of final timesteps to test")
    s.add_argument("--tolerance", type=float, default=0.005, help="allowed relative drift (0.005 = 0.5%%)")
    s.add_argument("--run", type=int, default=-1, help="which run in the log (0 = first, -1 = last)")
    s.add_argument("--strict", action="store_true", help="exit with status 1 if the check fails")

    args = p.parse_args(argv)
    args.command_line = "polymd " + " ".join(shlex.quote(a) for a in argv)
    rc = args.func(args)
    return rc or 0


if __name__ == "__main__":
    sys.exit(main())
