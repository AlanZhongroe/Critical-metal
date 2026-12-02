#!/usr/bin/env python3
"""Scan Jcrit and plot time above threshold / initial halo dynamical time.

This is an exposure diagnostic, not a fitted physical critical radiation field.
No one-zone models are rerun. Each curve represents one FOGGIE halo environment.
"""

import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_starcube_uid2116_allstar_8000K import redshift_to_age_s, MYR_S
from plot_multi_halo_j21_metallicity_comparison import read_timing, time_weighted_mean


G_KPC_KMS2_MSUN = 4.30091e-6
KPC_PER_KMS_TO_MYR = 977.7922216807892


def time_above_threshold(time, intensity, thresholds, start, end):
    """Exact duration for piecewise-linear J(t), with constant edge values.

    A constant interval exactly equal to a threshold contributes zero: the
    definition is J > Jcrit. Isolated equality points have zero duration.
    """
    t = np.asarray(time, dtype=float)
    j = np.asarray(intensity, dtype=float)
    q = np.asarray(thresholds, dtype=float)
    if t.ndim != 1 or j.shape != t.shape or len(t) < 2:
        raise ValueError("Expected matching one-dimensional histories")
    if not np.isfinite(t).all() or not np.isfinite(j).all() or np.any(np.diff(t) <= 0):
        raise ValueError("History must be finite and strictly increasing in time")
    if end < start or not np.isfinite(q).all():
        raise ValueError("Invalid interval or thresholds")
    interior = t[(t > start) & (t < end)]
    knots = np.unique(np.r_[start, interior, end])
    values = np.interp(knots, t, j)
    duration = np.diff(knots)
    low = np.minimum(values[:-1], values[1:])
    high = np.maximum(values[:-1], values[1:])
    width = high - low
    varying = width > 0
    fractions = np.zeros((len(q), len(duration)))
    fractions[:, varying] = np.clip(
        (high[varying][None, :] - q[:, None]) / width[varying][None, :], 0, 1
    )
    fractions[:, ~varying] = high[~varying][None, :] > q[:, None]
    return fractions @ duration


def initial_halo_dynamical_time(track, start, cosmology, radius_convention):
    ages = redshift_to_age_s(track.z.to_numpy(float), *cosmology) / MYR_S
    order = np.argsort(ages)
    ages = ages[order]
    mass = track.mass_msun.to_numpy(float)[order]
    radius = track.virial_radius_kpc.to_numpy(float)[order]
    if radius_convention == "comoving":
        radius = radius / (1 + track.z.to_numpy(float)[order])
    if not ages[0] <= start <= ages[-1]:
        raise ValueError("Model start is outside the measured halo mass/radius history")
    if np.any(mass <= 0) or np.any(radius <= 0):
        raise ValueError("Nonpositive halo mass or radius")
    initial_mass = float(np.interp(start, ages, mass))
    initial_radius = float(np.interp(start, ages, radius))
    tdyn = np.sqrt(initial_radius**3 / (G_KPC_KMS2_MSUN * initial_mass)) * KPC_PER_KMS_TO_MYR
    return initial_mass, initial_radius, float(tdyn)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--star-id", type=int, default=334267086)
    parser.add_argument("--survey-dir", type=Path, required=True)
    parser.add_argument("--safe-cube-dir", type=Path, default=Path("/home/azhong/software_reproduce/yt_p2p/star_cubes_safe_save"))
    parser.add_argument("--safe-pc1-root", type=Path, default=Path("/cephfs/azhong/p2p_reproduce/safe_save_default_pc1_8000K_allstars_20260823_155611"))
    parser.add_argument("--safe-pc2-root", type=Path, default=Path("/cephfs/azhong/p2p_reproduce/safe_save_H2_pc2_matched_8000K_allstars_20260823_160421"))
    parser.add_argument("--j21-field", choices=("J21_FOGGIE_local", "J21_total"), default="J21_FOGGIE_local")
    parser.add_argument("--radius-convention", choices=("comoving", "physical"), required=True,
                        help="Convention for catalogue virial_radius_kpc, already without h")
    parser.add_argument("--jcrit-min", type=float, default=0.01)
    parser.add_argument("--jcrit-max", type=float)
    parser.add_argument("--threshold-count", type=int, default=600)
    parser.add_argument("--comparison-jcrit", type=float, default=10.0,
                        help="One common threshold for every halo in the metallicity panel")
    parser.add_argument("--comparison-xscale", choices=("linear", "log"), default="linear")
    parser.add_argument("--lower-panel", choices=("threshold-scan", "integrated-j21"),
                        default="threshold-scan")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.jcrit_min <= 0 or args.threshold_count < 2:
        parser.error("Need positive Jcrit minimum and at least two thresholds")
    if not np.isfinite(args.comparison_jcrit) or args.comparison_jcrit <= 0:
        parser.error("Comparison Jcrit must be finite and positive")
    manifest = pd.read_csv(args.result_root / "selected_logspaced_j21_metallicity_halos.csv").sort_values("selected_order")
    timing = read_timing(args.star_id, args.safe_pc1_root, args.safe_pc2_root, args.safe_cube_dir)
    start = timing["model_start_cosmic_Myr"]
    end = timing["endpoint_8000K_cosmic_Myr"]
    cube_end = timing["cube_end_cosmic_Myr"]
    with h5py.File(args.safe_cube_dir / f"star_{args.star_id}_radius.h5") as handle:
        cosmology = [float(handle.attrs[key]) for key in ("omega_matter", "omega_lambda", "hubble_constant")]
    histories = {}
    for uid in manifest.start_uid:
        path = (args.result_root / f"halo_uid{uid}/cubes/fixed_initial_shielded/star_{args.star_id}"
                / f"star_{args.star_id}_uid{uid}_history.csv")
        histories[uid] = pd.read_csv(path).sort_values("cosmic_time_Myr")
    qmax = args.jcrit_max or max(float(h[args.j21_field].max()) for h in histories.values()) * 1.1
    if qmax <= args.jcrit_min:
        parser.error("Jcrit maximum must exceed minimum")
    thresholds = np.unique(np.r_[np.geomspace(args.jcrit_min, qmax, args.threshold_count),
                                [q for q in (1, 10, 100) if args.jcrit_min <= q <= qmax]])
    comparison = pd.read_csv(args.result_root / "comparison_plots/j21_metallicity_comparison.csv")
    outcomes = comparison[comparison.star_id == args.star_id]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    ax_history, ax_outcome, ax_exposure, ax_dyn = axes.flat
    solo, solo_ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    summary, tables = [], []
    palette = plt.get_cmap("tab10").colors
    for index, row in enumerate(manifest.itertuples()):
        uid, color = row.start_uid, palette[index % 10]
        history = histories[uid]
        t, j = history.cosmic_time_Myr.to_numpy(float), history[args.j21_field].to_numpy(float)
        if t[0] > start or t[-1] < min(cube_end, end) - 0.001:
            raise ValueError(f"Radiation coverage missing for halo {uid}")
        track = pd.read_csv(args.survey_dir / "halo_histories" / f"halo_start_uid{uid}_j21_history.csv")
        mass, radius, tdyn = initial_halo_dynamical_time(track, start, cosmology, args.radius_convention)
        split = float(np.clip(cube_end, start, end))
        measured = time_above_threshold(t, j, thresholds, start, split)
        held = time_above_threshold(t, j, thresholds, split, end)
        total = measured + held
        np.testing.assert_allclose(total, time_above_threshold(t, j, thresholds, start, end), atol=1e-9)
        assert np.all(np.diff(total) <= 1e-9) and total.max() <= end - start + 1e-9
        tables.append(pd.DataFrame(dict(halo_uid=uid, star_id=args.star_id, Jcrit=thresholds,
            t_above_Myr=total, t_above_cube_Myr=measured, t_above_held_Myr=held,
            tdyn_initial_Myr=tdyn, t_above_over_tdyn=total/tdyn)))
        outcome = outcomes[outcomes.halo_uid == uid].iloc[0]
        fixed_time = float(time_above_threshold(t, j, [args.comparison_jcrit], start, end)[0])
        integral_cube = time_weighted_mean(t, j, start, split) * (split - start) if split > start else 0.0
        integral_held = time_weighted_mean(t, j, split, end) * (end - split) if end > split else 0.0
        integral_total = integral_cube + integral_held
        np.testing.assert_allclose(integral_total, time_weighted_mean(t, j, start, end) * (end - start))
        summary.append(dict(halo_uid=uid, star_id=args.star_id, mass_at_model_start_msun=mass,
                            radius_at_model_start_physical_kpc=radius, tdyn_initial_Myr=tdyn,
                            comparison_Jcrit=args.comparison_jcrit,
                            comparison_t_above_Myr=fixed_time,
                            comparison_t_above_over_tdyn=fixed_time / tdyn,
                            integrated_J21_Myr=integral_total,
                            integrated_J21_cube_Myr=integral_cube,
                            integrated_J21_held_Myr=integral_held,
                            outcome=outcome.outcome, critical_lZ=outcome.critical_lZ))
        knots = np.unique(np.r_[start, t[(t > start) & (t < split)], split])
        ax_history.plot(knots, np.interp(knots, t, j), color=color, label=f"UID {uid}")
        if end > split:
            ax_history.plot([split, end], [np.interp(split, t, j)]*2, color=color, ls="--")
        for axis in (ax_exposure, solo_ax):
            axis.plot(total / tdyn, thresholds, color=color, lw=1.6, label=f"UID {uid}")
        ax_dyn.barh(index, tdyn, color=color)
    frame = pd.concat(tables, ignore_index=True)
    summary = pd.DataFrame(summary)
    baseline = outcomes[outcomes.case == "Original safe-save"].iloc[0]
    # Safe-save has zero added local FOGGIE radiation. Its gas rates need not be zero.
    display_rows = []
    if args.j21_field == "J21_FOGGIE_local":
        display_rows.append(("Safe-save", baseline.outcome, baseline.critical_lZ, "black", 0.0))
    display_rows += [(f"UID {r.halo_uid}", r.outcome, r.critical_lZ, palette[i % 10],
                      r.comparison_t_above_over_tdyn)
                     for i, r in enumerate(summary.itertuples())]
    for i, (name, label, lz, color, x) in enumerate(display_rows):
        if args.comparison_xscale == "log" and x <= 0:
            continue
        y = -6.3 if label == "primordial" else lz
        if label == "no collapse":
            y = -2.9
        if np.isfinite(y):
            marker = "x" if label == "no collapse" else "v" if label == "<= -6.00" else "o"
            size = 55
            if name == "Safe-save":
                ax_outcome.scatter(x, y, facecolors="none", edgecolors=color, marker="s",
                                   s=130, linewidths=1.3, label=name)
            else:
                if label == "primordial":
                    marker = "o" if i % 2 else "+"
                    size = 75 if i % 2 else 125
                ax_outcome.scatter(x, y, color=color, marker=marker, s=size, label=name)
    ax_outcome.set_yticks([-6.3, -6, -5, -4, -3], ["Z=0", "-6", "-5", "-4", "-3"])
    ax_outcome.set_ylim(-6.5, -2.8)
    xmax = max(row[-1] for row in display_rows)
    if args.comparison_xscale == "log":
        positive = [row[-1] for row in display_rows if row[-1] > 0]
        if not positive:
            raise ValueError("No positive exposure values for logarithmic comparison")
        ax_outcome.set_xscale("log")
        ax_outcome.set_xlim(min(positive) / 1.8, max(positive) * 1.8)
        zero_rows = [row for row in display_rows if row[-1] <= 0]
        if zero_rows:
            zero_note = "Zero exposure (not on log axis):\n" + "\n".join(
                f"{row[0]}: {'Z=0' if row[1] == 'primordial' else row[1]}"
                for row in zero_rows
            )
            ax_outcome.text(0.03, 0.05, zero_note, transform=ax_outcome.transAxes,
                            fontsize=8, va="bottom")
    else:
        ax_outcome.set_xlim(-0.03 * max(xmax, 1), 1.08 * max(xmax, 1))
    ax_outcome.set_xlabel(r"$t(J_{21}>J_{\rm crit})/t_{\rm dyn,initial}$")
    ax_outcome.set_ylabel(r"Critical $\log_{10}(Z/Z_\odot)$")
    ax_outcome.set_title(f"b. Metallicity versus exposure: common Jcrit = {args.comparison_jcrit:g}")
    ax_outcome.legend(ncol=3, fontsize=7, frameon=False, loc="upper left")
    ax_history.set(yscale="log", xlabel="Cosmic time [Myr]", ylabel=args.j21_field,
                   title="a. Incident radiation; dashed segment is held final value")
    ax_history.axvline(cube_end, color="0.4", ls=":")
    ax_history.legend(ncol=2, fontsize=8, frameon=False)
    for axis in (ax_exposure, solo_ax):
        axis.set(yscale="log", xlabel=r"$t(J_{21}>J_{\rm crit}) / t_{\rm dyn,initial}$",
                 ylabel=r"Trial threshold $J_{\rm crit}$", xlim=(0, None),
                 ylim=(thresholds.min(), thresholds.max()))
        axis.grid(alpha=0.2, which="both")
    ax_exposure.set_title("c. Time above each radiation threshold")
    for axis in (ax_exposure, solo_ax):
        axis.axhline(args.comparison_jcrit, color="black", ls=":", lw=1,
                     label=f"Common Jcrit = {args.comparison_jcrit:g}")
    ax_dyn.set_yticks(range(len(summary)), [f"UID {u}" for u in summary.halo_uid])
    ax_dyn.invert_yaxis()
    ax_dyn.set_xlabel("Initial halo dynamical time [Myr]")
    ax_dyn.set_title(r"d. Fixed normalization: $t_{\rm dyn}=\sqrt{R_{\rm vir}^3/(GM)}$")
    for axis in (ax_history, ax_outcome, ax_dyn):
        axis.grid(alpha=0.2)
    fig.suptitle(f"Star {args.star_id}: threshold exposure over {start:.2f}-{end:.2f} Myr", fontsize=14)
    solo_ax.set_title(f"Star {args.star_id}: incident-J21 threshold exposure")
    solo_ax.legend(ncol=2, fontsize=8, frameon=False)
    if args.lower_panel == "integrated-j21":
        for axis in (ax_exposure, solo_ax):
            axis.clear()
            for index, row in enumerate(summary.itertuples()):
                y = -6.3 if row.outcome == "primordial" else row.critical_lZ
                if row.outcome == "no collapse":
                    y = -2.9
                marker = "x" if row.outcome == "no collapse" else "v" if row.outcome == "<= -6.00" else "o"
                axis.scatter(row.integrated_J21_Myr, y, color=palette[index % 10],
                             s=55, marker=marker, label=f"UID {row.halo_uid}")
            axis.set_xscale(args.comparison_xscale)
            axis.set_xlabel(r"Integrated incident radiation $\int J_{21}(t)\,dt$ [$J_{21}$ Myr]")
            axis.set_ylabel(r"Critical $\log_{10}(Z/Z_\odot)$")
            axis.set_yticks([-6.3, -6, -5, -4, -3], ["Z=0", "-6", "-5", "-4", "-3"])
            axis.set_ylim(-6.5, -2.8)
            if args.j21_field == "J21_FOGGIE_local":
                label = "Z=0" if baseline.outcome == "primordial" else str(baseline.outcome)
                if args.comparison_xscale == "log":
                    axis.text(0.03, 0.15, f"Safe-save: integral = 0, {label}\n(not on log axis)",
                              transform=axis.transAxes, fontsize=8)
                else:
                    y = -6.3 if baseline.outcome == "primordial" else baseline.critical_lZ
                    axis.scatter(0, y, marker="s", facecolors="none", edgecolors="black", s=90, label="Safe-save")
            axis.legend(ncol=3, fontsize=7, frameon=False, loc="upper left")
            axis.grid(alpha=0.2)
        ax_exposure.set_title("c. Metallicity versus integrated J21")
        solo_ax.set_title(f"Star {args.star_id}: metallicity versus integrated J21")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(args.output_dir / f"jcrit_exposure_comparison.{suffix}", dpi=220)
        solo_name = "metallicity_vs_integrated_j21" if args.lower_panel == "integrated-j21" else "jcrit_exposure_only"
        solo.savefig(args.output_dir / f"{solo_name}.{suffix}", dpi=220)
    plt.close(fig)
    plt.close(solo)
    frame.to_csv(args.output_dir / "jcrit_exposure.csv", index=False)
    summary.to_csv(args.output_dir / "halo_dynamical_times.csv", index=False)
    summary[["halo_uid", "star_id", "integrated_J21_Myr", "integrated_J21_cube_Myr",
             "integrated_J21_held_Myr", "outcome", "critical_lZ"]].to_csv(
                 args.output_dir / "metallicity_vs_integrated_j21.csv", index=False)
    summary[["halo_uid", "star_id", "comparison_Jcrit", "comparison_t_above_Myr",
             "tdyn_initial_Myr", "comparison_t_above_over_tdyn", "outcome", "critical_lZ"]].to_csv(
                 args.output_dir / "metallicity_vs_exposure.csv", index=False)
    pd.DataFrame([timing]).to_csv(args.output_dir / "model_timing.csv", index=False)
    metadata = dict(arguments={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                    timing=timing, cosmology=cosmology,
                    definition="Jcrit is a trial threshold; exposure is total time strictly above it",
                    interpolation="piecewise-linear cosmic time; hold final cube value",
                    radiation="incident J21; no radius-dependent shielding applied to this diagnostic",
                    normalization="sqrt(Rphys^3/GM) at model start; fixed separately for each halo")
    (args.output_dir / "parameters.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(summary.to_string(index=False))
    print(f"Window {start:.6f}-{end:.6f} Myr; cube ends {cube_end:.6f} Myr")
    print(f"Saved {args.output_dir}")


if __name__ == "__main__":
    main()
