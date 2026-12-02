#!/usr/bin/env python3
"""Compare selected halo J21 histories with one-zone metallicity outcomes."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import yaml


DEFAULT_STARS = [
    334267081,
    334267082,
    334267086,
    334267090,
    334267093,
    334267099,
    334267102,
]
DEFAULT_HALOS = [4549, 15563, 30384]
SECONDS_PER_MYR = 3.15576e13


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--safe-pc1-root", type=Path, required=True)
    parser.add_argument("--safe-pc2-root", type=Path, required=True)
    parser.add_argument("--safe-cube-dir", type=Path, required=True)
    parser.add_argument("--halo-uids", type=int, nargs="+", default=DEFAULT_HALOS)
    parser.add_argument("--star-ids", type=int, nargs="+", default=DEFAULT_STARS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threshold-style", choices=("scatter", "halo-lines"),
                        default="halo-lines")
    return parser.parse_args()


def read_primordial_ratio(path: Path) -> float:
    with h5py.File(path) as handle:
        data = handle["data"]
        gas_mass = np.asarray(data["gas_mass"], dtype=float)
        be_mass = data["bonnor_ebert_mass"]
        best = 0.0
        for start in range(0, be_mass.shape[0], 4096):
            values = np.asarray(be_mass[start : start + 4096], dtype=float)
            ratio = gas_mass / values if gas_mass.shape == values.shape else gas_mass[None, :] / values
            best = max(best, float(np.nanmax(ratio)))
    return best


def read_outcome(model_dir: Path) -> tuple[str, float]:
    primordial = read_primordial_ratio(model_dir / "model_lZ_-inf.h5")
    if primordial >= 1.0:
        return "primordial", math.nan
    summary = pd.read_csv(model_dir / "collapse_summary.csv").iloc[0]
    threshold = float(summary["first_collapse_lZ"])
    if not np.isfinite(threshold):
        return "no collapse", math.nan
    if np.isclose(threshold, -6.0):
        return "<= -6.00", threshold
    return f"{threshold:.2f}", threshold


def read_timing(
    star_id: int, safe_pc1_root: Path, safe_pc2_root: Path, safe_cube_dir: Path
) -> dict[str, float | int]:
    model_path = safe_pc2_root / f"star_{star_id}" / "model_lZ_-inf.h5"
    with h5py.File(model_path) as handle:
        start_myr = float(handle.attrs["absolute_start_time"])

    cube_path = safe_cube_dir / f"star_{star_id}_radius.h5"
    with h5py.File(cube_path) as handle:
        time_units = float(handle.attrs["#TimeUnits"])
        cube_time = np.asarray(handle["data/time"], dtype=float)
        cube_start_myr = float(cube_time.min() * time_units / SECONDS_PER_MYR)
        cube_end_myr = float(cube_time.max() * time_units / SECONDS_PER_MYR)

    endpoint_path = safe_pc1_root / f"star_{star_id}" / "models_8000K.yaml"
    with endpoint_path.open(encoding="utf-8") as stream:
        endpoints = yaml.safe_load(stream)
    duration_code = float(endpoints[star_id]["final_time"])
    duration_myr = duration_code * time_units / SECONDS_PER_MYR
    return {
        "star_id": star_id,
        "model_start_cosmic_Myr": start_myr,
        "cube_start_cosmic_Myr": cube_start_myr,
        "cube_end_cosmic_Myr": cube_end_myr,
        "time_to_8000K_Myr": duration_myr,
        "endpoint_8000K_cosmic_Myr": start_myr + duration_myr,
        "held_after_cube_Myr": max(start_myr + duration_myr - cube_end_myr, 0.0),
    }


def time_weighted_mean(time: np.ndarray, values: np.ndarray, start: float, end: float) -> float:
    if end <= start:
        return math.nan
    interior = time[(time > start) & (time < end)]
    sample_time = np.concatenate(([start], interior, [end]))
    sample_values = np.interp(sample_time, time, values, left=values[0], right=values[-1])
    return float(np.trapezoid(sample_values, sample_time) / (end - start))


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    palette = plt.get_cmap("tab10").colors
    colors = {
        uid: palette[index % len(palette)]
        for index, uid in enumerate(args.halo_uids)
    }
    timing = pd.DataFrame(
        [read_timing(sid, args.safe_pc1_root, args.safe_pc2_root, args.safe_cube_dir) for sid in args.star_ids]
    )
    cube_end = float(timing["cube_end_cosmic_Myr"].median())
    max_endpoint = float(timing["endpoint_8000K_cosmic_Myr"].max())

    histories: dict[int, pd.DataFrame] = {}
    for uid in args.halo_uids:
        history_path = (
            args.result_root
            / f"halo_uid{uid}/cubes/fixed_initial_shielded"
            / f"star_{args.star_ids[0]}"
            / f"star_{args.star_ids[0]}_uid{uid}_history.csv"
        )
        frame = pd.read_csv(history_path).sort_values("cosmic_time_Myr")
        histories[uid] = frame

    rows: list[dict[str, object]] = []
    for sid in args.star_ids:
        star_timing = timing.loc[timing.star_id == sid].iloc[0]
        start = float(star_timing.model_start_cosmic_Myr)
        endpoint = float(star_timing.endpoint_8000K_cosmic_Myr)

        baseline_dir = args.safe_pc2_root / f"star_{sid}"
        baseline_label, baseline_lz = read_outcome(baseline_dir)
        rows.append(
            {
                "case": "Original safe-save",
                "halo_uid": np.nan,
                "star_id": sid,
                "outcome": baseline_label,
                "critical_lZ": baseline_lz,
                "mean_local_J21_model_interval": np.nan,
            }
        )

        for uid in args.halo_uids:
            model_dir = args.result_root / f"halo_uid{uid}/models_pc2/star_{sid}"
            outcome, threshold = read_outcome(model_dir)
            history = histories[uid]
            mean_j21 = time_weighted_mean(
                history.cosmic_time_Myr.to_numpy(float),
                history.J21_FOGGIE_local.to_numpy(float),
                start,
                endpoint,
            )
            rows.append(
                {
                    "case": f"FOGGIE UID {uid}",
                    "halo_uid": uid,
                    "star_id": sid,
                    "outcome": outcome,
                    "critical_lZ": threshold,
                    "mean_local_J21_model_interval": mean_j21,
                }
            )

    comparison = pd.DataFrame(rows)
    comparison.to_csv(args.output_dir / "j21_metallicity_comparison.csv", index=False)
    timing.to_csv(args.output_dir / "model_8000K_timing.csv", index=False)

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "axes.labelsize": 10})
    fig = plt.figure(figsize=(14.0, 10.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05])
    ax_history = fig.add_subplot(grid[0, 0])
    ax_heat = fig.add_subplot(grid[0, 1])
    ax_scatter = fig.add_subplot(grid[1, 0])
    ax_time = fig.add_subplot(grid[1, 1])

    # Radiation placed in the star cubes. Beyond the common cube endpoint, the
    # one-zone interpolator retains the final external state.
    earliest_start = float(timing.model_start_cosmic_Myr.min())
    for uid in args.halo_uids:
        history = histories[uid]
        x = history.cosmic_time_Myr.to_numpy(float)
        y = history.J21_FOGGIE_local.to_numpy(float)
        mask = (x >= earliest_start) & (x <= cube_end)
        ax_history.plot(x[mask], np.maximum(y[mask], 1e-4), color=colors[uid], lw=1.6, label=f"UID {uid}")
        held = float(np.interp(cube_end, x, y))
        ax_history.plot([cube_end, max_endpoint], [max(held, 1e-4)] * 2, color=colors[uid], lw=1.3, ls="--")
    ax_history.axvline(cube_end, color="0.25", lw=1.0, ls=":")
    ax_history.text(cube_end + 5, 1.3e-4, "cube ends; final rate held", rotation=90, va="bottom", color="0.25")
    ax_history.set_yscale("log")
    ax_history.set_xlim(earliest_start, max_endpoint)
    ax_history.set_ylim(1e-4, 5e3)
    ax_history.set_xlabel("Cosmic time [Myr]")
    ax_history.set_ylabel(r"Local FOGGIE $J_{21}$")
    ax_history.set_title("a. Radiation history used by the models")
    ax_history.grid(alpha=0.22, which="both")
    ax_history.legend(frameon=False, ncol=3, loc="upper left")

    case_order = ["Original safe-save"] + [f"FOGGIE UID {uid}" for uid in args.halo_uids]
    heat_values = np.zeros((len(case_order), len(args.star_ids)))
    heat_labels = np.empty_like(heat_values, dtype=object)
    for i, case in enumerate(case_order):
        for j, sid in enumerate(args.star_ids):
            row = comparison[(comparison.case == case) & (comparison.star_id == sid)].iloc[0]
            label = str(row.outcome)
            heat_labels[i, j] = "Z=0" if label == "primordial" else label
            if label == "primordial":
                heat_values[i, j] = -6.35
            elif label == "no collapse":
                heat_values[i, j] = -2.75
            else:
                heat_values[i, j] = float(row.critical_lZ)
    cmap = ListedColormap(["#3A8D5D", "#D8E8F2", "#A8CCE0", "#71AAC9", "#F1C27D", "#E58B5B", "#B9B9B9"])
    bounds = [-6.5, -6.2, -5.8, -4.8, -4.0, -3.4, -2.9, -2.5]
    ax_heat.imshow(heat_values, aspect="auto", cmap=cmap, norm=BoundaryNorm(bounds, cmap.N))
    for i in range(heat_labels.shape[0]):
        for j in range(heat_labels.shape[1]):
            ax_heat.text(j, i, heat_labels[i, j], ha="center", va="center", fontsize=8)
    ax_heat.set_xticks(range(len(args.star_ids)), [str(sid)[-3:] for sid in args.star_ids])
    ax_heat.set_yticks(range(len(case_order)), case_order)
    ax_heat.set_xlabel("p2p star ID (last three digits)")
    ax_heat.set_title("b. Critical metallicity outcome")
    ax_heat.tick_params(length=0)
    for edge in np.arange(-0.5, len(args.star_ids), 1):
        ax_heat.axvline(edge, color="white", lw=1)
    for edge in np.arange(-0.5, len(case_order), 1):
        ax_heat.axhline(edge, color="white", lw=1)

    marker_cycle = ("o", "s", "^", "D", "P", "X", "v", "<", ">", "h")
    markers = {
        uid: marker_cycle[index % len(marker_cycle)]
        for index, uid in enumerate(args.halo_uids)
    }
    primordial_y = -6.25
    for uid in args.halo_uids:
        subset = comparison[comparison.halo_uid == uid].sort_values("mean_local_J21_model_interval")
        if args.threshold_style == "halo-lines":
            plotted_y = np.where(subset.outcome == "primordial", primordial_y, subset.critical_lZ)
            ax_scatter.plot(subset.mean_local_J21_model_interval, plotted_y,
                            color=colors[uid], lw=1.4, alpha=0.9, zorder=1)
        at_grid_limit = subset.outcome == "<= -6.00"
        finite = subset[np.isfinite(subset.critical_lZ) & ~at_grid_limit]
        limited = subset[at_grid_limit]
        primordial = subset[subset.outcome == "primordial"]
        ax_scatter.scatter(
            finite.mean_local_J21_model_interval,
            finite.critical_lZ,
            color=colors[uid], marker=markers[uid], s=62, edgecolor="white", linewidth=0.6,
        )
        ax_scatter.scatter(
            primordial.mean_local_J21_model_interval,
            np.full(len(primordial), primordial_y),
            facecolor=colors[uid], marker="v", s=68, edgecolor="white", linewidth=0.6,
        )
        ax_scatter.scatter(
            limited.mean_local_J21_model_interval, limited.critical_lZ,
            facecolor="white", edgecolor=colors[uid], marker="v", s=62, linewidth=1.3,
        )
        for _, row in (subset if args.threshold_style == "scatter" else subset.iloc[:0]).iterrows():
            y = primordial_y if row.outcome == "primordial" else row.critical_lZ
            if np.isfinite(y):
                ax_scatter.annotate(str(int(row.star_id))[-3:], (row.mean_local_J21_model_interval, y), xytext=(3, 3), textcoords="offset points", fontsize=7)
    ax_scatter.axhline(primordial_y, color="#3A8D5D", lw=1.0, ls=":")
    ax_scatter.set_yticks([primordial_y, -6, -5.5, -5, -4.5, -4, -3.5],
                         ["Z=0", "-6.0", "-5.5", "-5.0", "-4.5", "-4.0", "-3.5"])
    ax_scatter.set_xscale("log")
    ax_scatter.set_ylim(-6.45, -2.7)
    ax_scatter.set_xlabel(r"Time-averaged local FOGGIE $J_{21}$ over each model interval")
    ax_scatter.set_ylabel(r"Critical $log_{10}(Z/Z_\odot)$")
    ax_scatter.set_title("c. Metallicity versus J21: one line per halo" if args.threshold_style == "halo-lines"
                         else "c. Radiation level versus collapse threshold")
    ax_scatter.grid(alpha=0.22, which="both")
    ax_scatter.legend(
        handles=[Line2D([0], [0], marker=markers[u], color=colors[u],
                        linestyle="-" if args.threshold_style == "halo-lines" else "none",
                        markerfacecolor=colors[u], label=f"UID {u}", markersize=5) for u in args.halo_uids],
        frameon=False, ncol=3, loc="upper left",
    )
    ax_scatter.text(0.0, -0.23, "Points: different p2p stars; lines guide the eye\n"
                    "Open downward triangles: threshold at or below -6",
                    transform=ax_scatter.transAxes, fontsize=7, va="top")

    y_positions = np.arange(len(timing))
    for y_pos, row in zip(y_positions, timing.itertuples(index=False)):
        ax_time.plot([row.model_start_cosmic_Myr, row.endpoint_8000K_cosmic_Myr], [y_pos, y_pos], color="#355C7D", lw=5, solid_capstyle="butt")
        held_start = max(row.cube_end_cosmic_Myr, row.model_start_cosmic_Myr)
        if row.endpoint_8000K_cosmic_Myr > held_start:
            ax_time.plot([held_start, row.endpoint_8000K_cosmic_Myr], [y_pos, y_pos], color="#D97735", lw=5, solid_capstyle="butt")
        ax_time.scatter(row.model_start_cosmic_Myr, y_pos, color="#355C7D", s=22, zorder=3)
        ax_time.scatter(row.endpoint_8000K_cosmic_Myr, y_pos, color="#1F1F1F", marker="|", s=95, zorder=3)
    ax_time.axvline(cube_end, color="0.25", lw=1.0, ls=":")
    ax_time.set_yticks(y_positions, [str(sid) for sid in timing.star_id])
    ax_time.invert_yaxis()
    ax_time.set_xlabel("Cosmic time [Myr]")
    ax_time.set_ylabel("p2p star ID")
    ax_time.set_title("d. Model interval ending at calibrated 8000 K time")
    ax_time.grid(alpha=0.2, axis="x")
    ax_time.legend(
        handles=[
            Line2D([0], [0], color="#355C7D", lw=5, label="time covered by cube"),
            Line2D([0], [0], color="#D97735", lw=5, label="final cube state held"),
            Line2D([0], [0], color="#1F1F1F", marker="|", lw=0, markersize=10, label="8000 K endpoint"),
        ],
        frameon=False, loc="lower right",
    )

    fig.suptitle("FOGGIE J21 histories and one-zone metallicity thresholds", fontsize=15)
    png = args.output_dir / "j21_vs_metallicity_comparison.png"
    pdf = args.output_dir / "j21_vs_metallicity_comparison.pdf"
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")
    print(timing.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
