#!/usr/bin/env python3
"""Prepare and summarize controlled radiation histories on unchanged safe-save cubes."""

import argparse
import json
import shutil
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import brentq

from apply_fixed_initial_self_shielding import fixed_initial_profile
from plot_jcrit_exposure import time_above_threshold
from plot_multi_halo_j21_metallicity_comparison import read_outcome, time_weighted_mean

SOURCE = Path("/cephfs/azhong/p2p_reproduce/range_halo_noext_fixed_default_8000K_20260901_171513")
SAFE = Path("/home/azhong/software_reproduce/yt_p2p/star_cubes_safe_save")
ENDPOINTS = Path("/cephfs/azhong/p2p_reproduce/safe_save_default_pc1_8000K_allstars_20260823_155611")
WORKFLOW = Path(__file__).resolve().parent
STAR = 334267086


def forcing(t, family, amplitude, onset, width):
    t = np.asarray(t)
    if family == "constant":
        return np.full_like(t, amplitude)
    phase = t - onset
    if family == "linear_fade":
        return np.where(phase >= 0, amplitude * np.clip(1 - phase / width, 0, 1), 0)
    if family == "trapezoid":
        ramp = min(0.5, width / 4)
        return amplitude * np.maximum(0, np.minimum.reduce([
            phase / ramp, np.ones_like(t), (width - phase) / ramp]))
    if family == "linear_rise":
        return amplitude * np.clip(phase / width, 0, 1)
    if family == "exponential":
        return amplitude * np.exp(-np.maximum(phase, 0) / width)
    if family == "gaussian":
        return amplitude * np.exp(-0.5 * (phase / width)**2)
    raise ValueError(family)


def dataset(group, name, values, units):
    d = group.create_dataset(name, data=values, compression="gzip")
    d.attrs["units"] = units


def prepare(root, suite="original"):
    if root.exists():
        raise FileExistsError(f"Choose a new output root: {root}")
    previous = SOURCE / "comparison_plots/jcrit_star334267086_common10_logx"
    timing = pd.read_csv(previous / "model_timing.csv").iloc[0].to_dict()
    start, end = timing["model_start_cosmic_Myr"], timing["endpoint_8000K_cosmic_Myr"]
    tdyn = float(pd.read_csv(previous / "halo_dynamical_times.csv").tdyn_initial_Myr.median())
    reference = SOURCE / f"halo_uid32892/cubes/fixed_initial_shielded/star_{STAR}"
    history = pd.read_csv(reference / f"star_{STAR}_uid32892_history.csv")
    t = history.cosmic_time_Myr.to_numpy(float)
    beta = history.beta_local.to_numpy(float)
    radius_name, mass_name = f"star_{STAR}_radius.h5", f"star_{STAR}_mass.h5"
    shield = fixed_initial_profile(SAFE / radius_name, 1.1)[-1]
    with h5py.File(reference / radius_name) as f, h5py.File(SAFE / radius_name) as safe:
        np.testing.assert_array_equal(f["data/time"][:], safe["data/time"][:])
        np.testing.assert_allclose(shield, f["data/H2_self_shielding_factor_fixed_initial_safe_save"][:])
        original = safe["data/H2_p0_dissociation_rate"][:]
        np.testing.assert_array_equal(original, f["data/H2_p0_dissociation_rate_safe_save_original"][:])
        background = f["data/H2_p0_dissociation_rate_background_Agarwal"][:]
        bg_j21 = f["data/J21_background_Agarwal"][:]
        np.testing.assert_allclose(t, safe["data/time"][:] * float(safe.attrs["time_unit"]) / 3.15576e13)
    with (ENDPOINTS / f"star_{STAR}/models_8000K.yaml").open() as stream:
        final_time_code = float(yaml.safe_load(stream)[STAR]["final_time"])
    root.mkdir(parents=True)
    cases = [("background_only", "constant", 0., None),
             ("constant_1", "constant", 1., None),
             ("constant_20", "constant", 20., None)]
    for family, targets in [("linear_fade", [.03, .1, .3, 1, 2, 3]),
                            ("trapezoid", [.1, .3, 1, 2, 4, 6])]:
        for target in targets:
            cases.append((f"{family}_x{target:g}".replace(".", "p"), family, 20., target))
    cases = [(name, family, amplitude, target, start + 2, None)
             for name, family, amplitude, target in cases]
    if suite == "expanded":
        cases = []
        for amplitude in [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 15, 18]:
            cases.append((f"constant_{amplitude}", "constant", amplitude, None, start, 0.))
        for amplitude in [5, 10, 20]:
            for width in [50., 150.]:
                cases.append((f"rise_A{amplitude}_w{width:g}", "linear_rise", amplitude, None, start, width))
                cases.append((f"exp_A{amplitude}_tau{width:g}", "exponential", amplitude, None, start, width))
            for centre in [50., 150.]:
                cases.append((f"gaussian_A{amplitude}_centre{centre:g}", "gaussian", amplitude, None, start + centre, 25.))
    rows = []
    preview, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    for index, (name, family, amplitude, target, onset, supplied_width) in enumerate(cases):
        if supplied_width is not None:
            width = supplied_width
        elif target is None:
            width = 0.
        else:
            max_width = min(t[-1], timing["cube_end_cosmic_Myr"]) - onset - 1
            def objective(width):
                values = forcing(t, family, amplitude, onset, width)
                return time_above_threshold(t, values, [10.], start, end)[0] / tdyn - target
            width = brentq(objective, 1e-5, max_width, xtol=1e-9)
        j = forcing(t, family, amplitude, onset, width)
        if target is not None:
            assert j[-1] == 0
        local_rate = (1.38e-12 * beta * j)[:, None] * np.ones_like(original)
        active = original + background + local_rate * shield[None, :]
        case = root / name
        cubes = case / "star_cubes"
        cubes.mkdir(parents=True)
        for filename in [radius_name, mass_name]:
            shutil.copy2(SAFE / filename, cubes / filename)
        with h5py.File(cubes / radius_name, "r+") as f:
            d = f["data"]
            d["H2_p0_dissociation_rate"][...] = active
            d["H2_p0_dissociation_rate"].attrs["operation"] = "safe-save original + fixed-initial-shielded artificial local + unshielded Agarwal"
            dataset(d, "J21_artificial_local", j, "dimensionless")
            dataset(d, "J21_background_Agarwal", bg_j21, "dimensionless")
            dataset(d, "H2_p0_dissociation_rate_safe_save_original", original, "1/s")
            dataset(d, "H2_p0_dissociation_rate_background_Agarwal", background, "1/s")
            dataset(d, "H2_p0_dissociation_rate_artificial_unshielded", local_rate, "1/s")
            dataset(d, "H2_self_shielding_factor_fixed_initial_safe_save", shield, "dimensionless")
            f.attrs["artificial_J21_family"] = family
            f.attrs["artificial_J21_case"] = name
        # Audit every original dataset in both cubes; only the active radius-cube rate may differ.
        checked = 0
        for filename in [radius_name, mass_name]:
            with h5py.File(SAFE / filename) as a, h5py.File(cubes / filename) as b:
                for key in a["data"]:
                    if filename == radius_name and key == "H2_p0_dissociation_rate":
                        np.testing.assert_allclose(b["data"][key][:], active, rtol=1e-7, atol=0)
                    else:
                        np.testing.assert_array_equal(a["data"][key][:], b["data"][key][:])
                    checked += 1
        exposure = float(time_above_threshold(t, j, [10.], start, end)[0])
        integral = time_weighted_mean(t, j, start, end) * (end - start)
        if target is not None:
            np.testing.assert_allclose(exposure / tdyn, target, atol=1e-7)
        pd.DataFrame(dict(cosmic_time_Myr=t, J21_artificial=j, beta_local=beta,
                          J21_background=history.J21_Agarwal)).to_csv(case / "radiation_history.csv", index=False)
        row = dict(task_id=index, case=name, family=family, star_id=STAR, amplitude=amplitude,
                   onset_Myr=onset, width_Myr=width, target_ratio=target,
                   exposure_Myr=exposure, exposure_ratio=exposure/tdyn, integral_J21_Myr=integral,
                   reference_tdyn_Myr=tdyn, final_time_code=final_time_code,
                   original_datasets_audited=checked, audit_passed=True)
        rows.append(row)
        (case / "audit.json").write_text(json.dumps(row, indent=2)+"\n")
        mask = t >= start
        line, = axes[0].plot(np.r_[t[mask], end], np.r_[j[mask], j[-1]], label=name, lw=1)
        axes[1].scatter(exposure/tdyn, integral, color=line.get_color(), marker="s" if family=="trapezoid" else "o")
        print(f"Built {name}: t_above/tdyn={exposure/tdyn:.5g}, integral={integral:.5g}; audit passed", flush=True)
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    (root / "timing.json").write_text(json.dumps(timing, indent=2)+"\n")
    axes[0].axhline(10, color="black", ls=":")
    axes[0].axvline(timing["cube_end_cosmic_Myr"], color="0.4", ls="--")
    axes[0].set(xlabel="Cosmic time [Myr]", ylabel="Artificial local J21", title=f"Star {STAR}: prescribed radiation histories")
    axes[0].legend(ncol=3, fontsize=7)
    axes[1].set(xscale="symlog", yscale="symlog", xlabel="Time above J21=10 / reference tdyn", ylabel="Integrated local J21 [J21 Myr]")
    for ax in axes:
        ax.grid(alpha=.2)
    preview.savefig(root / "artificial_histories_preview.png", dpi=200)
    preview.savefig(root / "artificial_histories_preview.pdf")
    plt.close(preview)
    provenance = root / "provenance"
    provenance.mkdir()
    for path in WORKFLOW.glob("*.py"):
        if path.name in {Path(__file__).name, "run_metallicity_grid_fixed_legacy_finaltime.py",
                         "plot_jcrit_exposure.py", "plot_multi_halo_j21_metallicity_comparison.py",
                         "build_starcube_uid2116_allstar_8000K.py", "apply_fixed_initial_self_shielding.py",
                         "summarize_single_star_metallicity_grid.py"}:
            shutil.copy2(path, provenance / path.name)
    functions_plot(root)


def functions_plot(root):
    manifest = pd.read_csv(root / "manifest.csv")
    timing = json.loads((root / "timing.json").read_text())
    start = timing["model_start_cosmic_Myr"]
    end = timing["endpoint_8000K_cosmic_Myr"]
    cube_end = timing["cube_end_cosmic_Myr"]
    families = list(manifest.family.unique())
    formulas = {
        "constant": r"$J=A$",
        "linear_fade": r"$J=A\max(1-(t-t_0)/w,0)$ after $t_0$; zero before",
        "trapezoid": "Linear rise, constant plateau, linear fall; zero outside pulse",
        "linear_rise": r"$J=A\,\mathrm{clip}((t-t_0)/w,0,1)$",
        "exponential": r"$J=A\exp(-(t-t_0)/\tau)$ for $t\geq t_0$",
        "gaussian": r"$J=A\exp[-(t-t_c)^2/(2\sigma^2)]$, $\sigma=25$ Myr",
    }
    fig, axes = plt.subplots(len(families), 1, figsize=(12, 3.5*len(families)),
                             squeeze=False, constrained_layout=True)
    for ax, family in zip(axes[:, 0], families):
        for row in manifest[manifest.family==family].itertuples():
            h = pd.read_csv(root / row.case / "radiation_history.csv")
            t = h.cosmic_time_Myr.to_numpy()
            j = h.J21_artificial.to_numpy()
            grid = np.r_[start, t[(t>start)&(t<end)], end]
            ax.plot(grid-start, np.interp(grid, t, j), lw=1.5, label=row.case)
        ax.axhline(10, color="black", ls=":", lw=2, label=r"Chosen $J_{\rm crit}=10$")
        ax.axvline(cube_end-start, color="0.4", ls="--", label="Original cube end")
        ax.axvspan(cube_end-start, end-start, color="0.5", alpha=.08)
        ax.set(xlabel="Time since model start [Myr]", ylabel="Artificial local J21",
               title=f"{family.replace('_', ' ')}: {formulas[family]}", xlim=(0, end-start))
        ax.legend(fontsize=7, ncol=3, loc="upper left", bbox_to_anchor=(1.01, 1))
        ax.grid(alpha=.2)
    fig.suptitle(f"Star {STAR}: sampled input functions; shaded interval holds final cube value")
    for suffix in ["png", "pdf"]:
        fig.savefig(root / f"j21_functions_with_jcrit.{suffix}", dpi=180)
    plt.close(fig)


def preview(root):
    manifest = pd.read_csv(root / "manifest.csv")
    timing = json.loads((root / "timing.json").read_text())
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    for row in manifest.itertuples():
        h = pd.read_csv(root / row.case / "radiation_history.csv")
        h = h[h.cosmic_time_Myr >= timing["model_start_cosmic_Myr"]]
        line, = axes[0].plot(np.r_[h.cosmic_time_Myr, timing["endpoint_8000K_cosmic_Myr"]],
                            np.r_[h.J21_artificial, h.J21_artificial.iloc[-1]], label=row.case, lw=1)
        axes[1].scatter(row.exposure_ratio, row.integral_J21_Myr, color=line.get_color(),
                        marker="s" if row.family=="trapezoid" else "o")
    axes[0].axhline(10, color="black", ls=":")
    axes[0].axvline(timing["cube_end_cosmic_Myr"], color="0.4", ls="--")
    axes[0].set(xlabel="Cosmic time [Myr]", ylabel="Artificial local J21",
                title=f"Star {STAR}: {len(manifest)} prescribed radiation histories")
    axes[0].legend(ncol=3, fontsize=7)
    axes[1].set_xscale("symlog", linthresh=.001)
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].set(xlabel="Time above J21=10 / reference tdyn", ylabel="Integrated local J21 [J21 Myr]")
    for ax in axes:
        ax.grid(alpha=.2)
    for suffix in ["png", "pdf"]:
        fig.savefig(root / f"artificial_histories_preview.{suffix}", dpi=200)
    plt.close(fig)


def summarize(root):
    manifest = pd.read_csv(root / "manifest.csv")
    outcomes = []
    for row in manifest.itertuples():
        case = root / row.case
        models = case / f"models_pc2/star_{STAR}"
        if not (case / "COMPLETE").exists() or len(list(models.glob("model_lZ_*.h5"))) != 62:
            raise RuntimeError(f"Incomplete grid: {row.case}")
        label, value = read_outcome(models)
        outcomes.append(dict(case=row.case, outcome=label, critical_lZ=value))
    result = manifest.merge(pd.DataFrame(outcomes), on="case", validate="one_to_one")
    result.to_csv(root / "metallicity_comparison.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    old_root = SOURCE / "comparison_plots/star334267086_integrated_j21"
    old = pd.read_csv(old_root / "metallicity_vs_integrated_j21.csv").merge(
        pd.read_csv(old_root / "metallicity_vs_exposure.csv")[["halo_uid", "comparison_t_above_Myr"]], on="halo_uid")
    old["comparison_t_above_over_tdyn"] = old.comparison_t_above_Myr / manifest.reference_tdyn_Myr.iloc[0]
    for ax, old_x, new_x, xlabel in zip(axes,
        ["comparison_t_above_over_tdyn", "integrated_J21_Myr"],
        ["exposure_ratio", "integral_J21_Myr"],
        [r"$t(J_{21}>10)/t_{\rm dyn,ref}$", r"$\int J_{21}\,dt$ [J21 Myr]"]):
        yold = np.where(old.outcome=="primordial", -6.3, old.critical_lZ)
        yold = np.where(old.outcome=="no collapse", -2.7, yold)
        ax.scatter(old[old_x], yold, color="0.6", s=45, label="FOGGIE environments")
        for family, marker, color in [("constant", "D", "black"), ("linear_fade", "o", "#1976b8"), ("trapezoid", "s", "#cf4b34"),
                                      ("linear_rise", "^", "#008577"), ("exponential", "v", "#9e508e"), ("gaussian", "P", "#bc8200")]:
            part = result[result.family==family]
            if part.empty:
                continue
            y = np.where(part.outcome=="primordial", -6.3, part.critical_lZ)
            y = np.where(part.outcome=="no collapse", -2.7, y)
            ax.scatter(part[new_x], y, marker=marker, color=color, label=family.replace("_", " "), s=55)
        ax.set_xscale("symlog", linthresh=.001 if new_x=="exposure_ratio" else 1)
        ax.set(xlabel=xlabel, ylabel=r"Critical $\log_{10}(Z/Z_\odot)$", ylim=(-6.5, -2.5))
        ax.set_yticks([-6.3, -6, -5, -4, -3, -2.7], ["Z=0", "<= -6", "-5", "-4", "-3", "No collapse"])
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle(f"Star {STAR}: prescribed J21 versus FOGGIE environments")
    for suffix in ["png", "pdf"]:
        fig.savefig(root / f"artificial_vs_foggie_metallicity.{suffix}", dpi=220)
    plt.close(fig)
    print(result[["case", "exposure_ratio", "integral_J21_Myr", "outcome"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "summarize", "preview", "functions"])
    parser.add_argument("--suite", choices=["original", "expanded"], default="original")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output_root, args.suite)
    else:
        {"summarize": summarize, "preview": preview, "functions": functions_plot}[args.action](args.output_root)
