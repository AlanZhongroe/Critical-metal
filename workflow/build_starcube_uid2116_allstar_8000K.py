#!/usr/bin/env python3
"""Build a per-star 8000 K-coverage cube from UID 2116's measured J21 track."""

from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MPC_KM = 3.0856775814913673e19
MYR_S = 365.25 * 24.0 * 3600.0 * 1.0e6


def clean_xy(x, y):
    frame = pd.DataFrame({"x": np.asarray(x, float), "y": np.asarray(y, float)})
    frame = frame[np.isfinite(frame.x) & np.isfinite(frame.y)]
    frame = frame.groupby("x", as_index=False).y.median().sort_values("x")
    return frame.x.to_numpy(float), frame.y.to_numpy(float)


def redshift_to_age_s(redshift, omega_matter, omega_lambda, hubble_h):
    h0 = 100.0 * hubble_h / MPC_KM
    prefactor = 2.0 / (3.0 * h0 * math.sqrt(omega_lambda))
    b = math.sqrt(omega_lambda / omega_matter)
    scale = 1.0 / (1.0 + np.asarray(redshift, dtype=float))
    return prefactor * np.arcsinh(b * scale**1.5)


def age_to_redshift(age_s, omega_matter, omega_lambda, hubble_h):
    h0 = 100.0 * hubble_h / MPC_KM
    prefactor = 2.0 / (3.0 * h0 * math.sqrt(omega_lambda))
    b = math.sqrt(omega_lambda / omega_matter)
    x = np.sinh(np.asarray(age_s, dtype=float) / prefactor) / b
    return 1.0 / x ** (2.0 / 3.0) - 1.0


def interpolate_log_policy(x_out, x_in, y_in, low_value, high_value):
    x, y = clean_xy(x_in, y_in)
    positive = y > 0.0
    x, y = x[positive], y[positive]
    if x.size < 2:
        raise RuntimeError("Need at least two positive trajectory samples.")
    return 10.0 ** np.interp(
        x_out,
        x,
        np.log10(y),
        left=np.log10(max(low_value, np.finfo(float).tiny)),
        right=np.log10(max(high_value, np.finfo(float).tiny)),
    )


def interpolate_linear_policy(x_out, x_in, y_in, low_value, high_value):
    x, y = clean_xy(x_in, y_in)
    return np.interp(x_out, x, y, left=low_value, right=high_value)


def dataset_options(dataset):
    options = {}
    if dataset.compression is not None:
        options["compression"] = dataset.compression
        options["compression_opts"] = dataset.compression_opts
    if dataset.shuffle:
        options["shuffle"] = True
    if dataset.fletcher32:
        options["fletcher32"] = True
    return options


def replace_dataset(group, name, values, attrs, options=None):
    if name in group:
        del group[name]
    dataset = group.create_dataset(name, data=values, **(options or {}))
    for key, value in attrs.items():
        dataset.attrs[key] = value
    return dataset


def extend_time_dependent_datasets(path, new_time_code, provenance):
    with h5py.File(path, "r+") as handle:
        data = handle["data"]
        old_time = np.asarray(data["time"][:], dtype=float)
        old_rows = old_time.size
        if new_time_code.size < old_rows:
            raise RuntimeError("New time grid is shorter than the source grid.")
        if new_time_code.size == old_rows:
            for key, value in provenance.items():
                handle.attrs[key] = value
            handle.attrs["ASLOTH_source_rows"] = old_rows
            handle.attrs["ASLOTH_extension_rows"] = 0
            return
        if not np.allclose(new_time_code[:old_rows], old_time, rtol=0.0, atol=1.0e-10):
            raise RuntimeError(f"Extended time prefix differs from source in {path}.")
        extension_rows = new_time_code.size - old_rows

        names = list(data.keys())
        for name in names:
            dataset = data[name]
            if name == "time" or not dataset.shape or dataset.shape[0] != old_rows:
                continue
            original = np.asarray(dataset[:])
            extension = np.repeat(original[-1:], extension_rows, axis=0)
            combined = np.concatenate([original, extension], axis=0)
            attrs = dict(dataset.attrs.items())
            options = dataset_options(dataset)
            replace_dataset(data, name, combined, attrs, options)

        time_dataset = data["time"]
        attrs = dict(time_dataset.attrs.items())
        options = dataset_options(time_dataset)
        replace_dataset(data, "time", new_time_code, attrs, options)
        for key, value in provenance.items():
            handle.attrs[key] = value
        handle.attrs["ASLOTH_source_rows"] = old_rows
        handle.attrs["ASLOTH_extension_rows"] = extension_rows


def write_component(group, name, values, attrs):
    return replace_dataset(group, name, values, attrs, {"compression": "gzip"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-star-cubes",
        type=Path,
        default=Path("/home/azhong/software_reproduce/yt_p2p/star_cubes_safe_save"),
    )
    parser.add_argument("--output-star-cubes", type=Path, required=True)
    parser.add_argument("--star-id", type=int, default=334267081)
    parser.add_argument("--trajectory-csv", type=Path, required=True)
    parser.add_argument("--background-table", type=Path, required=True)
    parser.add_argument(
        "--beta-table", type=Path, default=Path("background/beta_box_per_snapshot.csv")
    )
    parser.add_argument("--target-cosmic-time-myr", type=float, default=574.858625)
    parser.add_argument("--late-step-myr", type=float, default=2.5)
    parser.add_argument("--kh2-coeff", type=float, default=1.38e-12)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output_star_cubes.exists():
        if not args.overwrite:
            raise RuntimeError(f"Output exists: {args.output_star_cubes}")
        shutil.rmtree(args.output_star_cubes)
    args.output_star_cubes.mkdir(parents=True)

    radius_name = f"star_{args.star_id}_radius.h5"
    mass_name = f"star_{args.star_id}_mass.h5"
    radius_output = args.output_star_cubes / radius_name
    mass_output = args.output_star_cubes / mass_name
    shutil.copy2(args.input_star_cubes / radius_name, radius_output)
    shutil.copy2(args.input_star_cubes / mass_name, mass_output)

    trajectory = pd.read_csv(args.trajectory_csv)
    trajectory = trajectory[
        trajectory.inside_grid.astype(bool)
        & np.isfinite(trajectory.z)
        & np.isfinite(trajectory.J21_total)
    ].sort_values("snap")
    if trajectory.empty:
        raise RuntimeError("No usable UID 2116 trajectory rows.")
    background = pd.read_csv(args.background_table)
    beta = pd.read_csv(args.beta_table)

    with h5py.File(radius_output, "r") as handle:
        old_time_code = np.asarray(handle["data/time"][:], dtype=float)
        time_unit = float(handle.attrs["time_unit"])
        omega_matter = float(handle.attrs["omega_matter"])
        omega_lambda = float(handle.attrs["omega_lambda"])
        hubble_h = float(handle.attrs["hubble_constant"])

    old_age_s = old_time_code * time_unit
    target_age_s = args.target_cosmic_time_myr * MYR_S
    trajectory_age_s = redshift_to_age_s(
        trajectory.z, omega_matter, omega_lambda, hubble_h
    )
    measured_extension = trajectory_age_s[
        (trajectory_age_s > old_age_s[-1] + 1.0) & (trajectory_age_s < target_age_s)
    ]
    measured_extension = np.unique(measured_extension)
    late_start_s = measured_extension[-1] if measured_extension.size else old_age_s[-1]
    late_step_s = args.late_step_myr * MYR_S
    late_extension = np.arange(late_start_s + late_step_s, target_age_s, late_step_s)
    extension_age_s = np.unique(
        np.concatenate([measured_extension, late_extension, [target_age_s]])
    )
    extension_age_s = extension_age_s[extension_age_s > old_age_s[-1] + 1.0]
    new_age_s = np.concatenate([old_age_s, extension_age_s])
    new_time_code = new_age_s / time_unit
    target_redshift = float(
        age_to_redshift(target_age_s, omega_matter, omega_lambda, hubble_h)
    )

    provenance = {
        "ASLOTH_extension_profiles": "hold final original profile",
        "ASLOTH_target_cosmic_time_Myr": args.target_cosmic_time_myr,
        "ASLOTH_target_redshift": target_redshift,
        "ASLOTH_local_J21_high_z_policy": "zero before UID 2116 first detection",
        "ASLOTH_local_J21_low_z_policy": "hold final measured snapshot-156 value",
        "ASLOTH_Agarwal_outside_table_policy": "nearest value",
        "ASLOTH_trajectory_source": str(args.trajectory_csv.resolve()),
        "ASLOTH_background_source": str(args.background_table.resolve()),
    }
    extend_time_dependent_datasets(radius_output, new_time_code, provenance)
    extend_time_dependent_datasets(mass_output, new_time_code, provenance)

    redshift = age_to_redshift(new_age_s, omega_matter, omega_lambda, hubble_h)
    local_raw = np.maximum(trajectory.J21_total.to_numpy(float), 0.0)
    local_last = float(local_raw[-1])
    local_j21_1d = interpolate_log_policy(
        redshift,
        trajectory.z,
        local_raw,
        low_value=local_last,
        high_value=np.finfo(float).tiny,
    )
    local_j21_1d[redshift > float(trajectory.z.max())] = 0.0

    beta_z, beta_values = clean_xy(beta.z_mean, beta.beta_box)
    local_beta_1d = interpolate_linear_policy(
        redshift,
        beta_z,
        beta_values,
        low_value=float(beta_values[0]),
        high_value=float(beta_values[-1]),
    )
    local_kh2_1d = args.kh2_coeff * local_beta_1d * local_j21_1d

    bg_z, bg_j21_values = clean_xy(background.z, background.J21_bg_total)
    _, bg_beta_values = clean_xy(background.z, background.beta_interp)
    _, bg_kh2_values = clean_xy(background.z, background["kH2_bg_s-1_beta_interp"])
    bg_j21_1d = interpolate_linear_policy(
        redshift, bg_z, bg_j21_values, bg_j21_values[0], 0.0
    )
    bg_beta_1d = interpolate_linear_policy(
        redshift, bg_z, bg_beta_values, bg_beta_values[0], bg_beta_values[-1]
    )
    bg_kh2_1d = interpolate_linear_policy(
        redshift, bg_z, bg_kh2_values, bg_kh2_values[0], 0.0
    )

    with h5py.File(radius_output, "r+") as handle:
        data = handle["data"]
        rate = data["H2_p0_dissociation_rate"]
        original = np.asarray(rate[:], dtype=float)
        expand = lambda values: np.repeat(values[:, None], original.shape[1], axis=1)
        local_j21 = expand(local_j21_1d)
        local_kh2 = expand(local_kh2_1d)
        bg_j21 = expand(bg_j21_1d)
        bg_kh2 = expand(bg_kh2_1d)
        total_j21 = local_j21 + bg_j21
        total_rate = original + local_kh2 + bg_kh2
        rate[...] = total_rate

        component_attrs = {
            "trajectory_uid": 2116,
            "trajectory_source": str(args.trajectory_csv.resolve()),
            "high_z_policy": "zero local; Agarwal only",
            "low_z_policy": "hold snapshot-156 local and nearest Agarwal",
        }
        rate.attrs["operation"] = "safe-save original + UID2116 local kH2 + Agarwal kH2"
        for key, value in component_attrs.items():
            rate.attrs[key] = value
        write_component(data, "redshift_from_time", redshift, {})
        write_component(data, "J21_FOGGIE_uid2116_local", local_j21, component_attrs)
        write_component(data, "beta_FOGGIE_uid2116", expand(local_beta_1d), {})
        write_component(data, "H2_p0_dissociation_rate_FOGGIE_uid2116", local_kh2, component_attrs)
        write_component(data, "J21_background_Agarwal", bg_j21, component_attrs)
        write_component(data, "beta_background_Agarwal", expand(bg_beta_1d), {})
        write_component(data, "H2_p0_dissociation_rate_background_Agarwal", bg_kh2, component_attrs)
        write_component(data, "J21_total_uid2116_plus_Agarwal", total_j21, component_attrs)
        write_component(data, "H2_p0_dissociation_rate_safe_save_original", original, {})
        write_component(data, "H2_p0_dissociation_rate_total_uid2116_plus_Agarwal", total_rate, component_attrs)

    history = pd.DataFrame(
        {
            "time_code": new_time_code,
            "cosmic_time_Myr": new_age_s / MYR_S,
            "redshift": redshift,
            "J21_uid2116_local": local_j21_1d,
            "J21_Agarwal": bg_j21_1d,
            "J21_total": local_j21_1d + bg_j21_1d,
            "beta_local": local_beta_1d,
            "kH2_uid2116_s-1": local_kh2_1d,
            "kH2_Agarwal_s-1": bg_kh2_1d,
            "kH2_total_s-1": local_kh2_1d + bg_kh2_1d,
        }
    )
    history.to_csv(
        args.output_star_cubes
        / f"star_{args.star_id}_uid2116_8000K_history.csv",
        index=False,
    )

    fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.2), sharex=True, constrained_layout=True)
    axes[0].plot(redshift, local_j21_1d, label="UID 2116 local")
    axes[0].plot(redshift, bg_j21_1d, label="Agarwal background")
    axes[0].plot(redshift, local_j21_1d + bg_j21_1d, color="black", lw=1.2, label="total")
    axes[0].set_yscale("symlog", linthresh=1.0e-5)
    axes[0].set_ylabel("J21")
    axes[0].legend(frameon=False)
    axes[1].plot(redshift, local_kh2_1d, label="UID 2116 local")
    axes[1].plot(redshift, bg_kh2_1d, label="Agarwal background")
    axes[1].plot(redshift, local_kh2_1d + bg_kh2_1d, color="black", lw=1.2, label="total")
    axes[1].set_yscale("symlog", linthresh=1.0e-20)
    axes[1].set_ylabel("kH2 [s$^{-1}$]")
    axes[1].set_xlabel("redshift")
    axes[1].invert_xaxis()
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(True, alpha=0.25)
    fig.savefig(
        args.output_star_cubes
        / f"star_{args.star_id}_uid2116_8000K_J21_kH2.png",
        dpi=220,
    )
    plt.close(fig)

    summary = pd.DataFrame(
        [
            {
                "star_id": args.star_id,
                "source_rows": old_time_code.size,
                "extended_rows": new_time_code.size,
                "target_cosmic_time_Myr": args.target_cosmic_time_myr,
                "target_redshift": target_redshift,
                "trajectory_first_snap": int(trajectory.snap.min()),
                "trajectory_last_snap": int(trajectory.snap.max()),
                "trajectory_z_max": float(trajectory.z.max()),
                "trajectory_z_min": float(trajectory.z.min()),
                "trajectory_final_local_J21_held": local_last,
                "total_kH2_max_s-1": float(np.max(local_kh2_1d + bg_kh2_1d)),
            }
        ]
    )
    summary.to_csv(args.output_star_cubes / "build_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Wrote {args.output_star_cubes}")


if __name__ == "__main__":
    main()
