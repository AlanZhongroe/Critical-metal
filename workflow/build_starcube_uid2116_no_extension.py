#!/usr/bin/env python3
"""Add a measured FOGGIE halo and Agarwal kH2 without changing cube time."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_starcube_uid2116_allstar_8000K import (
    MYR_S,
    age_to_redshift,
    clean_xy,
    interpolate_linear_policy,
    interpolate_log_policy,
    write_component,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-star-cubes", type=Path, required=True)
    parser.add_argument("--output-star-cubes", type=Path, required=True)
    parser.add_argument("--star-id", type=int, required=True)
    parser.add_argument("--trajectory-csv", type=Path, required=True)
    parser.add_argument("--halo-uid", type=int, default=2116)
    parser.add_argument("--background-table", type=Path, required=True)
    parser.add_argument("--beta-table", type=Path, required=True)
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
    j21_column = "J21_total" if "J21_total" in trajectory else "J21_local_total"
    trajectory = trajectory[
        trajectory.inside_grid.astype(bool)
        & np.isfinite(trajectory.z)
        & np.isfinite(trajectory[j21_column])
    ].sort_values("snap")
    if trajectory.empty:
        raise RuntimeError(f"No usable UID{args.halo_uid} trajectory rows.")
    background = pd.read_csv(args.background_table)
    beta = pd.read_csv(args.beta_table)

    with h5py.File(radius_output, "r+") as handle:
        data = handle["data"]
        time_code = np.asarray(data["time"], dtype=float)
        age_s = time_code * float(handle.attrs["time_unit"])
        redshift = age_to_redshift(
            age_s,
            float(handle.attrs["omega_matter"]),
            float(handle.attrs["omega_lambda"]),
            float(handle.attrs["hubble_constant"]),
        )

        local_raw = np.maximum(trajectory[j21_column].to_numpy(float), 0.0)
        local_j21_1d = interpolate_log_policy(
            redshift,
            trajectory.z,
            local_raw,
            low_value=float(local_raw[-1]),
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
        _, bg_kh2_values = clean_xy(
            background.z, background["kH2_bg_s-1_beta_interp"]
        )
        bg_j21_1d = interpolate_linear_policy(
            redshift, bg_z, bg_j21_values, bg_j21_values[0], 0.0
        )
        bg_beta_1d = interpolate_linear_policy(
            redshift, bg_z, bg_beta_values, bg_beta_values[0], bg_beta_values[-1]
        )
        bg_kh2_1d = interpolate_linear_policy(
            redshift, bg_z, bg_kh2_values, bg_kh2_values[0], 0.0
        )

        rate = data["H2_p0_dissociation_rate"]
        original = np.asarray(rate, dtype=float)
        expand = lambda values: np.repeat(values[:, None], original.shape[1], axis=1)
        local_j21 = expand(local_j21_1d)
        local_kh2 = expand(local_kh2_1d)
        bg_j21 = expand(bg_j21_1d)
        bg_kh2 = expand(bg_kh2_1d)
        total_j21 = local_j21 + bg_j21
        total_rate = original + local_kh2 + bg_kh2
        rate[...] = total_rate

        halo_label = f"uid{args.halo_uid}"
        component_attrs = {
            "trajectory_uid": args.halo_uid,
            "trajectory_source": str(args.trajectory_csv.resolve()),
            "time_policy": "unchanged safe-save rows; no extension",
            "high_z_policy": "zero local; Agarwal only",
        }
        rate.attrs["operation"] = (
            f"safe-save original + UID{args.halo_uid} local kH2 + Agarwal kH2"
        )
        for key, value in component_attrs.items():
            rate.attrs[key] = value
        write_component(data, "redshift_from_time", redshift, {})
        write_component(data, f"J21_FOGGIE_{halo_label}_local", local_j21, component_attrs)
        write_component(data, f"beta_FOGGIE_{halo_label}", expand(local_beta_1d), {})
        write_component(
            data, f"H2_p0_dissociation_rate_FOGGIE_{halo_label}", local_kh2,
            component_attrs,
        )
        write_component(data, "J21_background_Agarwal", bg_j21, component_attrs)
        write_component(data, "beta_background_Agarwal", expand(bg_beta_1d), {})
        write_component(
            data, "H2_p0_dissociation_rate_background_Agarwal", bg_kh2,
            component_attrs,
        )
        write_component(
            data, f"J21_total_{halo_label}_plus_Agarwal", total_j21, component_attrs
        )
        write_component(
            data, "H2_p0_dissociation_rate_safe_save_original", original, {}
        )
        write_component(
            data, f"H2_p0_dissociation_rate_total_{halo_label}_plus_Agarwal",
            total_rate, component_attrs,
        )

        final_myr = float(age_s[-1] / MYR_S)
        handle.attrs["ASLOTH_source_rows"] = time_code.size
        handle.attrs["ASLOTH_extension_rows"] = 0
        handle.attrs["ASLOTH_target_cosmic_time_Myr"] = final_myr
        handle.attrs["ASLOTH_time_policy"] = "unchanged safe-save time axis"

    history = pd.DataFrame({
        "time_code": time_code,
        "cosmic_time_Myr": age_s / MYR_S,
        "redshift": redshift,
        "J21_FOGGIE_local": local_j21_1d,
        "J21_Agarwal": bg_j21_1d,
        "J21_total": local_j21_1d + bg_j21_1d,
        "beta_local": local_beta_1d,
        "kH2_FOGGIE_s-1": local_kh2_1d,
        "kH2_Agarwal_s-1": bg_kh2_1d,
        "kH2_total_s-1": local_kh2_1d + bg_kh2_1d,
    })
    history.to_csv(
        args.output_star_cubes / f"star_{args.star_id}_uid{args.halo_uid}_history.csv",
        index=False,
    )

    fig, axes = plt.subplots(2, 1, figsize=(8.2, 7.0), sharex=True)
    axes[0].plot(redshift, local_j21_1d, label=f"UID{args.halo_uid} local")
    axes[0].plot(redshift, bg_j21_1d, label="Agarwal")
    axes[0].plot(redshift, local_j21_1d + bg_j21_1d, color="black", label="total")
    axes[0].set_ylabel("J21")
    axes[0].set_yscale("symlog", linthresh=1e-5)
    axes[1].plot(redshift, local_kh2_1d, label=f"UID{args.halo_uid} local")
    axes[1].plot(redshift, bg_kh2_1d, label="Agarwal")
    axes[1].plot(redshift, local_kh2_1d + bg_kh2_1d, color="black", label="total")
    axes[1].set_ylabel("kH2 [s$^{-1}$]")
    axes[1].set_xlabel("redshift")
    axes[1].set_yscale("symlog", linthresh=1e-20)
    axes[1].invert_xaxis()
    for axis in axes:
        axis.grid(True, alpha=0.25)
        axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.output_star_cubes / "J21_kH2_no_extension.png", dpi=200)
    plt.close(fig)

    pd.DataFrame([{
        "star_id": args.star_id,
        "halo_uid": args.halo_uid,
        "source_rows": time_code.size,
        "output_rows": time_code.size,
        "cube_final_cosmic_time_Myr": final_myr,
        "cube_final_redshift": float(redshift[-1]),
        "total_kH2_max_s-1": float(np.max(local_kh2_1d + bg_kh2_1d)),
    }]).to_csv(args.output_star_cubes / "build_summary.csv", index=False)
    print(f"Wrote {args.output_star_cubes}; rows={time_code.size}; final={final_myr:.6f} Myr")


if __name__ == "__main__":
    main()
