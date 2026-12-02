#!/usr/bin/env python3
"""Apply one fixed safe-save H2 shielding profile to only the FOGGIE kH2."""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

YTP2P_DIR = Path("/home/azhong/software_reproduce/yt_p2p")
sys.path.insert(0, str(YTP2P_DIR))

from calculate_H2_self_shielding_from_hdf5 import (  # noqa: E402
    M_H_G,
    outward_column,
    radius_to_edges_cm,
    wolcott_green_2011,
)

TARGET_COSMIC_TIME_MYR = 574.858625
TIME_TOLERANCE_MYR = 1.0e-6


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


def fixed_initial_profile(safe_radius_file, alpha):
    with h5py.File(safe_radius_file, "r") as handle:
        data = handle["data"]
        rho_h2 = np.asarray(data["H2_p0_density"][0], dtype=np.float64)
        temperature = np.asarray(data["temperature"][0], dtype=np.float64)
        radius_pc = np.asarray(data["radius"], dtype=np.float64).squeeze()
        radius_units = data["radius"].attrs.get("units")

    radius_edges_cm, interpretation = radius_to_edges_cm(
        radius_pc, radius_units, None, ntime=1, nradius=rho_h2.size
    )
    if interpretation != "edges":
        raise RuntimeError(f"Expected safe-save radius edges, got {interpretation}.")
    n_h2 = np.maximum(rho_h2 / (2.0 * M_H_G), 0.0)
    column = outward_column(n_h2[None, :], radius_edges_cm)[0]
    factor = wolcott_green_2011(column, temperature, alpha=alpha)
    radius_centres_pc = np.sqrt(radius_pc[:-1] * radius_pc[1:])
    return radius_centres_pc, rho_h2, n_h2, column, temperature, factor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cube-dir", type=Path, required=True)
    parser.add_argument("--safe-save-dir", type=Path, required=True)
    parser.add_argument("--output-cube-dir", type=Path, required=True)
    parser.add_argument("--star-id", type=int, default=334267081)
    parser.add_argument("--halo-uid", type=int, default=2116)
    parser.add_argument("--alpha", type=float, default=1.1)
    parser.add_argument(
        "--required-target-cosmic-time-myr",
        type=float,
        default=TARGET_COSMIC_TIME_MYR,
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    radius_name = f"star_{args.star_id}_radius.h5"
    source_radius = args.source_cube_dir / radius_name
    safe_radius = args.safe_save_dir / radius_name
    if args.output_cube_dir.exists():
        if not args.overwrite:
            raise RuntimeError(f"Output exists: {args.output_cube_dir}")
        shutil.rmtree(args.output_cube_dir)
    shutil.copytree(args.source_cube_dir, args.output_cube_dir)
    output_radius = args.output_cube_dir / radius_name

    radius_pc, rho_h2, n_h2, column, temperature, factor = fixed_initial_profile(
        safe_radius, args.alpha
    )
    with h5py.File(source_radius, "r") as source:
        source_target = float(
            source.attrs.get("ASLOTH_target_cosmic_time_Myr", np.nan)
        )
        source_time = np.asarray(source["data/time"], dtype=np.float64)
        source_radius_grid = np.asarray(
            source["data/radius"], dtype=np.float64
        ).squeeze()

    if not np.isclose(
        source_target,
        args.required_target_cosmic_time_myr,
        rtol=0.0,
        atol=TIME_TOLERANCE_MYR,
    ):
        raise RuntimeError(
            "Source cube does not reach the required legacy 8000 K endpoint: "
            f"found {source_target}, required "
            f"{args.required_target_cosmic_time_myr} Myr."
        )
    if source_radius_grid.size != factor.size + 1:
        raise RuntimeError("Safe-save shielding profile does not match radius bins.")

    with h5py.File(output_radius, "r+") as handle:
        data = handle["data"]
        halo_label = f"uid{args.halo_uid}"
        active = data["H2_p0_dissociation_rate"]
        active_attrs = dict(active.attrs.items())
        active_options = dataset_options(active)
        original = np.asarray(
            data["H2_p0_dissociation_rate_safe_save_original"], dtype=np.float64
        )
        local_unshielded = np.asarray(
            data[f"H2_p0_dissociation_rate_FOGGIE_{halo_label}"], dtype=np.float64
        )
        background = np.asarray(
            data["H2_p0_dissociation_rate_background_Agarwal"], dtype=np.float64
        )
        expected_shape = (source_time.size, factor.size)
        if not (
            original.shape == local_unshielded.shape == background.shape == expected_shape
        ):
            raise RuntimeError("kH2 components do not match the time-radius grid.")

        local_shielded = local_unshielded * factor[None, :]
        total_shielded = original + local_shielded + background
        policy = {
            "self_shielding_model": "Wolcott-Green, Haiman & Bryan 2011",
            "self_shielding_alpha": args.alpha,
            "self_shielding_iteration_applied": False,
            "self_shielding_profile_policy": (
                "safe-save row 0 H2 density and temperature; fixed for all times"
            ),
            "self_shielding_applied_component": f"FOGGIE UID{args.halo_uid} local kH2 only",
        }
        active_attrs.update(policy)
        active_attrs["operation"] = (
            f"safe-save original + fixed-initial-shielded UID{args.halo_uid} local kH2 "
            "+ unshielded Agarwal kH2"
        )
        replace_dataset(
            data, "H2_p0_dissociation_rate", total_shielded,
            active_attrs, active_options
        )
        common = {
            **policy,
            "source_file": str(safe_radius.resolve()),
            "source_row": 0,
            "time_policy": "constant at all star-cube times",
        }
        replace_dataset(
            data, "H2_self_shielding_factor_fixed_initial_safe_save", factor,
            {**common, "units": "dimensionless"}, {"compression": "gzip"}
        )
        replace_dataset(
            data, "H2_column_outward_fixed_initial_safe_save", column,
            {**common, "units": "cm**-2"}, {"compression": "gzip"}
        )
        replace_dataset(
            data,
            f"H2_p0_dissociation_rate_FOGGIE_{halo_label}_fixed_initial_shielded",
            local_shielded, {**common, "units": "1/s"}, {"compression": "gzip"}
        )
        replace_dataset(
            data,
            f"H2_p0_dissociation_rate_total_{halo_label}_plus_Agarwal_fixed_initial_shielded",
            total_shielded, {**common, "units": "1/s"}, {"compression": "gzip"}
        )
        handle.attrs["ASLOTH_self_shielding_mode"] = (
            "fixed initial safe-save profile; no iteration"
        )
        handle.attrs["ASLOTH_self_shielding_applied_component"] = (
            f"FOGGIE UID{args.halo_uid} local kH2 only"
        )
        handle.attrs["ASLOTH_self_shielding_alpha"] = args.alpha
        handle.attrs["ASLOTH_self_shielding_source"] = str(safe_radius.resolve())
        handle.attrs["ASLOTH_self_shielding_source_row"] = 0

    diagnostic = args.output_cube_dir / "fixed_initial_self_shielding_profile.csv"
    with diagnostic.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "radius_centre_pc", "initial_H2_mass_density_g_cm3",
            "initial_H2_number_density_cm3", "initial_H2_column_cm2",
            "initial_temperature_K", "WG11_shielding_factor",
        ])
        writer.writerows(
            zip(radius_pc, rho_h2, n_h2, column, temperature, factor)
        )

    summary = args.output_cube_dir / "fixed_initial_self_shielding_summary.txt"
    summary.write_text("\n".join([
        f"star_id={args.star_id}",
        f"halo_uid={args.halo_uid}",
        f"target_cosmic_time_Myr={source_target:.9f}",
        f"time_rows={source_time.size}",
        f"alpha={args.alpha}",
        f"factor_min={factor.min():.12e}",
        f"factor_median={np.median(factor):.12e}",
        f"factor_max={factor.max():.12e}",
        "iteration_applied=False",
        f"shielded_component=FOGGIE UID{args.halo_uid} local kH2 only",
        "background_component=Agarwal kH2 unchanged",
        "grackle_internal_H2_self_shielding=must remain 0",
        "",
    ]))
    print(summary.read_text(), end="")
    print(f"Wrote {args.output_cube_dir}")


if __name__ == "__main__":
    main()
