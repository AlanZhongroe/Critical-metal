#!/usr/bin/env python3
"""
Post-process H2 self-shielding from p2p star-cube or minihalo-model HDF5 files.

Distance convention used here:

* star-cube radius files store /data/radius as one-dimensional radial bin
  edges. In this repository those edges have units of physical pc.
* minihalo model files store /data/radius as time-dependent radial bin centers
  with units of physical cm. Edges are reconstructed from adjacent centers.

The script computes an outward one-sided H2 column from each radial bin to the
outer boundary, then applies the Wolcott-Green, Haiman & Bryan (2011)
self-shielding fit.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import h5py
import numpy as np


M_H_G = 1.6735575e-24
K_B_CGS = 1.380649e-16
PC_TO_CM = 3.085677581491367e18
KPC_TO_CM = 1.0e3 * PC_TO_CM


def read_dataset(
    h5: h5py.File,
    candidates: list[str],
    required: bool = True,
) -> tuple[np.ndarray | None, str | None, str | None]:
    for name in candidates:
        paths = [
            name,
            name.lstrip("/"),
            f"/data/{name.lstrip('/')}",
            f"data/{name.lstrip('/')}",
        ]
        for path in paths:
            if path in h5:
                ds = h5[path]
                units = ds.attrs.get("units")
                if isinstance(units, bytes):
                    units = units.decode()
                return np.asarray(ds), path, units

    wanted = {Path(name).name for name in candidates}
    matches: list[tuple[np.ndarray, str, str | None]] = []

    def visitor(name: str, obj: Any) -> None:
        if isinstance(obj, h5py.Dataset) and Path(name).name in wanted:
            units = obj.attrs.get("units")
            if isinstance(units, bytes):
                units = units.decode()
            matches.append((np.asarray(obj), name, units))

    h5.visititems(visitor)

    if matches:
        return matches[0]

    if required:
        raise KeyError("Could not find any dataset from: " + ", ".join(candidates))

    return None, None, None


def unit_factor_to_cm(units: str | None, radius_unit_override: str | None) -> float:
    unit = radius_unit_override or units
    if unit is None:
        raise ValueError("Radius units are missing. Provide --radius-unit.")

    norm = unit.strip().lower().replace("**", "^")
    if norm in {"cm", "physical-cm"}:
        return 1.0
    if norm in {"pc", "physical-pc"}:
        return PC_TO_CM
    if norm in {"kpc", "physical-kpc"}:
        return KPC_TO_CM

    raise ValueError(
        f"Unsupported radius unit {unit!r}. Use physical cm/pc/kpc units."
    )


def centers_to_edges_cm(radius_centers_cm: np.ndarray) -> np.ndarray:
    centers = np.asarray(radius_centers_cm, dtype=np.float64)
    if centers.ndim != 2:
        raise ValueError(f"Expected radius centers shape (ntime, nbins), got {centers.shape}")
    if centers.shape[1] < 2:
        raise ValueError("Need at least two radial centers to reconstruct edges.")
    if np.any(centers <= 0.0):
        raise ValueError("Radius centers must be positive to reconstruct log-space edges.")

    logc = np.log(centers)
    edges = np.empty((centers.shape[0], centers.shape[1] + 1), dtype=np.float64)
    edges[:, 1:-1] = np.exp(0.5 * (logc[:, :-1] + logc[:, 1:]))

    first_width = logc[:, 1] - logc[:, 0]
    last_width = logc[:, -1] - logc[:, -2]
    edges[:, 0] = np.exp(logc[:, 0] - 0.5 * first_width)
    edges[:, -1] = np.exp(logc[:, -1] + 0.5 * last_width)
    return edges


def radius_to_edges_cm(
    radius: np.ndarray,
    radius_units: str | None,
    radius_unit_override: str | None,
    ntime: int,
    nradius: int,
) -> tuple[np.ndarray, str]:
    factor = unit_factor_to_cm(radius_units, radius_unit_override)
    r_cm = np.asarray(radius, dtype=np.float64).squeeze() * factor

    if r_cm.ndim == 1 and r_cm.size == nradius + 1:
        return r_cm, "edges"

    if r_cm.ndim == 2 and r_cm.shape == (ntime, nradius + 1):
        return r_cm, "edges"

    if r_cm.ndim == 2 and r_cm.shape == (ntime, nradius):
        return centers_to_edges_cm(r_cm), "centers_reconstructed_as_log_edges"

    raise ValueError(
        "Could not interpret radius array.\n"
        f"  radius shape: {r_cm.shape}\n"
        f"  expected edges: ({nradius + 1},) or ({ntime}, {nradius + 1})\n"
        f"  expected centers: ({ntime}, {nradius})"
    )


def outward_column(n_h2: np.ndarray, radius_edges_cm: np.ndarray) -> np.ndarray:
    dr_cm = np.diff(radius_edges_cm, axis=-1)
    if dr_cm.ndim == 1:
        shell_column = n_h2 * dr_cm[None, :]
    elif dr_cm.shape == n_h2.shape:
        shell_column = n_h2 * dr_cm
    else:
        raise ValueError(f"dr shape {dr_cm.shape} does not match n_h2 shape {n_h2.shape}")

    return np.flip(np.cumsum(np.flip(shell_column, axis=1), axis=1), axis=1)


def thermal_b_cms(temperature: np.ndarray) -> np.ndarray:
    return np.sqrt(2.0 * K_B_CGS * np.maximum(temperature, 0.0) / (2.0 * M_H_G))


def wolcott_green_2011(n_h2_column: np.ndarray, temperature: np.ndarray, alpha: float) -> np.ndarray:
    x = np.maximum(n_h2_column, 0.0) / 5.0e14
    b5 = np.maximum(thermal_b_cms(temperature) / 1.0e5, 1.0e-10)
    sqrt_1px = np.sqrt(1.0 + x)
    f_shield = 0.965 / np.power(1.0 + x / b5, alpha)
    f_shield += 0.035 / sqrt_1px * np.exp(-8.5e-4 * sqrt_1px)
    return np.clip(f_shield, 0.0, 1.0)


def safe_divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full(np.broadcast_shapes(np.shape(num), np.shape(den)), np.nan)
    np.divide(num, den, out=out, where=np.asarray(den) > 0.0)
    return out


def save_dataset(group: h5py.Group, name: str, data: np.ndarray, units: str, description: str) -> None:
    ds = group.create_dataset(
        name,
        data=data,
        compression="gzip",
        compression_opts=4,
        shuffle=True,
    )
    ds.attrs["units"] = units
    ds.attrs["description"] = description


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate H2 self-shielding from a p2p HDF5 profile file."
    )
    parser.add_argument("input_file", type=Path)
    parser.add_argument("output_file", type=Path)
    parser.add_argument(
        "--radius-unit",
        default=None,
        help="Override radius units. Normally not needed if the HDF5 units attr is present.",
    )
    parser.add_argument("--alpha", type=float, default=1.1)
    args = parser.parse_args()

    with h5py.File(args.input_file, "r") as source:
        rho_h2, rho_h2_path, rho_h2_units = read_dataset(
            source, ["H2_p0_density", "H2I"]
        )
        temperature, temperature_path, temperature_units = read_dataset(
            source, ["temperature"]
        )
        radius, radius_path, radius_units = read_dataset(source, ["radius"])
        time, time_path, time_units = read_dataset(source, ["time"], required=False)
        f_h2, f_h2_path, f_h2_units = read_dataset(
            source, ["H2_p0_fraction"], required=False
        )
        k_h2, k_h2_path, k_h2_units = read_dataset(
            source,
            [
                "H2_p0_dissociation_rate",
                "RT_H2_dissociation_rate",
                "kH2",
                "k_H2",
                "kH2_total",
                "kH2_total_with_bg",
            ],
            required=False,
        )

    rho_h2 = np.asarray(rho_h2, dtype=np.float64)
    temperature = np.asarray(temperature, dtype=np.float64)
    if rho_h2.shape != temperature.shape:
        raise ValueError(f"H2 density shape {rho_h2.shape} != temperature shape {temperature.shape}")
    if rho_h2.ndim != 2:
        raise ValueError(f"Expected two-dimensional profiles, got {rho_h2.shape}")
    if rho_h2_units not in {None, "g/cm**3", "g/cm^3"}:
        raise ValueError(f"Expected H2 mass density in g/cm**3, got {rho_h2_units!r}")

    ntime, nradius = rho_h2.shape
    radius_edges_cm, radius_interpretation = radius_to_edges_cm(
        radius=radius,
        radius_units=radius_units,
        radius_unit_override=args.radius_unit,
        ntime=ntime,
        nradius=nradius,
    )

    n_h2 = np.maximum(rho_h2 / (2.0 * M_H_G), 0.0)
    n_h2_column = outward_column(n_h2, radius_edges_cm)
    f_shield = wolcott_green_2011(n_h2_column, temperature, args.alpha)

    n_h2_centre = n_h2[:, 0]
    n_h2_column_centre = n_h2_column[:, 0]
    f_shield_centre = f_shield[:, 0]
    l_shield_centre = safe_divide(n_h2_column_centre, n_h2_centre)

    outer_radius = radius_edges_cm[-1] if radius_edges_cm.ndim == 1 else radius_edges_cm[:, -1]
    finite = np.isfinite(l_shield_centre)
    l_shield_centre[finite] = np.minimum(l_shield_centre[finite], outer_radius[finite] if np.ndim(outer_radius) else outer_radius)

    k_h2_shielded = None
    if k_h2 is not None:
        k_h2 = np.asarray(k_h2, dtype=np.float64)
        if k_h2.shape == f_shield.shape:
            k_h2_shielded = k_h2 * f_shield
        elif k_h2.shape == (ntime,):
            k_h2_shielded = k_h2 * f_shield_centre
        else:
            print(f"Warning: kH2 shape {k_h2.shape} does not match shielding shape {f_shield.shape}")

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output_file, "w") as output:
        output.attrs["source_file"] = str(args.input_file)
        output.attrs["shielding_model"] = "Wolcott-Green, Haiman & Bryan 2011"
        output.attrs["shielding_alpha"] = args.alpha
        output.attrs["distance_convention"] = (
            "outward one-sided radial column to the outer profile boundary"
        )
        output.attrs["rho_H2_source_dataset"] = rho_h2_path
        output.attrs["rho_H2_source_units"] = rho_h2_units or ""
        output.attrs["temperature_source_dataset"] = temperature_path
        output.attrs["temperature_source_units"] = temperature_units or ""
        output.attrs["radius_source_dataset"] = radius_path
        output.attrs["radius_source_units"] = radius_units or ""
        output.attrs["radius_interpretation"] = radius_interpretation
        if time_path is not None:
            output.attrs["time_source_dataset"] = time_path
            output.attrs["time_source_units"] = time_units or ""
        if f_h2_path is not None:
            output.attrs["fH2_source_dataset"] = f_h2_path
        if k_h2_path is not None:
            output.attrs["kH2_source_dataset"] = k_h2_path
            output.attrs["kH2_source_units"] = k_h2_units or ""

        data = output.create_group("data")
        if time is not None:
            save_dataset(data, "time", np.asarray(time), time_units or "", "Source time coordinate.")
        if f_h2 is not None:
            save_dataset(data, "H2_fraction_source", np.asarray(f_h2), f_h2_units or "dimensionless", "Source H2 fraction.")
        save_dataset(data, "radius_edges_cm", radius_edges_cm, "cm", "Physical radial bin edges used for column integration.")
        save_dataset(data, "H2_number_density", n_h2, "cm**-3", "H2 molecule number density rho_H2 / (2 m_H).")
        save_dataset(data, "H2_column_outward", n_h2_column, "cm**-2", "Outward one-sided H2 column from each shell to outer boundary.")
        save_dataset(data, "H2_self_shielding_factor", f_shield, "dimensionless", "WG11 H2 self-shielding factor.")
        save_dataset(data, "H2_column_centre", n_h2_column_centre, "cm**-2", "Outward H2 column from innermost radial bin.")
        save_dataset(data, "H2_self_shielding_factor_centre", f_shield_centre, "dimensionless", "Shielding factor for innermost radial bin.")
        save_dataset(data, "H2_effective_shield_length_centre", l_shield_centre, "cm", "N_H2_centre / n_H2_centre, capped at outer radius.")
        if k_h2 is not None:
            save_dataset(data, "kH2_unshielded", k_h2, k_h2_units or "s**-1", "Source optically thin H2 dissociation rate.")
        if k_h2_shielded is not None:
            save_dataset(data, "kH2_shielded", k_h2_shielded, k_h2_units or "s**-1", "kH2_unshielded multiplied by H2_self_shielding_factor.")

    print("H2 self-shielding calculation completed")
    print(f"Input:  {args.input_file}")
    print(f"Output: {args.output_file}")
    print(f"Shape:  {rho_h2.shape}")
    print(f"Radius source units: {radius_units!r}")
    print(f"Radius interpretation: {radius_interpretation}")
    print(f"Central N_H2 range: {np.nanmin(n_h2_column_centre):.6e} to {np.nanmax(n_h2_column_centre):.6e} cm^-2")
    print(f"Central f_sh range: {np.nanmin(f_shield_centre):.6e} to {np.nanmax(f_shield_centre):.6e}")


if __name__ == "__main__":
    main()
