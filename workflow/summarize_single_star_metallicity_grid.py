#!/usr/bin/env python3
"""Write the collapse boundary for one completed metallicity-grid directory."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def parse_lz(path: Path) -> float:
    if path.name == "model_lZ_-inf.h5":
        return -math.inf
    match = re.search(r"model_lZ_(-?\d+\.\d+)\.h5$", path.name)
    if match is None:
        raise ValueError(f"Cannot parse metallicity from {path}")
    return float(match.group(1))


def max_ratio(path: Path) -> float:
    with h5py.File(path, "r") as handle:
        data = handle["data"]
        gas_mass = np.asarray(data["gas_mass"], dtype=float)
        be_mass = np.asarray(data["bonnor_ebert_mass"], dtype=float)
        ratio = gas_mass / be_mass if gas_mass.shape == be_mass.shape else gas_mass[None, :] / be_mass
        return float(np.nanmax(ratio))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--star-id", type=int, required=True)
    args = parser.parse_args()

    rows = [
        {"lZ": parse_lz(path), "max_Mgas_over_MBE": max_ratio(path)}
        for path in sorted(args.model_dir.glob("model_lZ_*.h5"), key=parse_lz)
        if "-inf" not in path.name
    ]
    if not rows:
        raise RuntimeError(f"No finite-metallicity models found in {args.model_dir}")

    frame = pd.DataFrame(rows).sort_values("lZ").reset_index(drop=True)
    frame["collapsed"] = frame["max_Mgas_over_MBE"] >= 1.0
    collapsed = frame[frame["collapsed"]]
    if collapsed.empty:
        first_collapse_lz = math.nan
        lower_bracket_lz = float(frame["lZ"].max())
    else:
        first_index = int(collapsed.index[0])
        first_collapse_lz = float(frame.loc[first_index, "lZ"])
        lower_bracket_lz = (
            float(frame.loc[first_index - 1, "lZ"]) if first_index > 0 else math.nan
        )

    summary = pd.DataFrame(
        [{
            "star_id": args.star_id,
            "n_models": len(frame),
            "n_collapsed": int(frame["collapsed"].sum()),
            "largest_noncollapse_lZ": lower_bracket_lz,
            "first_collapse_lZ": first_collapse_lz,
        }]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    frame.to_csv(args.output.with_name(args.output.stem + "_all_models.csv"), index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
