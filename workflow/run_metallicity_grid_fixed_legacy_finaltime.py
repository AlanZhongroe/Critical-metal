#!/usr/bin/env python3
"""Run a metallicity grid to an explicit preserved 8000 K final time."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml
from yt.funcs import ensure_dir

from yt_p2p.models import create_model, initialize_model_set


BASE_GRACKLE_PARAMETERS = {
    "use_grackle": 1,
    "metal_cooling": 1,
    "with_radiative_cooling": 1,
    "grackle_data_file": "cloudy_metals_2008_3D.h5",
    "h2_on_dust": 1,
    "H2_self_shielding": 0,
    "use_radiative_transfer": 1,
    "radiative_transfer_coupled_rate_solver": 0,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--base-output-dir", required=True)
    parser.add_argument("--models-fn", required=True)
    parser.add_argument("--star-ids", nargs="+", type=int, required=True)
    parser.add_argument("--lZ-min", type=float, default=-6.0)
    parser.add_argument("--lZ-max", type=float, default=-3.0)
    parser.add_argument("--n-lZ", type=int, default=61)
    parser.add_argument(
        "--skip-primordial",
        action="store_true",
        help="Do not run the model_lZ_-inf primordial case.",
    )
    parser.add_argument("--fixed-final-time-code", type=float, required=True)
    parser.add_argument(
        "--primordial-chemistry", type=int, choices=(1, 2, 3), default=2
    )
    args = parser.parse_args()

    grackle_parameters = BASE_GRACKLE_PARAMETERS.copy()
    grackle_parameters["primordial_chemistry"] = args.primordial_chemistry

    ensure_dir(args.base_output_dir)
    log_metallicities = np.linspace(args.lZ_min, args.lZ_max, args.n_lZ)
    if not args.skip_primordial:
        log_metallicities = np.append(-np.inf, log_metallicities)

    print("=" * 100)
    print("Metallicity grid: fixed preserved 8000 K final time")
    print(f"data_dir              = {args.data_dir}")
    print(f"base_output_dir       = {args.base_output_dir}")
    print(f"models_fn             = {args.models_fn}")
    print(f"star_ids              = {args.star_ids}")
    print(f"fixed_final_time_code = {args.fixed_final_time_code}")
    print(f"primordial_chemistry  = {args.primordial_chemistry}")
    print(f"metallicity samples   = {len(log_metallicities)}")
    print("=" * 100)

    models_path = Path(args.models_fn)
    if models_path.exists():
        with models_path.open() as handle:
            models = yaml.load(handle, Loader=yaml.FullLoader) or {}
    else:
        models = {}

    for star_id in args.star_ids:
        output_dir = Path(args.base_output_dir) / f"star_{star_id}"
        ensure_dir(str(output_dir))
        with (output_dir / "grackle_parameters.yaml").open("w") as handle:
            yaml.safe_dump(grackle_parameters, handle, sort_keys=True)
        with (output_dir / "run_parameters.yaml").open("w") as handle:
            yaml.safe_dump(
                {
                    "data_dir": args.data_dir,
                    "final_time_code": args.fixed_final_time_code,
                    "final_time_source": "preserved safe-save chemistry-1 8000 K calibration",
                    "primordial_chemistry": args.primordial_chemistry,
                    "star_id": star_id,
                },
                handle,
                sort_keys=True,
            )

        model_data, model_parameters = initialize_model_set(
            star_id,
            grackle_parameters,
            data_dir=args.data_dir,
        )

        model_parameters["final_time"] = args.fixed_final_time_code
        models.setdefault(star_id, {})["final_time"] = args.fixed_final_time_code
        models[star_id]["final_time_source"] = "preserved safe-save 8000 K calibration"
        with models_path.open("w") as handle:
            yaml.safe_dump(models, handle, sort_keys=True)

        for lZ in log_metallicities:
            if np.isneginf(lZ):
                metallicity = None
                label = "-inf"
            else:
                metallicity = 10**lZ
                label = f"{lZ:.2f}"

            filename = output_dir / f"model_lZ_{label}.h5"
            if filename.exists():
                print(f"SKIP existing: {filename}")
                continue

            print(f"Running {filename}")
            model = create_model(
                model_data,
                model_parameters,
                metallicity=metallicity,
            )
            model.name = f"star_{star_id}/model_lZ_{label}"
            model.evolve()
            model.save_as_dataset(filename=str(filename))


if __name__ == "__main__":
    main()
