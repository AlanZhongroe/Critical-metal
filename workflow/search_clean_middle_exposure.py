#!/usr/bin/env python3
"""Screen distinct Paper1 main branches before corrected radiation calculations."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from build_starcube_uid2116_allstar_8000K import redshift_to_age_s, MYR_S
from paper1_matched_halo_cubes import numeric_radiation
from plot_jcrit_exposure import time_above_threshold

PRODUCTION = Path('/cephfs/azhong/asloth_ref/production_runs/paper1_20261006')
PREVIOUS = Path('/cephfs/azhong/p2p_reproduce/paper1_full_radiation_star334267086_20261012')
SAFE = Path('/home/azhong/software_reproduce/yt_p2p/star_cubes_safe_save')


def main(output, coverage_start='model', allow_satellites=False):
    output.mkdir(parents=True, exist_ok=True)
    (output / 'tracks').mkdir(exist_ok=True)
    metadata = json.loads((PRODUCTION / 'metadata.json').read_text())
    timing = json.loads((PREVIOUS / 'timing.json').read_text())
    with h5py.File(SAFE / 'star_334267086_radius.h5') as f:
        cosmology = [float(f.attrs[k]) for k in ['omega_matter', 'omega_lambda', 'hubble_constant']]
        cube_start = float(f['data/time'][0] * f.attrs['time_unit'] / MYR_S)
    scales = np.asarray(metadata['scales'])
    ages = redshift_to_age_s(1 / scales - 1, *cosmology) / MYR_S
    start, end = timing['model_start_cosmic_Myr'], timing['endpoint_8000K_cosmic_Myr']
    required_start = cube_start if coverage_start == 'cube' else start
    tdyn = float(pd.read_csv(PREVIOUS / 'manifest.csv').reference_tdyn_Myr.iloc[0])
    rows, counts = [], []
    fields = ['uid', 'desc_uid', 'scale_factor', 'mass', 'pid', 'phantom']
    for batch in metadata['batches']:
        with h5py.File(batch['path']) as f:
            data = {key: f['data'][key][:] for key in fields}
            roots = f['index/tree_start_index'][:].astype(int)
            mass = data['mass']
            order = np.argsort(data['uid'])
            destination = np.searchsorted(data['uid'][order], data['desc_uid'])
            valid = (data['desc_uid'] >= 0) & (destination < len(order))
            valid[valid] &= data['uid'][order[destination[valid]]] == data['desc_uid'][valid]
            parents = np.flatnonzero(valid)
            desc_index = order[destination[valid]]
            # The final parent per destination is the most massive (UID breaks ties).
            ranking = np.lexsort((data['uid'][parents], mass[parents], desc_index))
            sorted_desc = desc_index[ranking]
            last = np.r_[np.diff(sorted_desc) != 0, True]
            main_parent = np.full(len(mass), -1, dtype=np.int64)
            main_parent[sorted_desc[last]] = parents[ranking[last]]
            snaps = np.searchsorted(scales, data['scale_factor'])
            root_mask = (mass[roots] >= 1e5) & (mass[roots] <= 1e7) & (snaps[roots] == len(scales) - 1)
            if not allow_satellites:
                root_mask &= data['pid'][roots] < 0
            candidates = roots[root_mask]
            reasons = dict(batch=batch['batch'], roots=len(roots), low_mass_final=len(candidates),
                           short=0, gap=0, mass=0, satellite=0, phantom=0, retained=0)
            for root_index in candidates:
                chain, current = [], int(root_index)
                while current >= 0:
                    chain.append(current)
                    current = int(main_parent[current])
                    if len(chain) > len(scales):
                        raise RuntimeError('Cycle or duplicate-epoch progenitor link')
                chain = np.array(chain[::-1])
                t = ages[snaps[chain]]
                if t[0] > required_start or t[-1] < end:
                    reasons['short'] += 1
                    continue
                if np.any(np.diff(snaps[chain]) != 1):
                    reasons['gap'] += 1
                    continue
                first_bracket = max(0, np.searchsorted(t, required_start, side='right') - 1)
                interval = chain[first_bracket:]
                if np.any((mass[interval] < 1e5) | (mass[interval] > 1e7)):
                    reasons['mass'] += 1
                    continue
                if not allow_satellites and np.any(data['pid'][interval] >= 0):
                    reasons['satellite'] += 1
                    continue
                if np.any(data['phantom'][interval] != 0):
                    reasons['phantom'] += 1
                    continue
                tree = int(np.searchsorted(roots, root_index))
                uid = int(data['uid'][root_index])
                radiation_path = PRODUCTION / f"j21/b{batch['batch']:04d}_t{tree:05d}.h5"
                radiation = numeric_radiation(radiation_path).loc[data['uid'][chain]]
                np.testing.assert_array_equal(radiation.snap.to_numpy(), snaps[chain])
                # OLD production PopII/4 is a lower bound on corrected total intensity.
                # PopIII is recomputed later; this is NOT final exposure or selection.
                lower = radiation.J21_mean_pop2.to_numpy() / 4
                exposure = time_above_threshold(t, lower, [10], start, end)[0] / tdyn
                track = pd.DataFrame(dict(uid=data['uid'][chain], snap=snaps[chain],
                    z=1 / data['scale_factor'][chain].astype(float) - 1,
                    cosmic_age_Gyr=t / 1000, mass_msun=mass[chain],
                    J21_pop2_lower_bound=lower))
                track.to_csv(output / f'tracks/root_uid{uid}.csv', index=False)
                rows.append(dict(halo_uid=uid, batch=batch['batch'], tree=tree,
                    raw_file=batch['path'], radiation_file=str(radiation_path),
                    first_cosmic_Myr=t[0], last_cosmic_Myr=t[-1],
                    hosted_snapshot_count=int(np.count_nonzero(data['pid'][interval] >= 0)),
                    minimum_mass_msun=float(mass[interval].min()), maximum_mass_msun=float(mass[interval].max()),
                    exposure_ratio_pop2_lower_bound=exposure,
                    max_J21_pop2_lower_bound=float(lower[(t >= start) & (t <= end)].max())))
                reasons['retained'] += 1
            counts.append(reasons)
            pd.DataFrame(counts).to_csv(output / 'screen_counts.csv', index=False)
            pd.DataFrame(rows).to_csv(output / 'distinct_candidates.csv', index=False)
            print(reasons, flush=True)
    (output / 'screen_config.json').write_text(json.dumps(dict(
        production=str(PRODUCTION), timing=timing, cosmology=cosmology,
        cube_start_Myr=cube_start, required_start_Myr=required_start,
        coverage_start=coverage_start, allow_satellites=allow_satellites, reference_tdyn_Myr=tdyn,
        note='Independent surviving final roots, main branches, continuous snapshots, no phantom in required interval; mass 1e5..1e7. Hosted subhalos permitted only when explicitly configured. PopII-only exposure is a lower bound, not corrected total.'), indent=2))
    print(f'Screen retained {len(rows)} distinct full-duration candidates', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--coverage-start', choices=['cube', 'model'], default='model')
    parser.add_argument('--allow-satellites', action='store_true')
    args = parser.parse_args()
    main(args.output_dir, args.coverage_start, args.allow_satellites)
