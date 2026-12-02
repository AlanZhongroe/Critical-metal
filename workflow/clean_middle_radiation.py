#!/usr/bin/env python3
"""Corrected radiation and conservative source-boundary audit for new candidates."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from search_clean_middle_exposure import PRODUCTION, PREVIOUS, SAFE
from build_starcube_uid2116_allstar_8000K import age_to_redshift, interpolate_log_policy, MYR_S
from plot_jcrit_exposure import time_above_threshold

WORKFLOW = Path(__file__).resolve().parent


def prepare(root, screen):
    root.mkdir(parents=True, exist_ok=False)
    (root / 'code').mkdir()
    (root / 'logs').mkdir()
    data = pd.read_csv(screen / 'distinct_candidates.csv')
    data.insert(0, 'task_id', np.arange(len(data)))
    data.to_csv(root / 'manifest.csv', index=False)
    shutil.copy2(screen / 'screen_config.json', root / 'screen_config.json')
    shutil.copytree(screen / 'tracks', root / 'tracks')
    shutil.copy2(WORKFLOW.parents[1] / 'src/local_j21_iteration/J21_radial_profile_iter.py',
                 root / 'code/j21_calculator.py')
    shutil.copy2(PRODUCTION / 'age_edot.csv', root / 'code/age_edot.csv')
    names = ['clean_middle_radiation.py', 'search_clean_middle_exposure.py',
             'paper1_matched_halo_cubes.py', 'wiggling_halo_j21.py',
             'build_starcube_uid2116_allstar_8000K.py', 'plot_jcrit_exposure.py',
             'plot_multi_halo_j21_metallicity_comparison.py', 'artificial_j21_experiment.py']
    for name in names:
        shutil.copy2(WORKFLOW / name, root / 'code' / name)
    provenance = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (root / 'code').iterdir()}
    provenance['sources_sha256'] = hashlib.sha256((PRODUCTION / 'sources/all.h5').read_bytes()).hexdigest()
    (root / 'provenance.json').write_text(json.dumps(provenance, indent=2))
    filtered_previous(root)


def filtered_previous(root):
    data = pd.read_csv(PREVIOUS / 'metallicity_comparison.csv')
    confirmed = {15563, 38454, 15631, 38191, 26819}
    config = json.loads((root / 'screen_config.json').read_text())
    end = config['timing']['endpoint_8000K_cosmic_Myr']
    rows = []
    for row in data.itertuples():
        events = json.loads((PREVIOUS / row.case / 'merger_events.json').read_text())
        secondary = any(e['secondary_progenitor'] and e['cosmic_time_Myr'] <= end for e in events)
        reason = 'confirmed dominant-source exclusion' if row.halo_uid in confirmed else (
            'secondary-progenitor continuation; precautionary exclusion' if secondary else
            'retained provisionally; full internal-source audit still required')
        rows.append(dict(halo_uid=row.halo_uid, confirmed_artifact=row.halo_uid in confirmed,
                         secondary_merger=secondary, retain=not secondary and row.halo_uid not in confirmed,
                         reason=reason))
    data = data.merge(pd.DataFrame(rows), on='halo_uid', validate='one_to_one')
    data.to_csv(root / 'previous_exclusion_audit.csv', index=False)
    kept = data[data.retain]
    kept.to_csv(root / 'previous_filtered_metallicity.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, field, label in zip(axes, ['exposure_ratio', 'integral_J21_Myr'],
            [r'$t(J_{21}>10)/t_{\rm dyn,ref}$', r'$\int J_{21}\,dt$ [J21 Myr]']):
        y = np.where(kept.outcome == 'primordial', -6.3,
                     np.where(kept.outcome == 'no collapse', -2.7, kept.critical_lZ))
        ax.scatter(kept[field], y, facecolors='none', edgecolors='#1976b8', s=80,
                   label='Retained provisionally')
        for (i, row), yy in zip(kept.iterrows(), y):
            ax.annotate(str(row.halo_uid), (row[field], yy), xytext=(-5, 6),
                        textcoords='offset points', fontsize=9, ha='right')
        ax.set_xscale('symlog', linthresh=.001 if field == 'exposure_ratio' else 1)
        ax.set(xlabel=label, ylabel=r'Critical $\log_{10}(Z/Z_\odot)$', ylim=(-6.5, -2.5))
        ax.set_yticks([-6.3, -6, -5, -4, -3, -2.7], ['Z=0', '-6', '-5', '-4', '-3', 'No collapse'])
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    axes[0].axvspan(.001, 1, color='#d4aa31', alpha=.15, zorder=0)
    axes[0].set_xlim(.0005, 15)
    axes[1].set_xlim(100, 1e5)
    fig.suptitle('Star 334267086: source-exclusion and secondary-merger cases removed')
    for ext in ['png', 'pdf']:
        fig.savefig(root / f'previous_filtered_metallicity.{ext}', dpi=180)
    plt.close(fig)


def load_calculator(root):
    name = 'frozen_middle_calculator'
    spec = importlib.util.spec_from_file_location(name, root / 'code/j21_calculator.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def calculate(root, task, smoke=False):
    calc = load_calculator(root)
    config = json.loads((root / 'screen_config.json').read_text())
    manifest = pd.read_csv(root / 'manifest.csv')
    row = manifest.iloc[task]
    uid = int(row.halo_uid)
    track = pd.read_csv(root / f'tracks/root_uid{uid}.csv')
    path = PRODUCTION / f'trees/batch_{int(row.batch):04d}/tree_{int(row.tree):05d}/targets.csv'
    if not path.exists():
        manifest_path = PRODUCTION / f'trees/batch_{int(row.batch):04d}/manifest.csv'
        tree_manifest = pd.read_csv(manifest_path)
        path = Path(tree_manifest.set_index('tree_index').loc[int(row.tree), 'out_dir']) / 'targets.csv'
    targets = calc.read_branches_table(str(path)).set_index('uid', drop=False).loc[track.uid]
    np.testing.assert_array_equal(targets.snap, track.snap)
    np.testing.assert_allclose(targets.z, track.z, atol=1e-6, rtol=0)
    bpass = calc.read_bpass_edot_table(str(root / 'code/age_edot.csv'))
    metadata = json.loads((PRODUCTION / 'metadata.json').read_text())
    geom = calc.GeometryConfig(box_size_kpc=metadata['box_cmpc'] * 1000,
                               positions_are_comoving=True, periodic=True)
    directions = calc.shell_points_fibonacci(32)
    records = []
    iterator = list(targets.iterrows())
    if smoke:
        iterator = iterator[-1:]
    for index, (_, target) in enumerate(iterator):
        stars = calc.read_snapshot_source_h5(str(PRODUCTION / 'sources/all.h5'), int(target.snap))
        delta = stars[['x', 'y', 'zpos']].to_numpy() - target[['x', 'y', 'zpos']].to_numpy(float)
        delta -= np.rint(delta)
        radius = np.linalg.norm(delta, axis=1) * geom.box_size_kpc / (1 + target.z)
        edot = np.interp(stars.age_myr, bpass.age_myr, bpass.edot)
        emitting = ((stars['pop'].to_numpy() == 2) & (edot > 0)) | (
            (stars['pop'].to_numpy() == 3) & (calc.qlw_pop3_phot_s(stars.mstar.to_numpy()) > 0))
        emitting &= (stars.mstar.to_numpy() > 0) & (stars.formed_num.to_numpy() > 0)
        internal = emitting & (radius <= target.Rvir_kpc)
        result, _ = calc.process_one_target((target.to_dict(), stars, bpass, geom,
            1., np.array([target.Rvir_kpc]), directions, 32, False, True))
        result = result[0]
        assert np.isfinite(result['J21_mean_total']) and result['J21_mean_total'] >= 0
        records.append(dict(uid=int(target.uid), snap=int(target.snap),
            J21_local_total=result['J21_mean_total'], J21_local_pop2=result['J21_mean_pop2'],
            J21_local_pop3=result['J21_mean_pop3'],
            internal_luminous_rows=int(internal.sum()),
            minimum_luminous_distance_over_Rvir=float(np.min(radius[emitting] / target.Rvir_kpc))
                if emitting.any() else np.inf))
        if index % 30 == 0:
            print(f'root {uid}: {index + 1}/{len(iterator)} snapshots', flush=True)
    if smoke:
        print(json.dumps(records, indent=2), flush=True)
        return
    result = track.merge(pd.DataFrame(records), on=['uid', 'snap'], validate='one_to_one')
    path = root / f'corrected/root_uid{uid}.csv'
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix('.partial.csv')
    result.to_csv(temporary, index=False)
    temporary.replace(path)


def summarize(root):
    manifest = pd.read_csv(root / 'manifest.csv')
    config = json.loads((root / 'screen_config.json').read_text())
    timing = config['timing']
    start, end = timing['model_start_cosmic_Myr'], timing['endpoint_8000K_cosmic_Myr']
    tdyn = config['reference_tdyn_Myr']
    with h5py.File(SAFE / 'star_334267086_radius.h5') as f:
        cube_time = f['data/time'][:] * f.attrs['time_unit'] / MYR_S
    cube_z = age_to_redshift(cube_time * MYR_S, *config['cosmology'])
    results = []
    for row in manifest.itertuples():
        data = pd.read_csv(root / f'corrected/root_uid{row.halo_uid}.csv')
        t, j = data.cosmic_age_Gyr.to_numpy() * 1000, data.J21_local_total.to_numpy()
        assert t[0] <= start and t[-1] >= end and (np.diff(t) > 0).all()
        first = max(0, np.searchsorted(t, start, side='right') - 1)
        last = min(len(t), np.searchsorted(t, end, side='left') + 1)
        check = data.iloc[first:last]
        internal = bool((check.internal_luminous_rows > 0).any())
        margin = float(check.minimum_luminous_distance_over_Rvir.min())
        zeros = bool((check.J21_local_total <= 0).any())
        # Match the existing cube-redshift sampling and independent late history.
        sampled = interpolate_log_policy(cube_z, data.z, j, j[-1], np.finfo(float).tiny)
        sampled[cube_z > data.z.max()] = 0
        late = t > cube_time[-1]
        tt = np.r_[cube_time, t[late]]
        jj = np.r_[sampled, j[late]]
        exposure = float(time_above_threshold(tt, jj, [10.], start, end)[0])
        raw_exposure = float(time_above_threshold(t, j, [10.], start, end)[0])
        median_dt = float(np.median(np.diff(t[first:last])))
        clean = not internal and not zeros and margin >= 1.25
        results.append(dict(halo_uid=row.halo_uid, clean=clean,
            internal_luminous_sources=internal, minimum_distance_over_Rvir=margin,
            zero_J21_in_model_interval=zeros, exposure_ratio=exposure / tdyn,
            exposure_Myr=exposure, raw_exposure_ratio=raw_exposure / tdyn,
            shorter_than_snapshot_spacing=0 < exposure < median_dt,
            median_snapshot_spacing_Myr=median_dt,
            in_requested_range=.001 <= exposure / tdyn <= 1,
            max_J21=float(j[first:last].max())))
    audit = manifest.merge(pd.DataFrame(results), on='halo_uid', validate='one_to_one')
    audit.to_csv(root / 'corrected_candidate_audit.csv', index=False)
    eligible = audit[audit.clean & audit.in_requested_range].copy()
    eligible['exposure_decade'] = np.floor(np.log10(eligible.exposure_ratio)).astype(int)
    selected = []
    for _, group in eligible.groupby('exposure_decade'):
        group = group.sort_values('exposure_ratio')
        selected.extend(group.iloc[np.unique(np.round(np.linspace(0, len(group) - 1,
            min(4, len(group)))).astype(int))].halo_uid.to_list())
    chosen = eligible[eligible.halo_uid.isin(selected)].sort_values('exposure_ratio')
    chosen.to_csv(root / 'selected_middle_halos.csv', index=False)
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for flag, label, color in [(True, 'Pass conservative source audit', '#1976b8'),
                                (False, 'Rejected by source audit', '0.6')]:
        subset = audit[audit.clean == flag]
        ax.scatter(subset.exposure_ratio, subset.max_J21, label=label, color=color)
    for row in chosen.itertuples():
        ax.annotate(str(row.halo_uid), (row.exposure_ratio, row.max_J21),
                    xytext=(4, 5), textcoords='offset points', fontsize=7)
    ax.set_xscale('symlog', linthresh=.001)
    ax.set_yscale('log')
    ax.axvspan(.001, 1, alpha=.15, color='#d4aa31')
    ax.set(xlabel=r'$t(J_{21}>10)/t_{\rm dyn,ref}$', ylabel='Maximum local unshielded J21',
           title='Corrected radiation screening; metallicities not yet calculated')
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(root / 'candidate_exposure_screen.png', dpi=180)
    plt.close(fig)
    if len(chosen):
        fig, axes = plt.subplots(len(chosen), 1, figsize=(10, 2.7 * len(chosen)),
                                 squeeze=False, sharex=True, constrained_layout=True)
        for ax, row in zip(axes.flat, chosen.itertuples()):
            d = pd.read_csv(root / f'corrected/root_uid{row.halo_uid}.csv')
            t = d.cosmic_age_Gyr.to_numpy() * 1000
            j = d.J21_local_total.to_numpy()
            sampled = interpolate_log_policy(cube_z, d.z, j, j[-1], np.finfo(float).tiny)
            sampled[cube_z > d.z.max()] = 0
            late = t > cube_time[-1]
            ax.plot(t, j, '.', ms=3, color='0.5', label='Corrected snapshots')
            ax.plot(np.r_[cube_time, t[late]], np.r_[sampled, j[late]],
                    color='#1976b8', lw=1, label='Cube sampling plus late history')
            ax.axhline(10, ls=':', color='black', label='Diagnostic Jcrit=10')
            ax.set(yscale='log', xlim=(start, end), ylabel='J21',
                   title=f'Paper1 root UID {row.halo_uid}; exposure={row.exposure_ratio:.4g}' +
                   (' (shorter than snapshot spacing)' if row.shorter_than_snapshot_spacing else ''))
            ax.grid(alpha=.2)
        axes[0, 0].legend(fontsize=8)
        axes[-1, 0].set_xlabel('Cosmic time [Myr]')
        fig.savefig(root / 'selected_middle_histories.png', dpi=180)
        plt.close(fig)
    (root / 'SCREEN_COMPLETE.json').write_text(json.dumps(dict(
        candidates=len(audit), clean=int(audit.clean.sum()), selected=len(chosen),
        note='No metallicity results fabricated. Exposure shorter than snapshot spacing is interpolation-dependent.'), indent=2))
    print(audit[['halo_uid', 'clean', 'exposure_ratio', 'in_requested_range']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'calculate', 'summarize'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--screen', type=Path)
    parser.add_argument('--task', type=int)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.root, args.screen)
    elif args.action == 'calculate':
        calculate(args.root, args.task if args.task is not None else int(os.environ['SLURM_ARRAY_TASK_ID']), args.smoke)
    else:
        summarize(args.root)
