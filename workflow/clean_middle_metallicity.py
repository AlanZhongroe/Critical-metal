#!/usr/bin/env python3
"""Build unchanged gas cubes for audited environments; summarize matched grids."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import full_paper1_radiation as full
from plot_multi_halo_j21_metallicity_comparison import read_outcome

STAR = 334267086
SAFE = Path('/home/azhong/software_reproduce/yt_p2p/star_cubes_safe_save')


def build(root):
    config = json.loads((root / 'configuration.json').read_text())
    star = int(config['star_id'])
    screen = Path(config['screen_root'])
    chosen = pd.read_csv(root / 'selected_halos.csv')
    assert chosen.clean.all()
    if config.get('selection_scope', 'middle') == 'middle':
        assert chosen.in_requested_range.all()
    assert not chosen.internal_luminous_sources.any()
    assert (chosen.minimum_distance_over_Rvir >= 1.25).all()
    native = root / 'native_inputs'
    native.mkdir(exist_ok=False)
    shutil.copy2(root / 'selected_halos.csv', native / 'selected_halos.csv')
    (native / 'timing.json').write_text(json.dumps(config['timing'], indent=2))
    rows = []
    for index, row in enumerate(chosen.itertuples()):
        case = native / f'halo_uid{row.halo_uid}'
        case.mkdir()
        track = pd.read_csv(screen / f'corrected/root_uid{row.halo_uid}.csv')
        track['inside_grid'] = True
        track.to_csv(case / 'trajectory.csv', index=False)
        # Main-branch selection excludes loss of identity as a secondary progenitor.
        (case / 'merger_events.json').write_text('[]\n')
        def run(script, *args):
            with (case / 'build.log').open('a') as log:
                subprocess.run([sys.executable, str(root / 'code' / script), *map(str, args)],
                    stdout=log, stderr=subprocess.STDOUT, check=True)
        run('build_starcube_uid2116_no_extension.py', '--input-star-cubes', SAFE,
            '--output-star-cubes', case / 'unshielded', '--star-id', star,
            '--halo-uid', row.halo_uid, '--trajectory-csv', case / 'trajectory.csv',
            '--background-table', root / 'code/background.csv',
            '--beta-table', root / 'code/beta_box_per_snapshot.csv')
        with h5py.File(case / f'unshielded/star_{star}_radius.h5') as f:
            target = float(f.attrs['ASLOTH_target_cosmic_time_Myr'])
        run('apply_fixed_initial_self_shielding.py', '--source-cube-dir', case / 'unshielded',
            '--safe-save-dir', SAFE, '--output-cube-dir', case / 'star_cubes',
            '--star-id', star, '--halo-uid', row.halo_uid, '--alpha', 1.1,
            '--required-target-cosmic-time-myr', target)
        run('audit_uid2116_no_extension_cube.py', '--safe-save-dir', SAFE,
            '--unshielded-dir', case / 'unshielded', '--shielded-dir', case / 'star_cubes',
            '--star-id', star, '--halo-uid', row.halo_uid, '--output', case / 'audit.json')
        shutil.copy2(case / f'unshielded/star_{star}_uid{row.halo_uid}_history.csv',
                     case / 'radiation_history.csv')
        rows.append(dict(task_id=index, case=case.name, halo_uid=row.halo_uid, star_id=star,
            final_time_code=config['final_time_code'], audit_passed=True,
            reference_tdyn_Myr=config['reference_tdyn_Myr'],
            shorter_than_snapshot_spacing=row.shorter_than_snapshot_spacing))
        print(f'Native cube and shielding audited: {row.halo_uid}', flush=True)
    pd.DataFrame(rows).to_csv(native / 'manifest.csv', index=False)
    full.prepare(root / 'full_radiation', source=native,
                 beta_table=root / 'code/beta_box_per_snapshot.csv', star_id=star)
    manifest = pd.read_csv(root / 'full_radiation/manifest.csv').set_index('halo_uid')
    selection = chosen.set_index('halo_uid')
    # The selection exposure refers to 086; other stars have different time windows.
    if star == STAR:
        np.testing.assert_allclose(manifest.exposure_ratio, selection.loc[manifest.index].exposure_ratio,
                                   rtol=1e-8, atol=1e-10)
    assert (manifest.star_id == star).all()
    assert np.isfinite(manifest.exposure_ratio).all() and (manifest.exposure_ratio >= 0).all()
    # Preserve audits against the SAFE inputs alongside the companion-radiation audit.
    for row in chosen.itertuples():
        name = f'halo_uid{row.halo_uid}'
        shutil.copy2(native / name / 'audit.json', root / 'full_radiation' / name / 'safe_save_cube_audit.json')
    (root / 'BUILD_COMPLETE').write_text(f'All {len(chosen)} gas-cube and full-radiation audits passed.\n')


def summarize(root):
    star = int(json.loads((root / 'configuration.json').read_text())['star_id'])
    if not (root / 'BUILD_COMPLETE').exists():
        raise RuntimeError('Cube construction did not complete')
    model_root = root / 'full_radiation'
    manifest = pd.read_csv(model_root / 'manifest.csv')
    output = []
    expected_lz = {'-inf'} | {f'{x:.2f}' for x in np.linspace(-6, -3, 61)}
    for row in manifest.itertuples():
        case = model_root / row.case
        models = case / f'models_pc2/star_{star}'
        actual_lz = {p.stem.removeprefix('model_lZ_') for p in models.glob('model_lZ_*.h5')}
        if not (case / 'COMPLETE').exists() or actual_lz != expected_lz:
            raise RuntimeError(f'Incomplete metallicity grid: {case}')
        if not json.loads((case / 'late_radiation_smoke.json').read_text())['passed']:
            raise RuntimeError(f'Radiation injection test failed: {case}')
        outcome, lz = read_outcome(models)
        output.append(dict(halo_uid=row.halo_uid, outcome=outcome, critical_lZ=lz))
    result = manifest.merge(pd.DataFrame(output), on='halo_uid', validate='one_to_one')
    result.to_csv(root / 'metallicity_comparison.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, field, label in zip(axes, ['exposure_ratio', 'integral_J21_Myr'],
            [r'$t(J_{21}>10)/t_{\rm dyn,ref}$', r'$\int J_{21}\,dt$ [J21 Myr]']):
        for flag, marker, color, name in [(False, 'o', '#1976b8', 'Audited histories'),
                (True, '^', '#b47710', 'Exposure shorter than snapshot spacing')]:
            subset = result[result.shorter_than_snapshot_spacing == flag]
            y = np.where(subset.outcome == 'primordial', -6.3,
                np.where(subset.outcome == 'no collapse', -2.7, subset.critical_lZ))
            ax.scatter(subset[field], y, marker=marker, color=color, label=name)
            for (_, row), yy in zip(subset.iterrows(), y):
                ax.annotate(str(row.halo_uid), (row[field], yy), xytext=(3, 5),
                            textcoords='offset points', fontsize=7)
        if (result[field] > 0).all():
            ax.set_xscale('log')
        else:
            ax.set_xscale('symlog', linthresh=.001)
            ax.set_xlim(left=-.0001)
        ax.set(xlabel=label, ylabel=r'Critical $\log_{10}(Z/Z_\odot)$', ylim=(-6.5, -2.5))
        ax.set_yticks([-6.3, -6, -5, -4, -3, -2.7], ['Z=0', '<= -6', '-5', '-4', '-3', 'No collapse'])
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    positive = result.exposure_ratio[result.exposure_ratio > 0]
    if (result.exposure_ratio == 0).any():
        axes[0].set_xlim(-.0001, max(1., result.exposure_ratio.max()*2))
        axes[0].set_xticks([0, .001, .01, .1, 1], ['0', '0.001', '0.01', '0.1', '1'])
    elif len(positive):
        axes[0].set_xlim(min(.001, positive.min()/2), max(1., positive.max()*2))
    fig.suptitle(f'Star {star}: independently screened environments selected with star 086')
    for ext in ['png', 'pdf']:
        fig.savefig(root / f'j21_vs_metallicity_comparison.{ext}', dpi=200)
    plt.close(fig)
    (root / 'METALLICITY_COMPLETE').write_text('All selected grids verified and plotted.\n')
    print(result[['halo_uid', 'exposure_ratio', 'outcome']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['build', 'summarize'])
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    {'build': build, 'summarize': summarize}[args.action](args.root)
