#!/usr/bin/env python3
"""Stage background-only revisions of existing cubes; never submit models."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path('/cephfs/azhong/p2p_reproduce')
BACKGROUND = Path('/cephfs/azhong/asloth_ref/production_runs/paper1_20261006/analysis/j21_quadratic_background_20261022')
CAMPAIGNS = {
    'star086_original32': BASE/'paper1_range32_star334267086_20261014',
    'star090_original32': BASE/'paper1_range32_star334267090_20261016',
    'star090_additional6': BASE/'paper1_photon_band_star334267090_20261019/metallicity_star334267090',
}


def background(z):
    u = 1 + np.asarray(z)
    return 10**(2.119 - .1117*u - .002782*u*u)


def background_rate_factor(old_j, old_k, beta):
    """Retain measured conversion; use stored spectral factor where both are zero."""
    old_j, old_k, beta = np.broadcast_arrays(old_j, old_k, beta)
    if any(not np.isfinite(a).all() or (a < 0).any() for a in (old_j, old_k, beta)):
        raise ValueError('Background intensity, rate and beta must be finite and nonnegative')
    zero = old_j == 0
    if np.any(old_k[zero] != 0):
        raise ValueError('Nonzero background rate with zero intensity is inconsistent')
    factor = np.array(1.38e-12*beta, dtype=float, copy=True)
    np.divide(old_k, old_j, out=factor, where=~zero)
    return factor


def write_like(group, name, values, template):
    ds = group.create_dataset(name, data=values, compression='gzip')
    for k, v in template.attrs.items():
        ds.attrs[k] = v
    ds.attrs['background_source'] = str(BACKGROUND)
    return ds


def main(output, campaigns=None, make_plots=True):
    campaigns = CAMPAIGNS if campaigns is None else campaigns
    table = pd.read_csv(BACKGROUND/'background_history.csv')
    np.testing.assert_allclose(background(table.redshift), table.J21_background, rtol=1e-12)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, output/Path(__file__).name)
    shutil.copytree(BACKGROUND, output/'background_input')
    audits, histories = [], {}
    for label, source in campaigns.items():
        dest = output/label
        dest.mkdir()
        config = json.loads((source/'configuration.json').read_text())
        star = config['star_id']
        config.update(background_revision=str(BACKGROUND), parent_experiment=str(source),
                      status='CUBES_ONLY_REVIEW_BEFORE_SUBMIT')
        (dest/'configuration.json').write_text(json.dumps(config, indent=2)+'\n')
        full = dest/'full_radiation'
        full.mkdir()
        for name in ['manifest.csv', 'timing.json', 'selected_halos.csv']:
            shutil.copy2(source/'full_radiation'/name, full/name)
        manifest = pd.read_csv(full/'manifest.csv')
        for row in manifest.itertuples():
            old = source/'full_radiation'/row.case
            case = full/row.case
            case.mkdir()
            (case/'star_cubes').mkdir()
            for name in ['trajectory.csv', 'merger_events.json']:
                shutil.copy2(old/name, case/name)
            for kind in ['mass', 'radius']:
                name = f'star_{star}_{kind}.h5'
                shutil.copy2(old/'star_cubes'/name, case/'star_cubes'/name)
            name = f'star_{star}_radius.h5'
            with h5py.File(case/'star_cubes'/name, 'r+') as f:
                d = f['data']
                z = d['redshift_from_time'][:]
                old_j = d['J21_background_Agarwal'][:]
                old_k = d['H2_p0_dissociation_rate_background_Agarwal'][:]
                # Preserve the old effective conversion exactly, including its interpolation.
                factor = background_rate_factor(old_j, old_k, d['beta_background_Agarwal'][:])
                new_j = np.broadcast_to(background(z)[:, None], old_j.shape)
                new_k = factor*new_j
                local_key = f'H2_p0_dissociation_rate_FOGGIE_uid{row.halo_uid}'
                orig = d['H2_p0_dissociation_rate_safe_save_original'][:]
                local = d[local_key][:]
                shielded = d[local_key+'_fixed_initial_shielded'][:]
                np.testing.assert_allclose(d['H2_p0_dissociation_rate'][:], orig+old_k+shielded, rtol=1e-12)
                changed = set()
                for key in list(d):
                    if key == 'J21_background_Agarwal': values = new_j
                    elif key.startswith('J21_total_') and key.endswith('_plus_Agarwal'):
                        values = d[f'J21_FOGGIE_uid{row.halo_uid}_local'][:] + new_j
                    elif key == 'H2_p0_dissociation_rate_background_Agarwal': values = new_k
                    elif key == 'H2_p0_dissociation_rate' or (key.startswith('H2_p0_dissociation_rate_total_') and key.endswith('_fixed_initial_shielded')):
                        values = orig+new_k+shielded
                    elif key.startswith('H2_p0_dissociation_rate_total_') and key.endswith('_plus_Agarwal'):
                        values = orig+new_k+local
                    else: continue
                    d[key][...] = values
                    d[key].attrs['background_source'] = str(BACKGROUND)
                    d[key].attrs['operation'] = 'Quadratic background replacement; legacy Agarwal names are compatibility aliases, not the old background'
                    changed.add(key)
                write_like(d, 'J21_background_quadratic', new_j, d['J21_background_Agarwal'])
                write_like(d, 'H2_p0_dissociation_rate_background_quadratic', new_k, d['H2_p0_dissociation_rate_background_Agarwal'])
                f.attrs['background_revision'] = str(BACKGROUND)
                f.attrs['background_rate_policy'] = 'Preserve old effective kH2/J21 where positive; zero/zero uses 1.38e-12 times stored beta; fixed at gas endpoint for late radiation; background unshielded'
                with h5py.File(old/'star_cubes'/name) as original:
                    for key in original['data']:
                        if key not in changed:
                            np.testing.assert_array_equal(original['data'][key][:], d[key][:])
                assert np.all(np.isfinite(d['H2_p0_dissociation_rate'][:]))
                assert np.all(d['H2_p0_dissociation_rate'][:] >= 0)
            shutil.copy2(old/'full_radiation.h5', case/'full_radiation.h5')
            with h5py.File(case/'full_radiation.h5', 'r+') as rf:
                g = rf['paper1_full_radiation']
                times, redshift, jlocal = (g[k][:] for k in ['cosmic_time_Myr', 'redshift', 'J21_local'])
                n = len(z)
                np.testing.assert_allclose(redshift[:n], z, atol=1e-10)
                old_full_j = np.concatenate([old_j, np.repeat(old_j[-1:], len(times)-n, axis=0)])
                old_full_k = np.concatenate([old_k, np.repeat(old_k[-1:], len(times)-n, axis=0)])
                factors = np.concatenate([factor, np.repeat(factor[-1:], len(times)-n, axis=0)])
                new_full_k = factors*background(redshift)[:, None]
                before = g['active_kH2_s-1'][:]
                after = before-old_full_k+new_full_k
                np.testing.assert_allclose(after[:n], orig+new_k+shielded, rtol=1e-12)
                assert np.all(after >= 0) and np.isfinite(after).all()
                g['active_kH2_s-1'][...] = after
                g.create_dataset('J21_background_quadratic', data=background(redshift))
                g.create_dataset('J21_background_previous', data=old_full_j[:, 0])
                g.create_dataset('kH2_background_quadratic_s-1', data=new_full_k, compression='gzip')
                g.attrs['late_policy'] = 'Original/local profiles and fixed shielding unchanged; background evolves with quadratic J21(z); late effective kH2/J21 held at gas boundary'
                g.attrs['background_source'] = str(BACKGROUND)
            h = pd.DataFrame(dict(cosmic_time_Myr=times, redshift=redshift,
                J21_FOGGIE_local=jlocal, J21_background_old=old_full_j[:, 0],
                J21_background_new=background(redshift), J21_total_old=jlocal+old_full_j[:, 0],
                J21_total_new=jlocal+background(redshift)))
            h.to_csv(case/'radiation_history.csv', index=False)
            histories.setdefault(star, []).append((int(row.halo_uid), h, config['timing']))
            audit = dict(star_id=star, halo_uid=int(row.halo_uid), campaign=label,
                unchanged_gas_time_local_shielding=True, passed=True,
                zero_old_background_rows=int(np.count_nonzero(np.all(old_j == 0, axis=1))),
                zero_background_policy='kH2_new=1.38e-12*stored_beta*J21_quadratic; no division by zero',
                native_z_min=float(z.min()), native_z_max=float(z.max()),
                radiation_z_min=float(redshift.min()), source=str(old), output=str(case))
            (case/'background_replacement_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
            audits.append(audit)
        print(f'{label}: {len(manifest)} cubes revised and audited', flush=True)
    pd.DataFrame(audits).to_csv(output/'cube_manifest.csv', index=False)
    if not make_plots:
        (output/'provenance.json').write_text(json.dumps(dict(
            background_source=str(BACKGROUND),
            background_csv_sha256=hashlib.sha256((BACKGROUND/'background_history.csv').read_bytes()).hexdigest(),
            campaigns={k:str(v) for k,v in campaigns.items()}, count=len(audits),
            policy='Replace background only; preserve effective kH2/J21, gas/time/local/shielding; evolve late background',
            jobs_submitted=False), indent=2)+'\n')
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for i, (star, entries) in enumerate(sorted(histories.items())):
        ax, totals = axes[i]
        _, h, timing = entries[0]
        mask = (h.cosmic_time_Myr >= timing['model_start_cosmic_Myr']) & (h.cosmic_time_Myr <= timing['endpoint_8000K_cosmic_Myr'])
        ref = h[mask]
        ax.plot(ref.redshift, ref.J21_background_old, '--', color='#1976b8', label='Previous background (including late hold)')
        ax.plot(ref.redshift, ref.J21_background_new, color='#a53c30', label='New quadratic background')
        for uid, h, timing in entries:
            m = (h.cosmic_time_Myr >= timing['model_start_cosmic_Myr']) & (h.cosmic_time_Myr <= timing['endpoint_8000K_cosmic_Myr'])
            totals.plot(h.redshift[m], h.J21_total_new[m], color='#a53c30', alpha=.25, lw=.7)
        totals.plot(ref.redshift, ref.J21_background_new, color='black', lw=2, label='New background')
        totals.plot([], [], color='#a53c30', label=f'New local + background: all {len(entries)} environments')
        for a in [ax, totals]:
            a.set(yscale='log', xlabel='Redshift', ylabel=r'$J_{21}$', title=f'Star {star}')
            a.invert_xaxis(); a.grid(alpha=.2); a.legend(fontsize=8)
        fig2, aa = plt.subplots(int(np.ceil(len(entries)/4)), 4, figsize=(16, 2.6*np.ceil(len(entries)/4)), constrained_layout=True)
        for a in aa.flat: a.set_visible(False)
        for a, (uid, h, timing) in zip(aa.flat, entries):
            a.set_visible(True)
            m = (h.cosmic_time_Myr >= timing['model_start_cosmic_Myr']) & (h.cosmic_time_Myr <= timing['endpoint_8000K_cosmic_Myr'])
            for key, style, color, label2 in [('J21_total_old','--','#1976b8','Old total'), ('J21_total_new','-','#a53c30','New total'), ('J21_background_new',':','black','New background')]:
                a.plot(h.redshift[m], h[key][m], ls=style, color=color, lw=1, label=label2)
            a.set(yscale='log', xlabel='Redshift', ylabel='J21', title=f'Halo {uid}'); a.invert_xaxis(); a.grid(alpha=.2)
        aa.flat[0].legend(fontsize=7)
        for ext in ['png','pdf']: fig2.savefig(output/f'star{star}_all_halo_histories.{ext}', dpi=160)
        plt.close(fig2)
    for ext in ['png', 'pdf']: fig.savefig(output/f'background_revision_comparison.{ext}', dpi=180)
    plt.close(fig)
    (output/'MEMO.md').write_text('''# Quadratic background revision: review stage

70 cubes: original 32 environments for 086 and original 32 plus six for 090.
No metallicity jobs submitted. Previous cubes and results unchanged.
J21_bg(z) = 10**(2.119 - 0.1117*(1+z) - 0.002782*(1+z)**2).
The formula is checked against all 211 supplied background samples and evaluated
at the actual cube/radiation redshifts. This is not a local-source recalculation.
The input memo does not establish a literature calibration or spectral convention.

Only added background intensity/rates and dependent totals change. Safe-save
original rates, gas arrays, time grids, local rates, beta arrays, fixed initial
local shielding and model endpoint configurations are preserved. Each native
unchanged dataset is compared exactly to its old counterpart. Mass cubes are
copied without editing. Existing Agarwal dataset names are compatibility aliases
for the revised background; explicit quadratic datasets are also provided.

Conversion preserves each old effective kH2_bg/J21_bg factor exactly, avoiding
changes to legacy beta/interpolation choices in this background-only test.
It is not a new validation of the spectrum or beta convention. Beyond the native
gas endpoint, this conversion factor is held at its last native value, while
the NEW J21 background evolves with redshift instead of being held constant.
The full-radiation companion is updated as well as the cube; the established
boundary-anchored adapter can read its active rates. No gas rows were added.
Background is not shielded; only the unchanged local component is shielded.
The sum shown in plots is incident external local + background, not the original
safe-save radiation (which has no unique scalar J21 conversion).

Model intervals remain 192.310..620.880 Myr for 086 and 179.310..492.520 Myr for
090. Each history CSV includes the full radiation grid; plots show model windows.
Local photon-exposure x coordinates are unchanged, but the previously fitted
metallicity results are OLD-background results, not predictions for these cubes.
Do not reuse old metallicity results as outcomes of this revision.
''')
    (output/'provenance.json').write_text(json.dumps(dict(background_source=str(BACKGROUND),
        background_csv_sha256=hashlib.sha256((BACKGROUND/'background_history.csv').read_bytes()).hexdigest(),
        campaigns={k:str(v) for k,v in CAMPAIGNS.items()}, count=len(audits),
        jobs_submitted=False), indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    main(p.parse_args().output)
