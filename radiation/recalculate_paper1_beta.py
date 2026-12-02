#!/usr/bin/env python3
"""Stage full Paper1 beta tables without modifying any active model inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src/local_j21_iteration'))
import compute_beta_box_per_snapshot as legacy
import J21_radial_profile_iter as radiation

PRODUCTION = Path('/cephfs/azhong/asloth_ref/production_runs/paper1_20261006')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def spectral_moments(wavelength, lnu, exact_edges):
    energy = legacy.lambda_ang_to_ev(wavelength)
    order = np.argsort(energy)
    energy, spectra = energy[order], np.atleast_2d(lnu)[:, order]
    if energy[0] > 11.2 or energy[-1] < 13.6:
        raise ValueError('Spectrum does not bracket the LW band')
    mask = (energy >= 11.2) & (energy <= 13.6)
    grid = np.unique(np.r_[11.2, energy[mask], 13.6]) if exact_edges else energy[mask]
    band, edge = [], []
    for spectrum in spectra:
        band.append(np.trapezoid(np.interp(grid, energy, spectrum), grid) / np.ptp(grid))
        edge.append(np.interp(13.6, energy, spectrum))
    return np.asarray(band), np.asarray(edge)


def age_indices(ages, grid):
    edges = legacy.build_age_bin_edges(grid)
    return np.clip(np.digitize(np.clip(ages, edges[0] + 1e-12, edges[-1] - 1e-12), edges) - 1,
                   0, len(grid) - 1)


def calculate(output):
    if output.exists():
        raise FileExistsError(output)
    old_table = ROOT / 'background/beta_box_per_snapshot.csv'
    archived_table = Path('/cephfs/azhong/p2p_reproduce/paper1_clean_middle_star334267086_20261013/code/beta_box_per_snapshot.csv')
    protected = {str(p): sha256(p) for p in [old_table, archived_table]}
    metadata = json.loads((PRODUCTION / 'metadata.json').read_text())
    scales = np.asarray(metadata['scales'])
    pop3_lam, pop3_ages, pop3_spectra = legacy.read_pop3_txt(legacy.POP3_TXT)
    with h5py.File(legacy.BPASS_H5) as f:
        raw_units = f['spectra'].attrs['units'].decode()
        if raw_units != 'L\u2609/Hz':
            raise ValueError(f'Unexpected BPASS spectrum units: {raw_units}')
        lam = f['wavelengths'][:]
        pop2_ages = f['ages'][:] * 1000
        pop2_spectra = f['spectra'][1, :, :]
        pop2_z = float(f['metallicities'][1])
    pop3_on_common = np.array([np.interp(lam, pop3_lam, row, left=0, right=0)
                              for row in pop3_spectra])
    # Only shapes are used here; each is normalized to the current calculator's
    # LW luminosity below, so unknown SSP mass normalization cancels.
    factor_correct = (lam * 1e-8)**2 / legacy.C_CGS / 1e-8
    factor_legacy = (lam * 1e-8)**2 / legacy.C_CGS * 1e-8
    mean2, edge2 = spectral_moments(lam, pop2_spectra, True)
    mean3, edge3 = spectral_moments(lam, pop3_on_common * factor_correct, True)
    oldmean2, oldedge2 = spectral_moments(lam, pop2_spectra * factor_legacy, False)
    oldmean3, oldedge3 = spectral_moments(lam, pop3_on_common * factor_legacy, False)
    if np.any(mean2 <= 0) or np.any(mean3 <= 0):
        raise ValueError('Nonpositive template band luminosity')
    edot = radiation.read_bpass_edot_table(str(PRODUCTION / 'age_edot.csv'))
    result, historical = [], []
    with h5py.File(PRODUCTION / 'sources/all.h5') as source:
        if not source.attrs.get('complete', False):
            raise RuntimeError('Incomplete Paper1 source catalogue')
        for key in sorted(source):
            snap = int(key.split('_')[1])
            g = source[key]
            pop, age, mass, count = [g[k][:].astype(float) for k in ['pop', 'age_myr', 'mstar', 'formed_num']]
            if not all(np.isfinite(a).all() for a in [pop, age, mass, count]):
                raise ValueError(f'Nonfinite sources at {snap}')
            if (mass < 0).any() or (count < 0).any() or (age < 0).any():
                raise ValueError(f'Negative source property at {snap}')
            redshift = float(1 / scales[snap] - 1)
            np.testing.assert_allclose(g['z'][:], redshift, rtol=0, atol=1e-5)
            n2, n3 = pop == 2, pop == 3
            if not (n2 | n3).all():
                raise ValueError('Unknown stellar population')
            i2, i3 = age_indices(age[n2], pop2_ages), age_indices(age[n3], pop3_ages)
            w2, w3 = mass[n2] * count[n2], mass[n3] * count[n3]
            lw2 = np.interp(age[n2], edot.age_myr, edot.edot) * w2 / 1e6
            lw3 = radiation.qlw_pop3_phot_s(mass[n3]) * count[n3] * radiation.HNU_AVG
            lnu2 = np.sum(lw2 / radiation.DNU_LW * edge2[i2] / mean2[i2])
            lnu3 = np.sum(lw3 / radiation.DNU_LW * edge3[i3] / mean3[i3])
            total_lw = float(lw2.sum() + lw3.sum())
            edge = float(lnu2 + lnu3)
            if edge <= 0:
                raise ValueError(f'No spectral reference luminosity at snapshot {snap}')
            beta = total_lw / radiation.DNU_LW / edge
            common = dict(snap=snap, z_mean=redshift, n_alive=len(pop), n_pop2=int(n2.sum()), n_pop3=int(n3.sum()))
            result.append(dict(**common, beta_box=beta, Lnu_136_total_erg_s_Hz=edge,
                LW_luminosity_total_erg_s=total_lw, LW_pop2_erg_s=float(lw2.sum()),
                LW_pop3_erg_s=float(lw3.sum()),
                beta_pop2=float(lw2.sum() / radiation.DNU_LW / lnu2) if lnu2 > 0 else np.nan,
                beta_pop3=float(lw3.sum() / radiation.DNU_LW / lnu3) if lnu3 > 0 else np.nan,
                n_pop2_age_below_template=int((age[n2] < pop2_ages.min()).sum()),
                n_pop3_age_above_template=int((age[n3] > pop3_ages.max()).sum()),
                pop3_LW_fraction_age_above_template=float(lw3[age[n3] > pop3_ages.max()].sum()/total_lw)))
            legacy_mean = np.sum(w2 * oldmean2[i2]) + np.sum(w3 * oldmean3[i3])
            legacy_edge = np.sum(w2 * oldedge2[i2]) + np.sum(w3 * oldedge3[i3])
            historical.append(dict(**common, beta_box=float(legacy_mean / legacy_edge),
                legacy_reference_amplitude=float(legacy_edge)))
    data, comparison = pd.DataFrame(result), pd.DataFrame(historical)
    if data.snap.iloc[-1] != len(scales) - 1 or not np.isfinite(data.beta_box).all():
        raise RuntimeError('Incomplete or invalid beta history')
    assert (data.beta_box > 0).all()
    np.testing.assert_allclose(data.beta_box * data.Lnu_136_total_erg_s_Hz * radiation.DNU_LW,
                               data.LW_luminosity_total_erg_s, rtol=1e-12)
    output.mkdir(parents=True)
    data.to_csv(output / 'beta_box_per_snapshot.csv', index=False)
    comparison.to_csv(output / 'beta_box_legacy_prescription.csv', index=False)
    old = pd.read_csv(old_table).sort_values('z_mean')
    compare = data[['snap', 'z_mean', 'beta_box']].copy()
    compare['beta_legacy_on_paper1'] = comparison.beta_box
    compare['beta_old_table_interpolated_or_held'] = np.interp(compare.z_mean, old.z_mean, old.beta_box)
    compare.to_csv(output / 'beta_comparison.csv', index=False)
    for path, checksum in protected.items():
        if sha256(path) != checksum:
            raise RuntimeError(f'Protected input changed: {path}')
    inputs = [Path(__file__), ROOT / 'compute_beta_box_per_snapshot.py',
              ROOT / 'src/local_j21_iteration/J21_radial_profile_iter.py',
              Path(legacy.POP3_TXT), Path(legacy.BPASS_H5), PRODUCTION / 'sources/all.h5',
              PRODUCTION / 'age_edot.csv', PRODUCTION / 'metadata.json']
    provenance = dict(status='STAGED ONLY; not connected to any metallicity pipeline',
        hashes={str(p): sha256(p) for p in inputs}, protected_inputs_unchanged=protected,
        snapshots=len(data), first_snap=int(data.snap.iloc[0]), last_snap=int(data.snap.iloc[-1]),
        z_min=float(data.z_mean.min()), z_max=float(data.z_mean.max()),
        beta_at_last_snapshot=float(data.beta_box.iloc[-1]),
        pop2_template_metallicity_log10_solar=pop2_z,
        pop3_template_age_range_Myr=[float(pop3_ages.min()), float(pop3_ages.max())],
        method='Box integrated; nearest-template-age spectral shapes; PopII LW normalization from age_edot and PopIII from nonlinear QLW; beta=<Lnu_LW>/Lnu_13.6; exact LW endpoints',
        warnings=['Not local distance-weighted beta', 'Template ages clamped; counts and luminosity fractions saved',
            'Not a new PopIII mass-resolved spectral library',
            'Current J21 calculator uses band-average luminosity; verify normalization convention before applying beta to kH2',
            'Legacy table retained for method comparison only; BPASS unit treatment is not corrected there'])
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2))
    shutil.copy2(__file__, output / Path(__file__).name)
    print(data[['snap', 'z_mean', 'beta_box']].tail().to_string(index=False))
    print(f'Staged {len(data)} rows; active input tables unchanged.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    calculate(parser.parse_args().output_dir)
