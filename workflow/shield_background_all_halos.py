#!/usr/bin/env python3
"""Matched fixed-initial background shielding for all covered halo/star pairs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

BASE = Path('/cephfs/azhong/p2p_reproduce')
SOURCE = BASE/'paper1_all7_no_native_LW_20261108'
CONTROL = BASE/'paper1_all7_background_fixed_shielding_20261114'
CODE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(root):
    with (SOURCE/'tasks.csv').open() as f:
        tasks = list(csv.DictReader(f))
    audit = json.loads((SOURCE/'completion_audit.json').read_text())
    assert audit['completed'] == audit['expected'] == len(tasks) == 243 and not audit['failures']
    pairs = {(int(r['star_id']), int(r['halo_uid'])) for r in tasks}
    assert len(pairs) == 243 and len({u for s,u in pairs if u}) == 38
    expected = {334267081:33,334267082:33,334267086:33,334267090:39,
                334267093:39,334267099:33,334267102:33}
    assert {s:sum(int(r['star_id'])==s for r in tasks) for s in expected} == expected
    for r in tasks:
        r['source_case'] = r['output']
        r['output'] = str(root/f"cases/star{r['star_id']}_halo{r['halo_uid']}")
        assert (Path(r['source_case'])/'COMPLETE').exists()
    root.mkdir(parents=True, exist_ok=False)
    for name in ['code','logs','cases']:
        (root/name).mkdir()
    for p in CODE.glob('*.py'):
        shutil.copy2(p, root/'code'/p.name)
    with (root/'tasks.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(tasks[0]))
        writer.writeheader(); writer.writerows(tasks)
    shutil.copy2(SOURCE/'metallicity_results.csv', root/'unshielded_background_results.csv')
    shutil.copy2(SOURCE/'original_plot_data.csv', root/'exposure_reference.csv')
    (root/'code_hashes.json').write_text(json.dumps({p.name:sha(p) for p in (root/'code').glob('*.py')}, indent=2))
    (root/'MEMO.md').write_text('''# All selected halos with fixed-initial-shielded background

Source: completed native-LW-removal campaign paper1_all7_no_native_LW_20261108.
New active kH2(t,r) = unchanged shielded local FOGGIE kH2(t,r)
                   + initial safe-save f_shield(r) * quadratic background kH2(t,r).
Native H2 dissociation remains absent. Native atomic heating/ionization remains.
Local amplitude is1, NOT50. Local shielding is not applied twice.
Same frozen beta convention, incident J21, gas/initial chemistry/metals, mass,
time grids and saved PC1 8000K final_time. No extra radiation extrapolation.
Shield background at gas-cube times AND full late radiation times.
Re-use existing row0 H2-column/temperature WG11 alpha1.1 factor, no iteration.
Internal Grackle H2_self_shielding=0; PC2 H2 chemistry/cooling enabled.
This is a fixed radial-profile sensitivity test, not angular radiative transfer.

38 distinct halo histories;236 covered pairs plus7 background-only controls.
090/093 have38 histories;081/082/086/099/102 have32 because six histories end
before their model endpoints. No extrapolation added to create missing pairs.
All243 grids freshly run, including controls:15066 models. Grid None plus61
enriched metallicities [Z]=-6..-3 at0.05dex. None preserves native metals and is
not explicit zero metallicity. Criterion max(Mgas/M_BE)>=1, censored limits kept.

Build checks exact unchanged fields and mass hashes, early/late rate identities,
nonnegativity, and background-only agreement with previous shielded cubes.
All-case model smoke checks gate the array.64GB,4CPUs per grid,4 independent
single-threaded metallicity workers with private logs/outputs;2 grids concurrent.
Finalizer audits every model then produces matched seven-star exposure plots,
threshold tables and a background-only comparison. Incident LOCAL exposure is
unchanged by shielding and is not an absorbed-photon count. END/FAIL email enabled.
No source outputs modified. Raw unshielded rate diagnostics intentionally kept.
''')


def assert_rate_roundoff_equal(actual, expected):
    """Allow float64 arithmetic roundoff, but no absolute floor for small rates."""
    import numpy as np
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    np.testing.assert_allclose(actual, expected, rtol=32*np.finfo(float).eps,
                               atol=0, equal_nan=False)


def recover_local_rate(before, background, cube_local, j21_local, removed_native,
                       background_only=False):
    """Prefer saved components; bound cancellation errors in late-time subtraction."""
    import numpy as np
    residual = before - background
    tolerance = (1e-12 * np.maximum(np.abs(before), np.abs(background)) + 1e-30
                 + 64 * np.finfo(float).eps * np.abs(removed_native))
    assert np.isfinite(residual).all() and np.isfinite(tolerance).all()
    assert (residual >= -tolerance).all(), 'Significant negative reconstructed local rate'
    assert (np.abs(residual[:len(cube_local)] - cube_local)
            <= tolerance[:len(cube_local)]).all(), 'Stored local component disagrees'
    zero = np.asarray(j21_local) == 0
    assert zero.shape == (len(before),)
    if background_only:
        assert zero.all() and not np.any(cube_local), 'Nonzero local field in control'
    assert (np.abs(residual[zero]) <= tolerance[zero]).all(), 'Rate without local intensity'
    recovered = np.maximum(residual, 0)
    recovered[zero] = 0
    recovered[:len(cube_local)] = cube_local
    assert np.isfinite(recovered).all() and (recovered >= 0).all()
    return recovered, tolerance, float(np.max(np.abs(recovered - residual)))


def build_case(row):
    import h5py
    import numpy as np
    source, case = Path(row.source_case), Path(row.output)
    amplitude = float(getattr(row, 'local_amplitude', 1.0))
    assert np.isfinite(amplitude) and amplitude > 0
    case.mkdir(exist_ok=False)
    shutil.copytree(source/'star_cubes',case/'star_cubes')
    for name in ['full_radiation.h5','radiation_history.csv']:
        shutil.copy2(source/name,case/name)
    radius=f'star_cubes/star_{row.star_id}_radius.h5'
    with h5py.File(case/radius,'r+') as f:
        d=f['data'];factor=d['H2_self_shielding_factor_fixed_initial_safe_save'][:]
        assert np.isfinite(factor).all() and ((factor>0)&(factor<=1)).all()
        assert not np.any(d['H2_p0_dissociation_rate_safe_save_original'][:])
        keys=[k for k in d if k.startswith('H2_p0_dissociation_rate_FOGGIE_') and k.endswith('_fixed_initial_shielded')]
        assert len(keys)==1
        local=d[keys[0]][:];bg=d['H2_p0_dissociation_rate_background_quadratic'][:]
        np.testing.assert_allclose(d['H2_p0_dissociation_rate'][:],bg+local,rtol=1e-12,atol=1e-30)
        np.testing.assert_allclose(local,d[keys[0].removesuffix('_fixed_initial_shielded')][:]*factor,rtol=1e-12,atol=1e-30)
        active=amplitude*local+bg*factor
        changed=['H2_p0_dissociation_rate']+[k for k in d if k.startswith('H2_p0_dissociation_rate_total_') and k.endswith('_fixed_initial_shielded')]
        for k in changed:
            d[k][...]=active
            d[k].attrs['operation']=f'{amplitude:g} times shielded local FOGGIE + fixed-initial-shielded quadratic background; native LW absent'
        if amplitude != 1:
            local_key=keys[0].removesuffix('_fixed_initial_shielded')
            for k in [keys[0],local_key]:
                d[k][...]=d[k][:]*amplitude
                changed.append(k)
            jkeys=[k for k in d if k.startswith('J21_FOGGIE_') and k.endswith('_local')]
            assert len(jkeys)==1
            d[jkeys[0]][...]=d[jkeys[0]][:]*amplitude
            changed.extend(jkeys)
            for k in d:
                if k.startswith('J21_total_'):
                    d[k][...]=d['J21_background_quadratic'][:]+d[jkeys[0]][:]
                    changed.append(k)
                elif k.startswith('H2_p0_dissociation_rate_total_') and not k.endswith('_fixed_initial_shielded'):
                    d[k][...]=bg+d[local_key][:]
                    changed.append(k)
        f.attrs['local_LW_amplitude']=amplitude
        k='H2_p0_dissociation_rate_background_quadratic_fixed_initial_shielded'
        d.create_dataset(k,data=bg*factor,compression='gzip').attrs['units']='1/s'
        f.attrs['ASLOTH_self_shielding_applied_component']='Local FOGGIE and quadratic background, each once'
        with h5py.File(source/radius) as old:
            for k in old['data']:
                if k not in changed: np.testing.assert_array_equal(d[k][:],old['data'][k][:])
    with h5py.File(case/'full_radiation.h5','r+') as f:
        g=f['paper1_full_radiation'];before=g['active_kH2_s-1'][:];b=g['kH2_background_quadratic_s-1'][:]
        local_full,tolerance,max_correction=recover_local_rate(
            before,b,local,g['J21_local'][:],f['removed_native_kH2_s-1'][:],
            background_only=int(row.halo_uid)==0)
        after=amplitude*local_full+b*factor
        # These backgrounds were evaluated independently on the two grids.
        assert_rate_roundoff_equal(b[:len(bg)],bg)
        assert_rate_roundoff_equal(after[:len(bg)],active)
        if int(row.halo_uid)==0:
            np.testing.assert_array_equal(after,b*factor)
        assert np.isfinite(after).all() and (after>=0).all()
        if amplitude == 1: assert (after<=before+tolerance).all()
        g['active_kH2_s-1'][...]=after
        if amplitude != 1:
            g['J21_local'][...]=g['J21_local'][:]*amplitude
        g.create_dataset('kH2_background_quadratic_fixed_initial_shielded_s-1',data=b*factor,compression='gzip')
        g.attrs['background_shielding_policy']='Stored fixed-initial profile at all early and late times; local shielding unchanged'
        g.attrs['local_LW_amplitude']=amplitude
        with h5py.File(source/'full_radiation.h5') as old:
            for k in old['paper1_full_radiation']:
                if k=='J21_local': np.testing.assert_array_equal(g[k][:],old['paper1_full_radiation'][k][:]*amplitude)
                elif k!='active_kH2_s-1': np.testing.assert_array_equal(g[k][:],old['paper1_full_radiation'][k][:])
        if amplitude != 1:
            import pandas as pd
            history=pd.DataFrame(dict(cosmic_time_Myr=g['cosmic_time_Myr'][:],redshift=g['redshift'][:],
                                     J21_FOGGIE_local=g['J21_local'][:],J21_background_new=g['J21_background_quadratic'][:]))
            history['J21_total_new']=history.J21_FOGGIE_local+history.J21_background_new
            history.to_csv(case/'radiation_history.csv',index=False)
    mass=f'star_cubes/star_{row.star_id}_mass.h5'
    assert sha(case/mass)==sha(source/mass)
    if row.halo_uid==0:
        assert not np.any(local)
        previous=CONTROL/f'cases/star{row.star_id}_halo0'
        with h5py.File(previous/radius) as f:
            np.testing.assert_allclose(active,f['data/H2_p0_dissociation_rate'][:],rtol=1e-12,atol=1e-30)
        with h5py.File(previous/'full_radiation.h5') as f:
            np.testing.assert_allclose(after,f['paper1_full_radiation/active_kH2_s-1'][:],rtol=1e-11,atol=1e-28)
    audit=dict(star_id=int(row.star_id),halo_uid=int(row.halo_uid),passed=True,
               factor_min=float(factor.min()),factor_max=float(factor.max()),
               source_radius_sha256=sha(source/radius),source_full_sha256=sha(source/'full_radiation.h5'),
               local_amplitude=amplitude,gas_time_shielding_unchanged=True,
               max_local_reconstruction_correction_s_1=max_correction,
               local_rate_J21_unchanged=amplitude==1,background_shielded_early_late=True)
    (case/'construction_audit.json').write_text(json.dumps(audit,indent=2))
    print('Built',case.name,flush=True)
    return audit


def build(root):
    import pandas as pd
    import unittest
    from test_shielded_local_recovery import LocalRecoveryTests
    result=unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(LocalRecoveryTests))
    assert result.wasSuccessful(), 'Local-rate regression checks failed'
    audits=[build_case(r) for r in pd.read_csv(root/'tasks.csv').itertuples()]
    pd.DataFrame(audits).to_csv(root/'construction_audit.csv',index=False)
    (root/'BUILD_COMPLETE').touch()


def finalize(root):
    import pandas as pd
    from submit_quadratic_background_grid import stage
    stage(root,'finalize')
    old=pd.read_csv(root/'unshielded_background_results.csv')
    new=pd.read_csv(root/'metallicity_results.csv')
    comparison=old.merge(new,on=['star_id','halo_uid'],suffixes=('_old','_new'),validate='one_to_one')
    assert len(comparison)==243
    exposure=pd.read_csv(root/'exposure_reference.csv')[['star_id','halo_uid','photon_exposure_cm2_sr']]
    comparison=comparison.merge(exposure,on=['star_id','halo_uid'],how='left',validate='one_to_one')
    assert comparison[comparison.halo_uid!=0].photon_exposure_cm2_sr.notna().all()
    comparison.to_csv(root/'matched_background_shielding_comparison.csv',index=False)
    comparison[comparison.halo_uid==0].to_csv(root/'background_only_comparison.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,2,figsize=(12,15),constrained_layout=True)
    for ax,(star,group) in zip(axes.flat,comparison.groupby('star_id')):
        for suffix,color,marker,label in [('old','#777777','o','Unshielded background'),('new','#0072B2','s','Shielded background')]:
            for r in group.itertuples():
                outcome=getattr(r,'outcome_'+suffix);limit=bool(getattr(r,'lower_grid_limit_'+suffix))
                y=-6.35 if outcome=='primordial' else (-3 if outcome=='no_collapse' else getattr(r,'critical_lZ_'+suffix))
                if r.halo_uid==0:
                    ax.axhline(y,color=color,ls='--',lw=1)
                    ax.text(.02,.94 if suffix=='old' else .86,
                            'BG '+('old: ' if suffix=='old' else 'new: ')+('native-metal collapse' if outcome=='primordial' else ('> -3' if outcome=='no_collapse' else ('<= -6' if limit else f'{y:.2f}'))),
                            transform=ax.transAxes,color=color,fontsize=7)
                elif limit or outcome=='no_collapse':
                    ax.errorbar(r.photon_exposure_cm2_sr,y,yerr=.12,uplims=limit,lolims=outcome=='no_collapse',fmt=marker,color=color,mfc='white',ms=4)
                else: ax.scatter(r.photon_exposure_cm2_sr,y,color=color,marker='v' if outcome=='primordial' else marker,s=20)
            ax.plot([],[],marker=marker,color=color,ls='none',label=label)
        ax.set(xscale='log',ylim=(-6.6,-2.6),title=f'Star {star}',xlabel=r'Incident local photon exposure [photons cm$^{-2}$ sr$^{-1}$]',ylabel='Lowest collapsing [Z]')
        ax.set_yticks([-6.35,-6,-5,-4,-3],['Native-metal\ncontrol','-6','-5','-4','-3'])
        ax.legend(fontsize=7,loc='lower right');ax.grid(alpha=.2)
    axes.flat[-1].axis('off')
    axes.flat[-1].text(0,.95,'Only background shielding changes.\nLocal FOGGIE amplitude1; shielding unchanged.\nNative LW absent in both cases.\nDashed lines: corresponding BG-only controls.\nArrows: unresolved metallicity limits.\nNo imposed-zero-metal claim.\n236 pairs plus7 controls.',va='top')
    for ext in ['png','pdf']: fig.savefig(root/f'all7_background_shielding_comparison.{ext}',dpi=180)
    plt.close(fig)
    (root/'PLOTS_COMPLETE').touch()


def submit(root):
    prepare(root)
    script=root/'run.slurm'
    script.write_text((SOURCE/'run.slurm').read_text().replace('remove_native_lw_campaign.py',Path(__file__).name))
    jobs={}
    def launch(name,flags):
        cmd=['sbatch','--parsable','--exclude=worker077,worker094',f'--job-name=allShieldBG_{name}',
             f'--export=ALL,RUN_ROOT={root},STAGE={name}',f'--output={root}/logs/{name}_%A_%a.out',
             f'--error={root}/logs/{name}_%A_%a.err',*flags,str(script)]
        job=subprocess.check_output(cmd,text=True,timeout=90).strip().split(';')[0]
        jobs[name]=dict(job_id=job,command=cmd)
        (root/'submission.json').write_text(json.dumps(jobs,indent=2));print(name,job,flush=True)
        return job
    b=launch('build',['--mem=32G','--time=12:00:00'])
    s=launch('smoke',['--mem=32G','--time=12:00:00',f'--dependency=afterok:{b}','--kill-on-invalid-dep=yes'])
    g=launch('grid',['--mem=64G','--time=24:00:00','--array=0-242%2',f'--dependency=afterok:{s}','--kill-on-invalid-dep=yes'])
    launch('finalize',['--mem=32G','--time=12:00:00',f'--dependency=afterany:{b}:{s}:{g}',
                       '--mail-user=AlanZhong@roe.ac.uk','--mail-type=END,FAIL'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','submit','build','smoke','grid','finalize'])
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    if a.action in ['prepare','submit','build','finalize']: globals()[a.action](a.root)
    else:
        from submit_quadratic_background_grid import stage
        assert (a.root/'BUILD_COMPLETE').exists()
        stage(a.root,a.action)
