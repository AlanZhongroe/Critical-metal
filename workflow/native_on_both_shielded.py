#!/usr/bin/env python3
"""Restore archived native LW on matched completed both-shielded inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

BASE=Path('/cephfs/azhong/p2p_reproduce')
SOURCES={1:BASE/'paper1_all7_halos_shielded_background_20261118',
         50:BASE/'paper1_all7_no_native_both_shielded_local_x50_precision_fix_20261119'}
CODE=Path(__file__).resolve().parent
STARS={334267081,334267082,334267090,334267093,334267099,334267102}


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root,amplitude):
    source=SOURCES[amplitude]
    audit=json.loads((source/'completion_audit.json').read_text())
    assert audit['completed']==audit['expected']==243 and not audit['failures']
    rows=[r for r in read(source/'tasks.csv') if int(r['star_id']) in STARS]
    assert len(rows)==210 and len({(r['star_id'],r['halo_uid']) for r in rows})==210
    root.mkdir(parents=True,exist_ok=False)
    for d in ['code','logs','cases']:(root/d).mkdir()
    for p in CODE.glob('*.py'):shutil.copy2(p,root/'code'/p.name)
    for r in rows:
        r['native_archive_case']=r['source_case']
        r['source_case']=r['output']
        r['output']=str(root/f"cases/star{r['star_id']}_halo{r['halo_uid']}")
        r['local_amplitude']=amplitude
    write(root/'tasks.csv',rows)
    exp=[r for r in read(source/'exposure_reference.csv') if int(r['star_id']) in STARS]
    write(root/'exposure_reference.csv',exp)
    shutil.copy2(source/'metallicity_results.csv',root/'native_off_results.csv')
    (root/'code_hashes.json').write_text(json.dumps({p.name:sha(p) for p in (root/'code').glob('*.py')},indent=2))
    (root/'configuration.json').write_text(json.dumps(dict(source=str(source),amplitude=amplitude,stars=sorted(STARS)),indent=2))
    (root/'MEMO.md').write_text(f'''# Six stars, native LW restored, local x{amplitude}
Stars081,082,090,093,099,102;086 excluded. 210 grids,13020 models per amplitude.
32 histories for081/082/099/102;38 for090/093;6 native+background controls.
Active rate = native archived rate + unchanged shielded background + unchanged shielded local x{amplitude}.
Native rates restored from their actual removal archive, including held gas-endpoint profile
at later companion times. Native is neither multiplied nor additionally shielded.
Background intensity unchanged. Local shielding already applied once, no double shielding.
Fixed initial profile, no iteration; Grackle internal shielding off; PC2 H2 cooling on.
Gas, initial chemistry/metals, time axes, saved8000K-reference endpoints and atomic feedback unchanged.
Metallicity grid None/native-metal control plus61 values[-6,-3] by0.05;None is not imposed Z=0.
Incident local photon exposures unchanged from the matched native-off campaign.
Build validates archives, exact unchanged datasets, component identities and mass hashes.
Build then all-case smoke gate grid.64GB,4 independent single-threaded workers/grid,
2 concurrent grids per amplitude (up to16 model processes across both campaigns).
Each model has private working files and atomic publication. No old outputs overwritten.
Final audit and matched native-on/off panels; END/FAIL email enabled.
''')
    script=(source/'run.slurm').read_text()
    old='shield_background_all_halos.py' if amplitude==1 else 'scale_shielded_background_halos.py'
    assert old in script
    (root/'run.slurm').write_text(script.replace(old,Path(__file__).name))


def build_case(row):
    import h5py
    import numpy as np
    source,case,archive=map(Path,[row['source_case'],row['output'],row['native_archive_case']])
    star=int(row['star_id']); radius=f'star_cubes/star_{star}_radius.h5'
    case.mkdir(exist_ok=False);shutil.copytree(source/'star_cubes',case/'star_cubes')
    for name in ['full_radiation.h5','radiation_history.csv']:shutil.copy2(source/name,case/name)
    with h5py.File(archive/'removed_native_LW_audit.h5') as f:
        g=f['provenance'] if 'provenance' in f else f
        native=g['removed_native_kH2_s-1'][:]
        original_path=Path(g.attrs['source'])
    with h5py.File(original_path) as f:
        np.testing.assert_array_equal(native,f['data/H2_p0_dissociation_rate_safe_save_original'][:])
    assert np.isfinite(native).all() and (native>=0).all()
    with h5py.File(case/radius,'r+') as f,h5py.File(source/radius) as old:
        d=f['data'];before=d['H2_p0_dissociation_rate'][:]
        assert not np.any(d['H2_p0_dissociation_rate_safe_save_original'][:])
        factor=d['H2_self_shielding_factor_fixed_initial_safe_save'][:]
        bg=d['H2_p0_dissociation_rate_background_quadratic_fixed_initial_shielded'][:]
        local_keys=[k for k in d if k.startswith('H2_p0_dissociation_rate_FOGGIE_') and k.endswith('_fixed_initial_shielded')]
        assert len(local_keys)==1
        local=d[local_keys[0]][:]
        np.testing.assert_allclose(before,bg+local,rtol=1e-12,atol=0)
        np.testing.assert_allclose(bg,d['H2_p0_dissociation_rate_background_quadratic'][:]*factor,rtol=1e-12,atol=0)
        active=before+native
        changed=[]
        for k in d:
            if k=='H2_p0_dissociation_rate_safe_save_original':d[k][...]=native
            elif k=='H2_p0_dissociation_rate' or k.startswith('H2_p0_dissociation_rate_total_'):d[k][...]=d[k][:]+native
            else:continue
            changed.append(k)
            d[k].attrs['native_LW_policy']='Restored exactly once from native removal archive; no additional attenuation or scaling'
            if 'operation' in d[k].attrs:d[k].attrs['operation']='Native restored plus unchanged external components'
        f.attrs['native_LW_policy']='Native on; both external components fixed-initial shielded'
        for k in old['data']:
            if k not in changed:np.testing.assert_array_equal(d[k][:],old['data'][k][:])
        np.testing.assert_array_equal(d['H2_p0_dissociation_rate'][:],active)
    with h5py.File(case/'full_radiation.h5','r+') as f,h5py.File(source/'full_radiation.h5') as old:
        g=f['paper1_full_radiation'];restored=f['removed_native_kH2_s-1'][:]
        expected=np.concatenate([native,np.repeat(native[-1:],len(restored)-len(native),axis=0)])
        np.testing.assert_array_equal(restored,expected)
        after=g['active_kH2_s-1'][:]+restored
        assert np.isfinite(after).all() and (after>=0).all()
        np.testing.assert_allclose(after[:len(native)],active,rtol=1e-11,atol=1e-28)
        g['active_kH2_s-1'][...]=after
        f.move('removed_native_kH2_s-1','restored_native_kH2_s-1')
        g.attrs['native_LW_policy']='Restored archive including original held late-time profile; no further shielding/scaling'
        for k in old['paper1_full_radiation']:
            if k!='active_kH2_s-1':np.testing.assert_array_equal(g[k][:],old['paper1_full_radiation'][k][:])
    mass=f'star_cubes/star_{star}_mass.h5';assert sha(case/mass)==sha(source/mass)
    result=dict(star_id=star,halo_uid=int(row['halo_uid']),passed=True,native_max=float(native.max()),
                native_restored_early_late=True,gas_time_mass_external_rates_unchanged=True,
                source_radius_sha256=sha(source/radius),archive_sha256=sha(archive/'removed_native_LW_audit.h5'))
    (case/'construction_audit.json').write_text(json.dumps(result,indent=2));print('Built',case.name,flush=True)
    return result


def finalize(root):
    from submit_quadratic_background_grid import stage
    stage(root,'finalize')
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    new=pd.read_csv(root/'metallicity_results.csv')
    old=pd.read_csv(root/'native_off_results.csv');old=old[old.star_id.isin(STARS)]
    comparison=old.merge(new,on=['star_id','halo_uid'],suffixes=('_off','_on'),validate='one_to_one')
    assert len(comparison)==210
    exp=pd.read_csv(root/'exposure_reference.csv')[['star_id','halo_uid','photon_exposure_cm2_sr']]
    comparison=comparison.merge(exp,on=['star_id','halo_uid'],how='left',validate='one_to_one')
    assert comparison.loc[comparison.halo_uid!=0,'photon_exposure_cm2_sr'].notna().all()
    comparison.to_csv(root/'native_on_off_comparison.csv',index=False)
    fig,axes=plt.subplots(3,2,figsize=(11,11),constrained_layout=True)
    for ax,(star,group) in zip(axes.flat,comparison.groupby('star_id')):
        for suffix,color,label in [('off','#777777','Native LW off'),('on','#0072B2','Native LW on')]:
            for r in group.itertuples():
                status=getattr(r,'outcome_'+suffix);limit=getattr(r,'lower_grid_limit_'+suffix)
                y=-6.35 if status=='primordial' else (-3 if status=='no_collapse' else getattr(r,'critical_lZ_'+suffix))
                if r.halo_uid==0:ax.axhline(y,color=color,ls='--',lw=1)
                elif limit or status=='no_collapse':ax.errorbar(r.photon_exposure_cm2_sr,y,yerr=.12,uplims=bool(limit),lolims=status=='no_collapse',fmt='o',color=color,mfc='none',ms=4)
                else:ax.scatter(r.photon_exposure_cm2_sr,y,color=color,marker='v' if status=='primordial' else 'o',s=22)
            ax.plot([],[],color=color,marker='o',ls='none',label=label)
        ax.set(xscale='log',ylim=(-6.6,-2.8),title=f'Star {star}',xlabel='Incident local photon exposure [photons cm^-2 sr^-1]',ylabel='Lowest collapsing [Z]')
        ax.set_yticks([-6.35,-6,-5,-4,-3],['No added\nmetals','-6','-5','-4','-3']);ax.legend(fontsize=8);ax.grid(alpha=.15)
    for ext in ['png','pdf']:fig.savefig(root/f'native_on_off_six_stars.{ext}',dpi=180)
    (root/'PLOTS_COMPLETE').touch()


def submit(root,amplitude):
    prepare(root,amplitude);jobs={}
    def launch(name,flags):
        cmd=['sbatch','--parsable','--exclude=worker077,worker094',f'--job-name=nativeon{amplitude}_{name}',
             f'--export=ALL,RUN_ROOT={root},STAGE={name}',f'--output={root}/logs/{name}_%A_%a.out',
             f'--error={root}/logs/{name}_%A_%a.err',*flags,str(root/'run.slurm')]
        job=subprocess.check_output(cmd,text=True,timeout=90).strip().split(';')[0]
        jobs[name]=dict(job_id=job,command=cmd);(root/'submission.json').write_text(json.dumps(jobs,indent=2))
        print(amplitude,name,job,flush=True);return job
    b=launch('build',['--mem=32G','--time=12:00:00'])
    s=launch('smoke',['--mem=32G','--time=12:00:00',f'--dependency=afterok:{b}','--kill-on-invalid-dep=yes'])
    g=launch('grid',['--mem=64G','--time=24:00:00','--array=0-209%2',f'--dependency=afterok:{s}','--kill-on-invalid-dep=yes'])
    launch('finalize',['--mem=32G','--time=12:00:00',f'--dependency=afterany:{b}:{s}:{g}',
                       '--mail-user=AlanZhong@roe.ac.uk','--mail-type=END,FAIL'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','build','smoke','grid','finalize']);p.add_argument('--root',type=Path,required=True);p.add_argument('--amplitude',type=int,choices=[1,50])
    a=p.parse_args()
    if a.action=='submit':
        assert a.amplitude is not None;submit(a.root,a.amplitude)
    elif a.action=='build':
        audits=[build_case(r) for r in read(a.root/'tasks.csv')]
        write(a.root/'construction_audit.csv',audits);(a.root/'BUILD_COMPLETE').touch()
    elif a.action=='finalize':finalize(a.root)
    else:
        from submit_quadratic_background_grid import stage
        assert (a.root/'BUILD_COMPLETE').exists();stage(a.root,a.action)
