#!/usr/bin/env python3
"""Equal-exposure flat plateaux with realistic outside histories and matched controls."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

BASE=Path('/cephfs/azhong/p2p_reproduce')
OLD=BASE/'paper1_star090_equal_exposure_pulses_20261026'
SHIELDED=BASE/'paper1_all7_halos_shielded_background_20261118'
CODE=Path(__file__).resolve().parent
PYTHON='/usr/local/anaconda/3.13/bin/python'
C=9.218016776724228e17


def integral(t,y,a,b):
    import numpy as np
    if b<=a:return 0.
    x=np.r_[a,t[(t>a)&(t<b)],b]
    return float(np.trapezoid(np.interp(x,t,y),x))


def prepare(root, halo_uid=9642872, match_realistic_exposure=False, include_realistic_control=False):
    import h5py
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from native_on_both_shielded import build_case
    root.mkdir(parents=True,exist_ok=False)
    for d in ['code','logs','cases']:(root/d).mkdir()
    for p in CODE.glob('*.py'):shutil.copy2(p,root/'code'/p.name)
    tasks=pd.read_csv(SHIELDED/'tasks.csv')
    r=tasks[(tasks.star_id==334267090)&(tasks.halo_uid==0)].iloc[0].to_dict()
    r['native_archive_case']=r['source_case'];r['source_case']=r['output'];r['output']=str(root/'native_background_control_inputs')
    build_case(r)
    baseline=Path(r['output'])
    mapping_path=BASE/'paper1_selected32_evolution_trajectories_20261103/numbered_halos/halo_number_mapping_32.csv'
    mapping=pd.read_csv(mapping_path).set_index('halo_uid',verify_integrity=True)
    halo_number=int(mapping.loc[halo_uid,'halo_number'])
    real_case=SHIELDED/f'cases/star334267090_halo{halo_uid}'
    real_path=real_case/'full_radiation.h5'
    with h5py.File(real_path) as f:
        real_t=f['paper1_full_radiation/cosmic_time_Myr'][:];real=f['paper1_full_radiation/J21_local'][:]
    rows=[];fig,axes=plt.subplots(3,5,figsize=(15,8),sharex=True,constrained_layout=True)
    for i,old in enumerate(pd.read_csv(OLD/'tasks.csv').itertuples()):
        oldcase=Path(old.output)
        spec0=json.loads((oldcase/'pulse.json').read_text())
        start,end=spec0['start_Myr'],spec0['end_Myr'];a,b=spec0['pulse_start_Myr'],spec0['pulse_end_Myr']
        with h5py.File(oldcase/'pulse_radiation.h5') as f:t=f['cosmic_time_Myr'][:]
        np.testing.assert_array_equal(t,real_t)
        natural_integral=integral(t,real,start,end)
        target=natural_integral if match_realistic_exposure else 1e21/C
        if i==0:
            with h5py.File(real_case/'star_cubes/star_334267090_radius.h5') as f, h5py.File(oldcase/'pulse_radiation.h5') as p:
                beta=f[f'data/beta_FOGGIE_uid{halo_uid}'][:,0]
                np.testing.assert_allclose(beta,p['beta_local'][:len(beta)],rtol=1e-12)
                np.testing.assert_array_equal(f['data/H2_self_shielding_factor_fixed_initial_safe_save'][:],p['fixed_shielding'][:])
        assert t[0]<=start<a+1e-7 and b<=end+1e-7 and end<=t[-1]
        for policy in ['zero','realistic_history']:
            name=f'{policy}_{old.case}';case=root/'cases'/name;case.mkdir()
            shutil.copytree(baseline/'star_cubes',case/'star_cubes')
            shutil.copy2(baseline/'full_radiation.h5',case/'full_radiation.h5')
            shutil.copy2(oldcase/'pulse_radiation.h5',case/'pulse_radiation.h5')
            outside=integral(t,real,start,a)+integral(t,real,b,end) if policy!='zero' else 0.
            amp=(target-outside)/(b-a)
            assert amp>0
            spec=dict(spec0,case=name,outside_policy=policy,amplitude_J21=amp,
                      integral_J21_Myr=target,photon_exposure_cm2_sr=C*target,
                      realistic_halo_uid=halo_uid,realistic_halo_number=halo_number,
                      outside_integral_J21_Myr=outside,pulse_integral_J21_Myr=amp*(b-a))
            np.testing.assert_allclose(outside+amp*(b-a),target,rtol=1e-13)
            (case/'pulse.json').write_text(json.dumps(spec,indent=2))
            with h5py.File(case/'pulse_radiation.h5','r+') as f:
                f.create_dataset('J21_realistic_local',data=real)
                f.attrs['realistic_source']=str(real_path)
            uid=len(rows)+1
            rows.append(dict(**spec,halo_uid=uid,output=str(case)))
            # Duplicate edges intentionally render true discontinuities.
            before=np.r_[start,t[(t>start)&(t<a)],a];after=np.r_[b,t[(t>b)&(t<end)],end]
            values=real if policy!='zero' else np.zeros_like(real)
            xx=np.r_[before,a,b,after];yy=np.r_[np.interp(before,t,values),amp,amp,np.interp(after,t,values)]
            ax=axes.flat[i];ax.plot(xx-start,yy,color='#0072B2' if policy!='zero' else '#999999',lw=1.2,label=policy.replace('_',' '))
            if policy!='zero':ax.plot(t-start,real,color='#D55E00',ls=':',lw=.7,alpha=.6)
            ax.set(xlim=(0,end-start),title=f'{old.duration_fraction:.0%} width; position {i%5+1}')
            if i//5==2:ax.set_xlabel('Time since model start [Myr]')
            if i%5==0:ax.set_ylabel('Local J21')
        print('Prepared',old.case,flush=True)
    if include_realistic_control:
        name='unmodified_realistic_control';case=root/'cases'/name;case.mkdir()
        shutil.copytree(baseline/'star_cubes',case/'star_cubes')
        shutil.copy2(baseline/'full_radiation.h5',case/'full_radiation.h5')
        shutil.copy2(oldcase/'pulse_radiation.h5',case/'pulse_radiation.h5')
        # A zero-width replacement window leaves the realistic history unchanged at all times.
        spec=dict(spec0,case=name,outside_policy='realistic_history',amplitude_J21=0.,
                  integral_J21_Myr=natural_integral,photon_exposure_cm2_sr=C*natural_integral,
                  realistic_halo_uid=halo_uid,realistic_halo_number=halo_number,
                  outside_integral_J21_Myr=natural_integral,pulse_integral_J21_Myr=0.,
                  start_fraction=0.,end_fraction=0.,duration_fraction=0.,placement_fraction=0.,
                  pulse_start_Myr=start,pulse_end_Myr=start,pulse_duration_Myr=0.)
        (case/'pulse.json').write_text(json.dumps(spec,indent=2))
        with h5py.File(case/'pulse_radiation.h5','r+') as f:
            f.create_dataset('J21_realistic_local',data=real)
            f.attrs['realistic_source']=str(real_path)
        rows.append(dict(**spec,halo_uid=len(rows)+1,output=str(case)))
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f'Star090 / Halo{halo_number}: equal local exposure {C*target:.4g} photons cm^-2 sr^-1; plateau replaces history inside window')
    for ext in ['png','pdf']:fig.savefig(root/f'hybrid_histories.{ext}',dpi=160)
    pd.DataFrame(rows).to_csv(root/'tasks.csv',index=False)
    (root/'configuration.json').write_text(json.dumps(dict(halo_uid=halo_uid,halo_number=halo_number,
        match_realistic_exposure=match_realistic_exposure,include_realistic_control=include_realistic_control,
        target_photon_exposure=C*target,natural_photon_exposure=C*natural_integral,
        require_control_nonzero_threshold=include_realistic_control,
        input_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [mapping_path,real_path]},
        code_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'code').glob('*.py')}),indent=2))
    memo='''# Realistic-outside square experiment
Star090; original15 widths/placements:10/20/40 percent duration, five positions each.
15 realistic-outside cases +15 zero-outside matched controls =30 grids,1860 models.
Realistic local history Halo20 UID9642872, original amplitude, linear cosmic-time interpolation.
Flat plateau REPLACES realistic local radiation inside [on,off); outside remains realistic.
Plateau height=(1e21/C - outside integral)/width. All prescribed local photon exposures1e21.
Exact piecewise-linear outside integral plus analytic plateau; do not trapezoid discontinuous samples.
Native LW restored unchanged; background fixed-initial shielded; local fixed-initial shielded.
This differs from the old unshielded-background pulse experiment: paired zero-outside controls
are rerun with the SAME current setup so the outside-history comparison remains controlled.
Same old beta(t), fixed shielding, gas/time and saved endpoint. PC2, internal shielding off.
No iteration. Original spectral beta convention retained, not newly revalidated.
Equal incident photons do NOT imply equal beta-weighted dissociation or absorbed photons.
Use custom run_square_pulse_grid.py: background+native baseline files do NOT contain the pulse.
Exact switch events and all realistic-history knots added to timestep events.
Runtime local forcing adds once, preserves baseline anchor; custom all-case smoke gates grids.
4 isolated workers/case;2 concurrent cases;64GB/case;26,040 native-on campaign models are separate.
No-added-metals control preserves native metals;61 enriched metallicities[-6,-3] step0.05.
Output halo_uid values are experiment IDs, not catalogue UIDs; real source UID separately recorded.
'''
    memo=memo.replace('Halo20 UID9642872',f'Halo{halo_number} UID{halo_uid}')
    memo=memo.replace('1e21/C',f'{C*target:.12g}/C').replace('exposures1e21',f'exposures{C*target:.12g}')
    if include_realistic_control:
        memo+='\nAdditional 62-model unmodified-realistic control;31 grids,1922 models total.\n'
        memo+='Smoke gate evolves no-added-metals and [Z]=-3 controls using the SAME runtime adapter, requiring no collapse and collapse respectively before releasing arrays.\n'
    if match_realistic_exposure:
        memo+='\nAll pulse variants AND the unmodified control share the original halo exposure. Replacement height equals the mean original J21 inside the replacement window.\n'
    (root/'MEMO.md').write_text(memo)
    (root/'BUILD_COMPLETE').touch()


def grid(case,code):
    from parallel_metallicity_workers import validate
    spec=json.loads((case/'pulse.json').read_text());folder=case/'models_pc2/star_334267090';folder.mkdir(parents=True,exist_ok=True)
    work=case/'parallel_workers';work.mkdir(exist_ok=True)
    def run(index):
        private=Path(tempfile.mkdtemp(prefix=f'index{index:02d}_',dir=work))
        for name in ['star_cubes','full_radiation.h5','pulse.json','pulse_radiation.h5']:(private/name).symlink_to(case/name)
        cooling=Path('/home/azhong/software_reproduce/yt_p2p/cloudy_metals_2008_3D.h5');(private/cooling.name).symlink_to(cooling)
        env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR=str(private/'mpl'))
        with (private/'worker.log').open('w') as log:
            subprocess.run([PYTHON,str(code/'run_square_pulse_grid.py'),'--case-root',str(private),'--grid-index',str(index)],cwd=private,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        src=private/'models_pc2/star_334267090'
        files=list(src.glob('model_lZ_*.h5'));assert len(files)==1;validate(files[0])
        for p in src.glob('model_lZ_*'):os.replace(p,folder/p.name)
        return private
    with ThreadPoolExecutor(max_workers=min(4,int(os.environ.get('SLURM_CPUS_PER_TASK','1')))) as pool:
        done=list(pool.map(run,range(62)))
    assert len(list(folder.glob('model_lZ_*.h5')))==62
    for name in ['grackle_parameters.yaml','run_parameters.yaml']:shutil.copy2(done[0]/'models_pc2/star_334267090'/name,folder/name)
    (case/'COMPLETE').touch()


def stage(root,action):
    import pandas as pd
    rows=pd.read_csv(root/'tasks.csv')
    assert (root/'BUILD_COMPLETE').exists()
    if action=='smoke':
        for r in rows.itertuples():subprocess.run([PYTHON,str(root/'code/run_square_pulse_grid.py'),'--case-root',r.output,'--smoke-only'],check=True)
        config=json.loads((root/'configuration.json').read_text()) if (root/'configuration.json').exists() else {}
        if config.get('require_control_nonzero_threshold'):
            import h5py
            import numpy as np
            control=Path(rows[rows['case']=='unmodified_realistic_control'].iloc[0].output)
            private=root/'control_preflight';private.mkdir(exist_ok=True)
            for name in ['star_cubes','full_radiation.h5','pulse.json','pulse_radiation.h5']:
                if not (private/name).exists():(private/name).symlink_to(control/name)
            ratios={}
            for index,label in [(0,'-inf'),(61,'-3.00')]:
                subprocess.run([PYTHON,str(root/'code/run_square_pulse_grid.py'),'--case-root',str(private),'--grid-index',str(index)],check=True)
                with h5py.File(private/f'models_pc2/star_334267090/model_lZ_{label}.h5') as f:
                    d=f['data'];ratios[label]=float(np.nanmax(d['gas_mass'][:][None,:]/d['bonnor_ebert_mass'][:]))
            passed=all(np.isfinite(list(ratios.values()))) and ratios['-inf']<1 and ratios['-3.00']>=1
            (root/'control_preflight.json').write_text(json.dumps(dict(passed=passed,max_BE_ratio=ratios),indent=2))
            if not passed:raise RuntimeError('Unmodified history does not meet the required nonzero metallicity threshold; grid blocked')
        (root/'SMOKE_COMPLETE').touch()
    elif action=='grid':
        assert (root/'SMOKE_COMPLETE').exists();grid(Path(rows.iloc[int(os.environ['SLURM_ARRAY_TASK_ID'])].output),root/'code')
    else:
        from submit_quadratic_background_grid import stage as common
        common(root,'finalize')
        result=pd.read_csv(root/'metallicity_results.csv').merge(rows,on=['star_id','halo_uid'],validate='one_to_one')
        result.to_csv(root/'hybrid_metallicity_results.csv',index=False)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(13,4.5),sharey=True,constrained_layout=True)
        for ax,(width,g) in zip(axes,result[result.duration_fraction>0].groupby('duration_fraction')):
            control=result[result['case']=='unmodified_realistic_control']
            if len(control):
                r=control.iloc[0];level=-6.35 if r.outcome=='primordial' else (-3 if r.outcome=='no_collapse' else r.critical_lZ)
                ax.axhline(level,color='#D55E00',ls='--',label='Unmodified realistic control')
            for policy,color in [('zero','#777777'),('realistic_history','#0072B2')]:
                d=g[g.outside_policy==policy].sort_values('placement_fraction')
                for r in d.itertuples():
                    y=-6.35 if r.outcome=='primordial' else (-3 if r.outcome=='no_collapse' else r.critical_lZ)
                    x=(r.start_fraction+r.end_fraction)/2
                    ax.scatter(x,y,color=color,marker='v' if r.outcome=='primordial' else 'o')
                    if r.lower_grid_limit or r.outcome=='no_collapse':ax.errorbar(x,y,yerr=.12,uplims=bool(r.lower_grid_limit),lolims=r.outcome=='no_collapse',color=color)
                ax.plot([],[],marker='o',color=color,ls='none',label=policy.replace('_',' '))
            ax.set(title=f'{width:.0%} duration',xlabel='Pulse midpoint / model duration',ylim=(-6.6,-2.8));ax.legend(fontsize=8);ax.grid(alpha=.2)
        axes[0].set_ylabel('Lowest collapsing [Z]');axes[0].set_yticks([-6.35,-6,-5,-4,-3],['No added\nmetals','-6','-5','-4','-3'])
        for ext in ['png','pdf']:fig.savefig(root/f'hybrid_metallicity_comparison.{ext}',dpi=180)
        (root/'PLOTS_COMPLETE').touch()


def submit(root):
    if (root/'submission.json').exists():raise FileExistsError('Already submitted')
    script=(BASE/'paper1_star081_no_native_both_shielded_local_x1000_20261125/run.slurm').read_text().replace('star081_local_x1000.py',Path(__file__).name)
    (root/'run.slurm').write_text(script);jobs={}
    def launch(name,flags):
        cmd=['sbatch','--parsable','--exclude=worker077,worker094',f'--job-name=hybrid090_{name}',f'--export=ALL,RUN_ROOT={root},STAGE={name}',f'--output={root}/logs/{name}_%A_%a.out',f'--error={root}/logs/{name}_%A_%a.err',*flags,str(root/'run.slurm')]
        j=subprocess.check_output(cmd,text=True,timeout=90).strip().split(';')[0];jobs[name]=dict(job_id=j,command=cmd);(root/'submission.json').write_text(json.dumps(jobs,indent=2));print(name,j,flush=True);return j
    s=launch('smoke',['--mem=32G','--time=12:00:00'])
    import pandas as pd
    count=len(pd.read_csv(root/'tasks.csv'))
    g=launch('grid',['--mem=64G','--time=48:00:00',f'--array=0-{count-1}%2',f'--dependency=afterok:{s}','--kill-on-invalid-dep=yes'])
    launch('finalize',['--mem=32G','--time=12:00:00',f'--dependency=afterany:{s}:{g}','--mail-user=AlanZhong@roe.ac.uk','--mail-type=END,FAIL'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','submit','smoke','grid','finalize']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--halo-uid',type=int,default=9642872);p.add_argument('--match-realistic-exposure',action='store_true');p.add_argument('--include-realistic-control',action='store_true');a=p.parse_args()
    if a.action=='prepare':prepare(a.root,a.halo_uid,a.match_realistic_exposure,a.include_realistic_control)
    elif a.action=='submit':submit(a.root)
    else:stage(a.root,a.action)
