#!/usr/bin/env python3
"""Supply full Paper1 radiation without extending original gas-cube datasets."""
import argparse
import json
import shutil
from pathlib import Path
from types import MethodType

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from build_starcube_uid2116_allstar_8000K import age_to_redshift, interpolate_log_policy, clean_xy
from plot_jcrit_exposure import time_above_threshold
from plot_multi_halo_j21_metallicity_comparison import time_weighted_mean

SOURCE=Path('/cephfs/azhong/p2p_reproduce/paper1_popiii_meanintensity_cubes_star334267086_20261010')
WORKFLOW=Path(__file__).resolve().parent
STAR=334267086
MYR_S=3.15576e13
FIELD='RT_H2_dissociation_rate'


def attach_full_radiation(model, cube_path):
    """Keep native gas updates; change only late radiation relative to its boundary value."""
    radiation_path=Path(cube_path).parent.parent/'full_radiation.h5'
    with h5py.File(radiation_path) as f:
        group=f['paper1_full_radiation']
        absolute=group['cosmic_time_Myr'][:]
        rates=group['active_kH2_s-1'][:]
        cutoff=float(group.attrs['gas_cube_end_Myr'])
    time_unit=float(model.fc.chemistry_data.time_units)
    start=float(model.absolute_start_time.to('Myr'))
    times=(absolute-start)*MYR_S/time_unit
    boundary=(cutoff-start)*MYR_S/time_unit
    if absolute[-1] < start+float(model.final_time)*time_unit/MYR_S:
        raise ValueError('Measured radiation does not cover model stopping time')
    # Snap to the actual native boundary to avoid a floating-point interval mismatch.
    boundary=float(model.external_data['time'][-1])
    ib=int(np.argmin(abs(absolute-cutoff)))
    np.testing.assert_allclose(absolute[ib],cutoff,atol=1e-8,rtol=0)
    times[ib]=boundary
    used=model.external_data['used_bins'][-1]
    radius=model.external_data['radius'][used]
    log_profiles=np.log(np.maximum(rates[:,used],1e-50))
    original=model.update_external_fields
    anchor={}
    def update(self):
        original()
        if self.current_time < boundary:
            return
        if not anchor:
            anchor['rate']=self.fc[FIELD].copy()
            anchor['log_radius']=np.log(np.asarray(self.current_radius).copy())
            anchor['log_reference']=interp1d(np.log(radius),log_profiles[ib],fill_value='extrapolate')(anchor['log_radius'])
        i=int(np.clip(np.searchsorted(times,self.current_time,side='right')-1,ib,len(times)-2))
        weight=np.clip((self.current_time-times[i])/(times[i+1]-times[i]),0.,1.)
        profile=(1-weight)*log_profiles[i]+weight*log_profiles[i+1]
        projected=interp1d(np.log(radius),profile,fill_value='extrapolate')(anchor['log_radius'])
        self.fc[FIELD][:]=anchor['rate']*np.exp(projected-anchor['log_reference'])
        self.full_radiation_update_count+=1
    model.update_external_fields=MethodType(update,model)
    model.events=np.unique(np.r_[model.events,times[(times>=boundary)&(times<=model.final_time)]])
    model.full_radiation_update_count=0
    model.full_radiation_boundary_code=boundary
    return boundary


def prepare(root, source=None, beta_table=None, star_id=STAR):
    source = SOURCE if source is None else Path(source)
    if root.exists():raise FileExistsError(root)
    manifest=pd.read_csv(source/'manifest.csv')
    timing=json.loads((source/'timing.json').read_text())
    beta=pd.read_csv(beta_table if beta_table is not None else WORKFLOW.parents[1]/'background/beta_box_per_snapshot.csv')
    bz,bv=clean_xy(beta.z_mean,beta.beta_box)
    root.mkdir(parents=True)
    for name in ['timing.json','selected_halos.csv']:
        shutil.copy2(source/name,root/name)
    if (source/'crossmatch.csv').exists():
        shutil.copy2(source/'crossmatch.csv',root/'crossmatch.csv')
    for row in manifest.itertuples():
        case=root/row.case;case.mkdir()
        shutil.copytree(source/row.case/'star_cubes',case/'star_cubes')
        for name in ['trajectory.csv','merger_events.json']:
            shutil.copy2(source/row.case/name,case/name)
        raw=pd.read_csv(case/'trajectory.csv')
        h=pd.read_csv(source/row.case/'radiation_history.csv')
        filename=case/f'star_cubes/star_{star_id}_radius.h5'
        with h5py.File(filename,'r+') as f:
            d=f['data'];cut=float(h.cosmic_time_Myr.iloc[-1])
            late=raw.cosmic_age_Gyr.to_numpy()*1000
            late=late[late>cut]
            times=np.r_[h.cosmic_time_Myr.to_numpy(),late]
            z=age_to_redshift(late*MYR_S,*[float(f.attrs[k]) for k in ['omega_matter','omega_lambda','hubble_constant']])
            j=interpolate_log_policy(z,raw.z,raw.J21_local_total,raw.J21_local_total.iloc[-1],np.finfo(float).tiny)
            local=1.38e-12*np.interp(z,bz,bv)*j
            fixed=d['H2_self_shielding_factor_fixed_initial_safe_save'][:]
            original=d['H2_p0_dissociation_rate_safe_save_original'][-1]
            bg=d['H2_p0_dissociation_rate_background_Agarwal'][-1]
            late_rates=original[None,:]+bg[None,:]+local[:,None]*fixed[None,:]
            rates=np.concatenate([d['H2_p0_dissociation_rate'][:],late_rates])
            full_j=np.r_[h.J21_FOGGIE_local,j]
            full_z=np.r_[h.redshift,z]
            assert np.isfinite(rates).all() and (rates>=0).all()
            assert (np.diff(times)>0).all() and times[-1]>timing['endpoint_8000K_cosmic_Myr']
            with h5py.File(case/'full_radiation.h5','w') as rf:
                group=rf.create_group('paper1_full_radiation')
                group.create_dataset('cosmic_time_Myr',data=times)
                group.create_dataset('redshift',data=full_z)
                group.create_dataset('J21_local',data=full_j)
                group.create_dataset('active_kH2_s-1',data=rates,compression='gzip')
                group.attrs['gas_cube_end_Myr']=cut
                group.attrs['source']=str(source/row.case/'trajectory.csv')
                group.attrs['late_policy']='update radiation only; freeze background/original profiles; boundary-anchored fixed radial projection'
        for kind in ['radius','mass']:
            name=f'star_{star_id}_{kind}.h5'
            with h5py.File(source/row.case/'star_cubes'/name) as a,h5py.File(case/'star_cubes'/name) as b:
                assert set(a['data'])==set(b['data'])
                for key in a['data']:
                    np.testing.assert_array_equal(a['data'][key][:],b['data'][key][:])
        pd.DataFrame(dict(cosmic_time_Myr=times,redshift=full_z,J21_FOGGIE_local=full_j)).to_csv(case/'radiation_history.csv',index=False)
        (case/'audit.json').write_text(json.dumps(dict(passed=True,all_original_data_exact=True,
            gas_cube_end_Myr=cut,radiation_end_Myr=float(times[-1]),radiation_end_z=float(full_z[-1])),indent=2)+'\n')
        start,end=timing['model_start_cosmic_Myr'],timing['endpoint_8000K_cosmic_Myr']
        i=manifest.index[manifest.case==row.case][0]
        above=time_above_threshold(times,full_j,[10.],start,end)[0]
        manifest.loc[i,'exposure_Myr']=above
        manifest.loc[i,'exposure_ratio']=above/row.reference_tdyn_Myr
        spacing=float(np.median(np.diff(raw.cosmic_age_Gyr.to_numpy()*1000)))
        manifest.loc[i,'shorter_than_snapshot_spacing']=bool(0 < above < spacing)
        manifest.loc[i,'prehistory_background_only_Myr']=max(0.,min(end,float(raw.cosmic_age_Gyr.min()*1000))-start)
        manifest.loc[i,'integral_J21_Myr']=time_weighted_mean(times,full_j,start,end)*(end-start)
        manifest.loc[i,'radiation_end_redshift']=full_z[-1]
        print(f'{row.case}: gas unchanged, radiation now covers z={full_z[-1]:.6f}',flush=True)
    manifest.to_csv(root/'manifest.csv',index=False)
    plot(root, source)


def plot(root, source=None):
    source = SOURCE if source is None else Path(source)
    manifest=pd.read_csv(root/'manifest.csv')
    nrows=max(1, int(np.ceil(len(manifest)/2)))
    fig,axes=plt.subplots(nrows,2,figsize=(14,3.2*nrows),sharex=True,
                          constrained_layout=True,squeeze=False)
    for ax in axes.flat[len(manifest):]:
        ax.set_visible(False)
    for ax,row in zip(axes.flat,manifest.itertuples()):
        h=pd.read_csv(root/row.case/'radiation_history.csv')
        old=pd.read_csv(source/row.case/'radiation_history.csv')
        raw=pd.read_csv(root/row.case/'trajectory.csv')
        ax.plot(raw.z,raw.J21_local_total,'.',ms=2,color='0.6',label='Full Paper1 snapshots')
        ax.plot(h.redshift,h.J21_FOGGIE_local,color='#1976b8',lw=1,label='New full radiation input')
        ax.plot([old.redshift.iloc[-1],h.redshift.iloc[-1]],[old.J21_FOGGIE_local.iloc[-1]]*2,
                color='#b34030',ls='--',label='Previous held radiation')
        ax.axvline(old.redshift.iloc[-1],color='0.4',ls='--',label='Gas-cube endpoint')
        ax.axhline(10,color='black',ls=':',label='Jcrit=10')
        ax.set_yscale('symlog',linthresh=.01)
        ax.set_ylim(bottom=0)
        ax.set_xticks([22,20,18,16,14,12,10,8.34],['22','20','18','16','14','12','10','8.34'])
        ax.set(xlim=(23,8.3),ylabel='Local unshielded J21',title=f'Original halo UID {row.halo_uid}')
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    for ax in axes[-1]:ax.set_xlabel('Redshift')
    fig.suptitle('Full corrected Paper1 radiation to z=8.341; original gas cube unchanged')
    for ext in ['png','pdf']:fig.savefig(root/f'full_paper1_j21_history.{ext}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','plot'])
    parser.add_argument('--output-root',type=Path,required=True)
    args=parser.parse_args()
    {'prepare':prepare,'plot':plot}[args.action](args.output_root)
