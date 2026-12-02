#!/usr/bin/env python3
"""Cross-match old halos to Paper1, extract new radiation, and reuse audited cubes."""
import argparse
import json
import shutil
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import wiggling_halo_j21 as workflow
from build_starcube_uid2116_allstar_8000K import redshift_to_age_s, MYR_S

PRODUCTION = Path('/cephfs/azhong/asloth_ref/production_runs/paper1_20261006')
OLD = Path('/cephfs/azhong/p2p_reproduce/wiggling_halo_j21_star334267086_20261009')


def numeric_radiation(path):
    with h5py.File(path) as f:
        if not f.attrs.get('validated_complete', False):
            raise RuntimeError(f'Unvalidated radiation file: {path}')
        group = f['j21']
        columns = {}
        for block in [0, 1]:
            names = [n.decode() for n in group[f'block{block}_items'][:]]
            values = group[f'block{block}_values'][:]
            columns.update({name: values[:, i] for i, name in enumerate(names)})
    data = pd.DataFrame(columns)
    if data.target_uid.duplicated().any():
        raise RuntimeError(f'Multiple shell rows per UID: {path}')
    return data.set_index('target_uid', verify_integrity=True)


def extract(root):
    if root.exists():
        raise FileExistsError(root)
    metadata = json.loads((PRODUCTION / 'metadata.json').read_text())
    chosen = pd.read_csv(OLD / 'selected_halos.csv')
    references = {}
    # Tree UIDs are catalogue-specific. Halo-finder ID plus epoch must also
    # agree in mass and position before accepting a cross-catalogue identity.
    for source, subset in chosen.groupby('source_file'):
        with h5py.File(source) as f:
            g = f['data']
            uid = g['uid'][:]
            for row in subset.itertuples():
                where = np.flatnonzero(uid == row.halo_uid)
                if len(where) != 1:
                    raise RuntimeError(f'Original UID not unique: {row.halo_uid}')
                i = where[0]
                references[row.halo_uid] = dict(halo_id=int(g['halo_id'][i]),
                    scale=float(g['scale_factor'][i]), mass=float(g['mass'][i]),
                    position=np.array([g[f'position_{k}'][i] for k in 'xyz']))
    matches = {}
    for batch in metadata['batches']:
        with h5py.File(batch['path']) as f:
            g = f['data']
            scales, ids = g['scale_factor'][:], g['halo_id'][:]
            starts = f['index/tree_start_index'][:]
            sizes = f['index/tree_size'][:]
            for old_uid, ref in references.items():
                idx = np.flatnonzero((ids==ref['halo_id']) & np.isclose(scales,ref['scale'],atol=1e-8,rtol=0))
                for i in idx:
                    position=np.array([g[f'position_{k}'][i] for k in 'xyz'])
                    if not np.allclose(position,ref['position'],atol=1e-7,rtol=0):
                        continue
                    if not np.isclose(float(g['mass'][i]),ref['mass'],rtol=1e-6):
                        continue
                    if old_uid in matches:
                        raise RuntimeError(f'Ambiguous cross-match: {old_uid}')
                    tree=int(np.searchsorted(starts,i,side='right')-1)
                    assert starts[tree] <= i < starts[tree]+sizes[tree]
                    matches[old_uid]=dict(old_uid=old_uid,new_start_uid=int(g['uid'][i]),
                        halo_finder_id=ref['halo_id'],batch=batch['batch'],tree_index=tree,
                        index=int(i),tree_start=int(starts[tree]),tree_size=int(sizes[tree]),
                        raw_file=batch['path'],mass_ratio=float(g['mass'][i])/ref['mass'],
                        position_max_delta=float(np.max(abs(position-ref['position']))))
    if set(matches) != set(references):
        raise RuntimeError(f'Unmatched original halos: {set(references)-set(matches)}')
    root.mkdir(parents=True)
    pd.DataFrame(matches.values()).to_csv(root/'crossmatch.csv',index=False)
    shutil.copy2(OLD/'timing.json',root/'timing.json')
    with h5py.File(workflow.SAFE/f'star_{workflow.STAR}_radius.h5') as f:
        cosmology=[float(f.attrs[k]) for k in ['omega_matter','omega_lambda','hubble_constant']]
        cube_end=float(f['data/time'][-1]*f.attrs['time_unit']/MYR_S)
    global_scales=np.asarray(metadata['scales'])
    output=[]
    for old_uid in chosen.halo_uid:
        match=matches[old_uid]
        with h5py.File(match['raw_file']) as f:
            sl=slice(match['tree_start'],match['tree_start']+match['tree_size'])
            fields=['uid','desc_uid','halo_id','scale_factor','mass','Type','position_x','position_y','position_z']
            data={k:f['data'][k][sl] for k in fields}
        lookup={int(u):i for i,u in enumerate(data['uid'])}
        progenitors={}
        for i,desc in enumerate(data['desc_uid']):
            progenitors.setdefault(int(desc),[]).append(i)
        anchor=lookup[match['new_start_uid']]
        before=[]
        current=anchor
        while int(data['uid'][current]) in progenitors:
            current=max(progenitors[int(data['uid'][current])],key=lambda i:data['mass'][i])
            before.append(current)
            if len(before)>len(lookup):
                raise RuntimeError('Cycle in progenitor links')
        track=list(reversed(before))+[anchor]
        while int(data['desc_uid'][track[-1]]) != -1:
            desc=int(data['desc_uid'][track[-1]])
            if desc not in lookup:
                raise RuntimeError('Missing descendant')
            track.append(lookup[desc])
            if len(track)>len(lookup):
                raise RuntimeError('Cycle in descendant links')
        indices=np.asarray(track)
        uid=data['uid'][indices].astype(np.int64)
        scales=data['scale_factor'][indices].astype(float)
        snap=np.searchsorted(global_scales,scales)
        np.testing.assert_allclose(global_scales[snap],scales,rtol=0,atol=0)
        if not (np.diff(snap)==1).all():
            raise RuntimeError(f'Non-consecutive track: old UID {old_uid}')
        radiation_path=PRODUCTION/f"j21/b{match['batch']:04d}_t{match['tree_index']:05d}.h5"
        radiation=numeric_radiation(radiation_path).loc[uid]
        redshift=1/scales-1
        np.testing.assert_allclose(radiation.z,redshift,atol=1e-6,rtol=0)
        np.testing.assert_array_equal(radiation.snap,snap)
        j=radiation.J21_mean_total.to_numpy()
        if not np.isfinite(j).all() or (j<0).any():
            raise RuntimeError('Invalid local intensity')
        # Keep the previous positive log-interpolation policy only if it cannot
        # silently bridge genuine zero-radiation rows during the model interval.
        age=redshift_to_age_s(redshift,*cosmology)/MYR_S
        if ((j==0)&(age>=153.3)&(age<=cube_end)).any():
            raise RuntimeError(f'Zero intensity requires explicit interpolation policy: {old_uid}')
        if age[-1] < cube_end:
            raise RuntimeError(f'Track does not cover cube endpoint: {old_uid}')
        merger=[]
        for prev,nxt in zip(track[:-1],track[1:]):
            parents=progenitors[int(data['uid'][nxt])]
            secondary=any(data['mass'][i]>data['mass'][prev] for i in parents if i!=prev)
            jump=float(data['mass'][nxt]/data['mass'][prev])
            if secondary or jump>4:
                merger.append(dict(snap=int(np.searchsorted(global_scales,data['scale_factor'][nxt])),
                                   cosmic_time_Myr=float(redshift_to_age_s(1/float(data['scale_factor'][nxt])-1,*cosmology)/MYR_S),
                                   from_uid=int(data['uid'][prev]),to_uid=int(data['uid'][nxt]),
                                   secondary_progenitor=bool(secondary),mass_jump=jump))
        case=root/f'halo_uid{old_uid}'
        case.mkdir()
        frame=pd.DataFrame(dict(snap=snap,z=redshift,cosmic_age_Gyr=age/1000,
                               uid=uid,desc_uid=data['desc_uid'][indices],mass_msun=data['mass'][indices],
                               inside_grid=True,J21_local_total=j,
                               J21_local_pop2=radiation.J21_mean_pop2.to_numpy(),
                               J21_local_pop3=radiation.J21_mean_pop3.to_numpy()))
        for k in 'xyz':frame[f'{k}_boxfrac']=data[f'position_{k}'][indices]
        frame.to_csv(case/'trajectory.csv',index=False)
        (case/'merger_events.json').write_text(json.dumps(merger,indent=2)+'\n')
        states=np.where(j>12,1,np.where(j<8,-1,0)); states=states[states!=0]
        output.append(dict(halo_uid=old_uid,new_start_uid=match['new_start_uid'],
                           measured_start_Myr=age[0],measured_end_Myr=age[-1],
                           min_mass_msun=float(frame.mass_msun.min()),max_mass_msun=float(frame.mass_msun.max()),
                           final_uid=int(uid[-1]),robust_crossings=int(np.count_nonzero(np.diff(states))),
                           radiation_file=str(radiation_path),merger_flags=len(merger),
                           zero_local_samples=int(np.count_nonzero(j==0))))
        print(f"Matched old {old_uid} -> new {match['new_start_uid']}: {len(frame)} samples, {age[0]:.2f}-{age[-1]:.2f} Myr",flush=True)
    pd.DataFrame(output).to_csv(root/'selected_halos.csv',index=False)
    (root/'radiation_provenance.json').write_text(json.dumps(dict(production=str(PRODUCTION),
        field='J21_mean_total',method='completed post-processing iteration1 input; external-only shell mean',
        background='existing Agarwal table, added once',beta='existing beta_box_per_snapshot.csv retained for a controlled conversion',
        identity='halo_id and scale factor with mass and position validation',
        continuation='main progenitor before matched anchor; descendants after anchor, including post-merger hosts'),indent=2)+'\n')


def plot_histories(root):
    selected=pd.read_csv(root/'selected_halos.csv')
    timing=json.loads((root/'timing.json').read_text())
    fig,axes=plt.subplots(5,2,figsize=(14,16),sharex=True,constrained_layout=True)
    for ax,row in zip(axes.flat,selected.itertuples()):
        case=root/f'halo_uid{row.halo_uid}'
        raw=pd.read_csv(case/'trajectory.csv')
        new=pd.read_csv(case/'radiation_history.csv')
        old=pd.read_csv(OLD/case.name/'radiation_history.csv')
        ax.plot(raw.cosmic_age_Gyr*1000,raw.J21_local_total,color='#1976b8',lw=1,label='New measured shell J21')
        ax.plot(new.cosmic_time_Myr,new.J21_FOGGIE_local,color='#b34030',lw=1,label='New cube input')
        ax.plot([new.cosmic_time_Myr.iloc[-1],timing['endpoint_8000K_cosmic_Myr']],
                [new.J21_FOGGIE_local.iloc[-1]]*2,color='#b34030',lw=1,ls='--',label='New model held tail')
        ax.plot(old.cosmic_time_Myr,old.J21_FOGGIE_local,color='0.5',lw=1,label='Old cube input')
        ax.axhline(10,color='black',ls=':',label='Jcrit=10')
        ax.axvline(new.cosmic_time_Myr.iloc[-1],color='0.4',ls='--',label='Unchanged cube end')
        for event in json.loads((case/'merger_events.json').read_text()):
            ax.axvline(event['cosmic_time_Myr'],color='#bd8200',ls=':',alpha=.6)
        ax.set(yscale='symlog',xlim=(150,630),ylabel='Local unshielded J21',
               title=f'Old UID {row.halo_uid} -> Paper1 UID {row.new_start_uid}')
        ax.set_yscale('symlog',linthresh=.01)
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    for ax in axes[-1]:ax.set_xlabel('Cosmic time in cube cosmology [Myr]')
    fig.suptitle('Matched halos: new Paper1 histories; orange lines flag mergers/mass jumps')
    for ext in ['png','pdf']:fig.savefig(root/f'paper1_matched_j21_histories.{ext}',dpi=180)
    plt.close(fig)


def summarize(root):
    workflow.summarize(root, suite_label='Paper1 matched halo environments', new_label='New Paper1 shell histories')
    new=pd.read_csv(root/'metallicity_comparison.csv')
    old=pd.read_csv(OLD/'metallicity_comparison.csv')
    pairs=old[['halo_uid','outcome','critical_lZ']].merge(new[['halo_uid','outcome','critical_lZ']],
        on='halo_uid',suffixes=('_old','_paper1'),validate='one_to_one')
    pairs.to_csv(root/'old_vs_paper1_metallicity.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
    x=np.arange(len(pairs))
    for suffix,offset,color,label in [('old',-.12,'0.45','Previous cell-grid input'),
                                     ('paper1',.12,'#1976b8','New Paper1 shell input')]:
        outcome=pairs[f'outcome_{suffix}']
        y=np.where(outcome=='primordial',-6.3,np.where(outcome=='no collapse',-2.7,pairs[f'critical_lZ_{suffix}']))
        ax.scatter(x+offset,y,color=color,label=label,s=45)
    ax.set_xticks(x,pairs.halo_uid.astype(str),rotation=40)
    ax.set_yticks([-6.3,-6,-5,-4,-3,-2.7],['Z=0','<= -6','-5','-4','-3','No collapse'])
    ax.set(xlabel='Original halo UID (verified Paper1 matches)',ylabel=r'Critical $\log_{10}(Z/Z_\odot)$',
           ylim=(-6.5,-2.5),title=f'Star {workflow.STAR}: unchanged cube and model controls')
    ax.legend()
    ax.grid(alpha=.2)
    for ext in ['png','pdf']:fig.savefig(root/f'old_vs_paper1_metallicity.{ext}',dpi=200)
    plt.close(fig)
    print(pairs.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['extract','build','plot','summarize'])
    parser.add_argument('--output-root',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='extract':extract(args.output_root)
    elif args.action=='build':
        workflow.build_cubes(args.output_root)
        shutil.copy2(__file__,args.output_root/'provenance'/Path(__file__).name)
        plot_histories(args.output_root)
    elif args.action=='plot':plot_histories(args.output_root)
    else:summarize(args.output_root)
