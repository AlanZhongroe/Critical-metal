#!/usr/bin/env python3
"""Exact event-delimited square forcing on the matched background-only model."""
import argparse
import json
from pathlib import Path
from types import MethodType

import h5py
import numpy as np
from scipy.interpolate import interp1d
import yaml

from full_paper1_radiation import attach_full_radiation, FIELD, MYR_S


def pulse_intensity(time, on, off, amplitude, shape='square'):
    t=np.asarray(time,dtype=float)
    if shape=='square':return amplitude*((t>=on)&(t<off))
    if shape=='triangle':return amplitude*np.maximum(0.,1.-np.abs(2.*(t-on)/(off-on)-1.))
    raise ValueError(f'Unknown pulse shape: {shape}')


def attach_pulse(model, case):
    spec=json.loads((case/'pulse.json').read_text())
    with h5py.File(case/'pulse_radiation.h5') as f:
        absolute=f['cosmic_time_Myr'][:]; beta=f['beta_local'][:]; fixed=f['fixed_shielding'][:]
    with h5py.File(case/'full_radiation.h5') as f:
        rates=f['paper1_full_radiation/active_kH2_s-1'][:]
    boundary=attach_full_radiation(model,case/'star_cubes/star_334267090_radius.h5')
    baseline_update=model.update_external_fields
    start=float(model.absolute_start_time.to('Myr'))
    unit=float(model.fc.chemistry_data.time_units)/MYR_S
    on=spec['start_fraction']*float(model.final_time)
    off=spec['end_fraction']*float(model.final_time)
    shape=spec.get('shape','square')
    events=np.linspace(on,off,spec.get('forcing_subintervals',400)+1) if shape=='triangle' else [on,off]
    realistic=None
    if spec.get('outside_policy')=='realistic_history':
        with h5py.File(case/'pulse_radiation.h5') as f:
            realistic=f['J21_realistic_local'][:]
        assert realistic.shape==absolute.shape and np.isfinite(realistic).all() and (realistic>=0).all()
        history_events=(absolute-start)/unit
        events=np.r_[events,history_events[(history_events>=0)&(history_events<=float(model.final_time))]]
    model.events=np.unique(np.r_[model.events,events])
    def intensity_at(time):
        if realistic is not None and not on<=time<off:
            return float(np.interp(start+float(time)*unit,absolute,realistic))
        return float(pulse_intensity(time,on,off,spec['amplitude_J21'],shape))
    model.local_intensity_at=intensity_at
    state={}
    radius=model.external_data['radius']
    def project(values, used, xp):
        return interp1d(np.log(radius[used]),np.log(np.maximum(values[used],1e-50)),
                        fill_value='extrapolate')(xp)
    def update(self):
        # The baseline's late adapter must never anchor on a pulse-enhanced rate.
        if 'baseline' in state:self.fc[FIELD][:]=state['baseline']
        baseline_update()
        state['baseline']=self.fc[FIELD].copy()
        t=float(self.current_time)
        if t>=boundary and 'late_radius' not in state:
            state['late_radius']=np.log(np.asarray(self.current_radius).copy())
        intensity=intensity_at(t)
        if intensity==0:return
        age=start+t*unit
        local=1.38e-12*np.interp(age,absolute,beta)*intensity*fixed
        ed=self.external_data
        if t<boundary:
            lo=self.get_lower_time_bin(t);hi=self.get_upper_time_bin(t)
            weight=(t-ed['time'][lo])/(ed['time'][hi]-ed['time'][lo])
            xp=np.log(self.current_radius)
            logs=[];total=[]
            for index in [lo,hi]:
                profile=ed[FIELD][index];used=ed['used_bins'][index]
                logs.append(project(profile,used,xp))
                # Grackle external rates are per code time; companion rates are s^-1.
                total.append(project(profile+local*float(self.fc.chemistry_data.time_units),used,xp))
            correction=(1-weight)*(total[0]-logs[0])+weight*(total[1]-logs[1])
        else:
            i=int(np.clip(np.searchsorted(absolute,age,side='right')-1,0,len(absolute)-2))
            w=np.clip((age-absolute[i])/(absolute[i+1]-absolute[i]),0.,1.)
            profile=np.exp((1-w)*np.log(np.maximum(rates[i],1e-50))+w*np.log(np.maximum(rates[i+1],1e-50)))
            used=ed['used_bins'][-1];xp=state['late_radius']
            correction=project(profile+local,used,xp)-project(profile,used,xp)
        self.fc[FIELD][:]=state['baseline']*np.exp(correction)
    model.update_external_fields=MethodType(update,model)
    model.pulse_on_code=on;model.pulse_off_code=off
    model.pulse_spec=spec
    original_solve=model.solve_chemistry
    model.received_local_integral_J21_Myr=0.
    def solve(self,dt):
        t0=float(self.current_time);t1=t0+float(dt)
        intensity=intensity_at(t0)
        original_solve(dt)
        if realistic is None:
            dose=intensity*float(dt)*unit
        else:
            # Integrate continuous outside segments separately from exact pulse jumps.
            cuts=np.unique(np.r_[t0,model.events[(model.events>t0)&(model.events<t1)],t1])
            dose=0.
            for left,right in zip(cuts[:-1],cuts[1:]):
                if on<=(left+right)/2<off:dose+=spec['amplitude_J21']*(right-left)*unit
                else:dose+=.5*(np.interp(start+left*unit,absolute,realistic)+np.interp(start+right*unit,absolute,realistic))*(right-left)*unit
        self.received_local_integral_J21_Myr+=dose
    model.solve_chemistry=MethodType(solve,model)
    return boundary


def smoke_sample_times(on, off, boundary, final_time, eps=1e-7):
    if not (np.isfinite([on,off,boundary,final_time]).all() and 0<=on<=off<=final_time and final_time>0):
        raise ValueError('Invalid pulse or model time interval')
    candidates=[0.,on-eps,on,on+.25*(off-on),(on+off)/2,on+.75*(off-on),off-eps,off,
                off+eps,boundary-eps,boundary,final_time]
    # A zero-width window means unmodified forcing, so sample its full history.
    if on==off:candidates.extend(np.linspace(0.,final_time,5))
    return sorted(set(float(t) for t in candidates if 0<=t<=final_time))


def smoke(data,parameters,case):
    from yt_p2p.models import create_model
    control=create_model(data,parameters,metallicity=1e-4)
    probe=create_model(data,parameters,metallicity=1e-4)
    attach_full_radiation(control,case/'star_cubes/star_334267090_radius.h5')
    boundary=attach_pulse(probe,case)
    on,off=probe.pulse_on_code,probe.pulse_off_code
    eps=1e-7
    points=smoke_sample_times(on,off,boundary,float(probe.final_time),eps)
    checks=[]
    for t in points:
        for m in [control,probe]:m.current_time=t;m.update_external_fields()
        assert np.isfinite(control.fc[FIELD]).all() and np.isfinite(probe.fc[FIELD]).all()
        for field in control.fc:
            if field!=FIELD:np.testing.assert_array_equal(control.fc[field],probe.fc[field])
        intensity=probe.local_intensity_at(t)
        active=intensity>0
        if not active:np.testing.assert_allclose(probe.fc[FIELD],control.fc[FIELD],rtol=1e-12,atol=0)
        else:
            assert np.all(probe.fc[FIELD]>=control.fc[FIELD]*(1-1e-12))
            if intensity>probe.pulse_spec['amplitude_J21']*1e-6:
                assert np.any(probe.fc[FIELD]>control.fc[FIELD]*(1+1e-8))
        saved=probe.fc[FIELD].copy();probe.update_external_fields()
        np.testing.assert_allclose(saved,probe.fc[FIELD],rtol=1e-12,atol=0)
        checks.append(dict(time_code=t,pulse_active=active,J21_local=intensity))
    assert on in probe.events and off in probe.events
    if probe.pulse_spec.get('shape')=='triangle':
        assert np.isclose(probe.events,(on+off)/2,atol=1e-12).any()
        inside=probe.events[(probe.events>=on)&(probe.events<=off)]
        assert np.diff(inside).max()<=(off-on)/probe.pulse_spec.get('forcing_subintervals',400)*(1+1e-10)
    probe.current_time=max(0,on-eps)
    if on>0:assert probe.remaining_time<=on-probe.current_time+1e-12
    return dict(passed=True,nonradiation_fields_exact=True,zero_local_matches_control=True,
                sampled_times_within_model=True,zero_width_control=bool(on==off),
                outside_policy=probe.pulse_spec.get('outside_policy','zero'),
                edges_are_events=True,no_accumulated_local_rate=True,checks=checks)


def main():
    from yt_p2p.models import initialize_model_set,create_model
    from run_metallicity_grid_fixed_legacy_finaltime import BASE_GRACKLE_PARAMETERS
    p=argparse.ArgumentParser();p.add_argument('--case-root',type=Path,required=True)
    p.add_argument('--smoke-only',action='store_true');p.add_argument('--grid-index',type=int,choices=range(62))
    a=p.parse_args();case=a.case_root
    spec=json.loads((case/'pulse.json').read_text())
    chemistry=dict(BASE_GRACKLE_PARAMETERS,primordial_chemistry=2)
    data,parameters=initialize_model_set(334267090,chemistry,data_dir=str(case/'star_cubes'))
    parameters['final_time']=spec['final_time_code']
    result=smoke(data,parameters,case)
    (case/'pulse_smoke.json').write_text(json.dumps(result,indent=2)+'\n')
    if a.smoke_only:return
    folder=case/'models_pc2/star_334267090';folder.mkdir(parents=True,exist_ok=True)
    (folder/'grackle_parameters.yaml').write_text(yaml.safe_dump(chemistry))
    (folder/'run_parameters.yaml').write_text(yaml.safe_dump(spec))
    grid=np.r_[-np.inf,np.linspace(-6,-3,61)]
    for index,lz in enumerate(grid):
        if a.grid_index is not None and index!=a.grid_index:continue
        label='-inf' if np.isneginf(lz) else f'{lz:.2f}'
        file=folder/f'model_lZ_{label}.h5'
        if file.exists():continue
        model=create_model(data,parameters,metallicity=None if np.isneginf(lz) else 10**lz)
        attach_pulse(model,case);model.name=f'{case.name}/model_lZ_{label}'
        model.evolve();model.save_as_dataset(filename=str(file))
        (folder/f'model_lZ_{label}_pulse_exposure.json').write_text(json.dumps(dict(
            received_local_integral_J21_Myr=model.received_local_integral_J21_Myr,
            prescribed_integral_J21_Myr=spec['integral_J21_Myr'],
            model_final_time_code=float(model.current_time)),indent=2)+'\n')
    if len(list(folder.glob('model_lZ_*.h5')))==62:(case/'COMPLETE').write_text('Pulse grid complete\n')


if __name__=='__main__':main()
