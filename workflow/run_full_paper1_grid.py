#!/usr/bin/env python3
"""Run matched metallicities with full late Paper1 radiation and unchanged gas data."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from yt_p2p.models import initialize_model_set, create_model

from run_metallicity_grid_fixed_legacy_finaltime import BASE_GRACKLE_PARAMETERS
from full_paper1_radiation import attach_full_radiation, FIELD, STAR


def smoke(model_data, parameters, cube):
    control=create_model(model_data,parameters,metallicity=1e-4)
    probe=create_model(model_data,parameters,metallicity=1e-4)
    boundary=attach_full_radiation(probe,cube)
    for model in [control,probe]:
        model.current_time=boundary-1e-6
        model.update_external_fields()
    for field in control.fc:
        if field in probe.fc:
            np.testing.assert_array_equal(probe.fc[field],control.fc[field])
    probe.current_time=boundary
    probe.update_external_fields()
    np.testing.assert_allclose(probe.fc[FIELD],control.fc[FIELD],rtol=1e-12,atol=0)
    before={field:probe.fc[field].copy() for field in probe.fc}
    probe.current_time=float(probe.final_time)-1e-6
    probe.update_external_fields()
    for field in before:
        if field!=FIELD:np.testing.assert_array_equal(probe.fc[field],before[field])
    assert np.isfinite(probe.fc[FIELD]).all() and (probe.fc[FIELD]>=0).all()
    assert not np.allclose(probe.fc[FIELD],before[FIELD],rtol=1e-6,atol=0)
    return dict(passed=True,early_fields_exact=True,boundary_rate_continuous=True,
                only_late_RT_H2_changes=True,boundary_code=boundary,
                late_to_boundary_rate_ratio_min=float(np.min(probe.fc[FIELD]/before[FIELD])),
                late_to_boundary_rate_ratio_max=float(np.max(probe.fc[FIELD]/before[FIELD])))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case-root',type=Path,required=True)
    parser.add_argument('--final-time-code',type=float,required=True)
    parser.add_argument('--star-id',type=int,default=STAR)
    parser.add_argument('--primordial-chemistry',type=int,choices=[1,2],default=2)
    parser.add_argument('--smoke-only',action='store_true')
    parser.add_argument('--grid-index',type=int,choices=range(62),
                        help='Run one metallicity in a fresh process; keep all physics unchanged')
    args=parser.parse_args()
    star=args.star_id
    cubes=args.case_root/'star_cubes'
    pc=args.primordial_chemistry
    output=args.case_root/f'models_pc{pc}/star_{star}'
    output.mkdir(parents=True,exist_ok=True)
    chemistry=dict(BASE_GRACKLE_PARAMETERS,primordial_chemistry=pc)
    data,parameters=initialize_model_set(star,chemistry,data_dir=str(cubes))
    parameters['final_time']=args.final_time_code
    cube=cubes/f'star_{star}_radius.h5'
    if pc == 2:
        checks=smoke(data,parameters,cube)
    else:
        probe=create_model(data,parameters,metallicity=1e-4)
        assert 'H2I' not in probe.fc and 'H2II' not in probe.fc
        checks=dict(passed=True,primordial_chemistry=1,molecular_network_absent=True,
                    late_H2_rate_not_attached=True)
    (args.case_root/'late_radiation_smoke.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(checks,flush=True)
    if args.smoke_only:return
    (output/'grackle_parameters.yaml').write_text(yaml.safe_dump(chemistry))
    (output/'run_parameters.yaml').write_text(yaml.safe_dump(dict(data_dir=str(cubes),star_id=star,
        final_time_code=args.final_time_code,primordial_chemistry=pc,
        radiation_policy=('full Paper1 radiation; unchanged gas updates; boundary-anchored fixed radial projection'
                          if pc == 2 else 'Atomic-only network; H2 rate inactive; unchanged native gas/atomic feedback'))))
    grid=np.r_[-np.inf,np.linspace(-6,-3,61)]
    for index,lz in enumerate(grid):
        if args.grid_index is not None and index != args.grid_index:continue
        label='-inf' if np.isneginf(lz) else f'{lz:.2f}'
        filename=output/f'model_lZ_{label}.h5'
        if filename.exists():continue
        model=create_model(data,parameters,metallicity=None if np.isneginf(lz) else 10.**lz)
        if pc == 2:attach_full_radiation(model,cube)
        model.name=f'star_{star}/model_lZ_{label}'
        model.evolve()
        (output/f'model_lZ_{label}_radiation.json').write_text(json.dumps(dict(
            late_updates=getattr(model,'full_radiation_update_count',0),final_time_code=float(model.current_time)),indent=2)+'\n')
        model.save_as_dataset(filename=str(filename))
    expected={'-inf'} | {f'{x:.2f}' for x in grid[1:]}
    actual={p.stem.removeprefix('model_lZ_') for p in output.glob('model_lZ_*.h5')}
    if actual==expected:
        (args.case_root/'COMPLETE').write_text('Full radiation grid complete\n')


if __name__=='__main__':main()
