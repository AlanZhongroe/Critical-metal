"""Independent subprocess workers with private outputs and atomic publication."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import h5py
import numpy as np


def validate(path):
    with h5py.File(path) as f:
        d = f['data']
        mbe, gas = d['bonnor_ebert_mass'][:], d['gas_mass'][:]
        assert mbe.size and gas.size
        assert np.isfinite(np.nanmax(gas[None, :] / mbe))


def run_parallel(row, code, python, indices=range(62), workers=None):
    case = Path(row.output).resolve()
    pc = int(getattr(row, 'primordial_chemistry', 2))
    output = case/f'models_pc{pc}/star_{row.star_id}'
    output.mkdir(parents=True, exist_ok=True)
    workers = workers or min(4, int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    assert 1 <= workers <= 4
    indices = list(indices)
    assert len(set(indices)) == len(indices) and all(0 <= i < 62 for i in indices)
    labels = ['-inf'] + [f'{x:.2f}' for x in np.linspace(-6, -3, 61)]
    with (case/'parallel_grid.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        work = case/'parallel_workers'
        work.mkdir(exist_ok=True)

        def run(index):
            label = labels[index]
            target = output/f'model_lZ_{label}.h5'
            if target.exists():
                validate(target)
                return
            private = Path(tempfile.mkdtemp(prefix=f'index{index:02d}_', dir=work))
            (private/'star_cubes').symlink_to(case/'star_cubes', target_is_directory=True)
            (private/'full_radiation.h5').symlink_to(case/'full_radiation.h5')
            cooling = Path('/home/azhong/software_reproduce/yt_p2p/cloudy_metals_2008_3D.h5')
            assert cooling.exists()
            (private/cooling.name).symlink_to(cooling)
            env = os.environ.copy()
            env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       NUMEXPR_NUM_THREADS='1', MPLCONFIGDIR=str(private/'mpl'))
            command = [python, str(Path(code).resolve()/'run_full_paper1_grid.py'),
                       '--case-root', str(private), '--star-id', str(row.star_id),
                       '--final-time-code', str(row.final_time_code),
                       '--primordial-chemistry', str(pc), '--grid-index', str(index)]
            with (private/'worker.log').open('w') as log:
                subprocess.run(command, cwd=private, env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            result = private/f'models_pc{pc}/star_{row.star_id}'
            validate(result/target.name)
            # Publish only closed, validated files, within the same filesystem.
            for p in result.glob(f'model_lZ_{label}_*.json'):
                os.replace(p, output/p.name)
            os.replace(result/target.name, target)
            return private

        with ThreadPoolExecutor(max_workers=workers) as pool:
            completed = list(pool.map(run, indices))
        # Only the coordinator writes shared metadata and completion markers.
        for private in completed:
            if private is None:
                continue
            result = private/f'models_pc{pc}/star_{row.star_id}'
            for name in ['grackle_parameters.yaml', 'run_parameters.yaml']:
                shutil.copy2(result/name, output/name)
            shutil.copy2(private/'late_radiation_smoke.json', case/'late_radiation_smoke.json')
            break
        (case/'parallel_execution.json').write_text(json.dumps(dict(
            workers=workers, indices=indices, independent_processes=True,
            private_directories=True, atomic_model_publication=True), indent=2))
        if len(indices) == 62:
            for label in labels:
                validate(output/f'model_lZ_{label}.h5')
            (case/'COMPLETE').write_text('All62 independent models validated after worker exit.\n')
