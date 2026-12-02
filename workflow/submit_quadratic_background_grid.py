#!/usr/bin/env python3
"""Submit covered quadratic-background cases, with smoke checks and final audit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

WORKFLOW = Path(__file__).resolve().parent
PYTHON = '/usr/local/anaconda/3.13/bin/python'


def run_case(row, code, smoke=False):
    command = [PYTHON, str(code/'run_full_paper1_grid.py'), '--case-root', row.output,
               '--star-id', str(row.star_id), '--final-time-code', str(row.final_time_code)]
    command += ['--primordial-chemistry',str(int(getattr(row,'primordial_chemistry',2)))]
    if smoke:
        subprocess.run(command+['--smoke-only'], check=True)
    else:
        from parallel_metallicity_workers import run_parallel
        run_parallel(row, code, PYTHON)


def stage(root, action):
    code = root/'code'
    rows = pd.read_csv(root/'tasks.csv')
    if action == 'smoke':
        for row in rows.itertuples():
            run_case(row, code, smoke=True)
        (root/'SMOKE_COMPLETE').write_text(f'All {len(rows)} revised companions passed model smoke checks.\n')
    elif action == 'grid':
        assert (root/'SMOKE_COMPLETE').exists()
        run_case(rows.iloc[int(os.environ['SLURM_ARRAY_TASK_ID'])], code)
    elif action == 'finalize':
        from summarize_single_star_metallicity_grid import max_ratio
        expected = ['-inf']+[f'{v:.2f}' for v in np.linspace(-6, -3, 61)]
        outcomes, failures = [], []
        for row in rows.itertuples():
            case = Path(row.output)
            folder = case/f'models_pc{int(getattr(row,"primordial_chemistry",2))}/star_{row.star_id}'
            missing = [label for label in expected if not (folder/f'model_lZ_{label}.h5').exists()]
            if missing or not (case/'COMPLETE').exists():
                failures.append(dict(star_id=row.star_id, halo_uid=row.halo_uid, missing=missing))
                continue
            ratios = [max_ratio(folder/f'model_lZ_{label}.h5') for label in expected]
            if not np.isfinite(ratios).all():
                failures.append(dict(star_id=row.star_id, halo_uid=row.halo_uid, error='nonfinite instability ratio'))
                continue
            result = pd.DataFrame(dict(lZ=[float(v) for v in expected], max_ratio=ratios))
            result['collapsed'] = result.max_ratio >= 1
            result.to_csv(folder/'quadratic_grid_outcomes.csv', index=False)
            collapsed = result[result.collapsed]
            critical = float(collapsed.lZ.iloc[0]) if len(collapsed) else None
            outcomes.append(dict(star_id=row.star_id, halo_uid=row.halo_uid, critical_lZ=critical,
                outcome='primordial' if ratios[0]>=1 else ('finite' if len(collapsed) else 'no_collapse'),
                lower_grid_limit=critical == -6., n_models=62))
        pd.DataFrame(outcomes).to_csv(root/'metallicity_results.csv', index=False)
        (root/'completion_audit.json').write_text(json.dumps(dict(completed=len(outcomes), expected=len(rows), failures=failures), indent=2)+'\n')
        if failures:
            raise RuntimeError(f'{len(failures)} incomplete/invalid grids; see completion_audit.json')
        (root/'ALL_COMPLETE').write_text(f'{len(rows)} grids, {len(rows)*62} models complete.\n')


def submit(parent):
    root = parent/'metallicity_submission'
    root.mkdir(exist_ok=False)
    (root/'code').mkdir(); (root/'logs').mkdir()
    for file in WORKFLOW.glob('*.py'):
        shutil.copy2(file, root/'code'/file.name)
    tasks = pd.read_csv(parent/'cube_manifest.csv')
    assert len(tasks)==70 and tasks.passed.all()
    tasks['final_time_code'] = [json.loads((parent/c/'configuration.json').read_text())['final_time_code'] for c in tasks.campaign]
    assert tasks.groupby('star_id').size().to_dict()=={334267086:32,334267090:38}
    assert not tasks.duplicated(['star_id','halo_uid']).any()
    tasks.to_csv(root/'tasks.csv', index=False)
    shell = '''#!/bin/bash
#SBATCH --partition=all
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
set -euo pipefail
export PYTHONPATH="/home/azhong/software_reproduce/yt_p2p:$RUN_ROOT/code:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/home/azhong/software_reproduce/grackle-p2p/src/clib/.libs:/usr/local/anaconda/3.13/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_${SLURM_JOB_ID}"
cd /home/azhong/software_reproduce/yt_p2p
/usr/local/anaconda/3.13/bin/python -u "$RUN_ROOT/code/submit_quadratic_background_grid.py" "$STAGE" --root "$RUN_ROOT"
'''
    script = root/'run.slurm'; script.write_text(shell)
    (root/'MEMO.md').write_text('''# Quadratic-background metallicity grids

70 covered cases only: star086 original32; star090 original32+additional6.
The six extra histories end at493.985557 Myr and do NOT cover star086's
620.880137 Myr endpoint. No hold or extrapolation authorized or introduced.
Both stars keep their saved PC1 8000K final_time; primordial_chemistry=2,
fixed-initial local shielding, unshielded background, unchanged gas histories.
Grid: Z=0 plus logZ=-6..-3 by0.05 (62 per case,4340 models).
512GB per halo; four concurrent tasks; fresh process per metallicity to release
memory. Global smoke preflight precedes the grid. A final audit checks all62
files and includes primordial collapse in its classification. Finalizer email
END/FAIL goes to AlanZhong@roe.ac.uk. Frozen scripts and submission commands
are saved. No results from previous backgrounds are reused.
''')
    hashes = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (root/'code').glob('*.py')}
    (root/'code_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    jobs = {}
    def launch(name, flags):
        cmd = ['sbatch','--parsable','--exclude=worker094', f'--job-name=quad_bg_{name}',
               f'--export=ALL,RUN_ROOT={root},STAGE={name}',
               f'--output={root}/logs/{name}_%A_%a.out', f'--error={root}/logs/{name}_%A_%a.err',
               *flags, str(script)]
        job = subprocess.check_output(cmd, text=True, timeout=90).strip().split(';')[0]
        jobs[name] = dict(job_id=job, command=cmd)
        (root/'submission.json').write_text(json.dumps(jobs, indent=2)+'\n')
        print(name, job, flush=True)
        return job
    smoke = launch('smoke', ['--mem=32G','--time=04:00:00'])
    grid = launch('grid', ['--mem=512G','--time=96:00:00','--array=0-69%4',
                          f'--dependency=afterok:{smoke}', '--kill-on-invalid-dep=yes'])
    launch('finalize', ['--mem=128G','--time=12:00:00',f'--dependency=afterany:{smoke}:{grid}',
                       '--mail-user=AlanZhong@roe.ac.uk','--mail-type=END,FAIL'])


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['submit','smoke','grid','finalize'])
    p.add_argument('--root',type=Path,required=True); a=p.parse_args()
    if a.action=='submit': submit(a.root)
    else: stage(a.root,a.action)
