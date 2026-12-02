#!/usr/bin/env python3
"""Collect declared core sources and static local imports without simulation data."""
import ast
import csv
import hashlib
from importlib import metadata
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

REPO=Path(__file__).resolve().parents[2]
WORK=REPO/'scripts/orbit_j21_workflow'
OUT=REPO/'exports/paper1_core_pipeline'
P2P=Path('/home/azhong/software_reproduce/yt_p2p')
GRACKLE=Path('/home/azhong/software_reproduce/grackle-p2p')
CORE={
    'clean_middle_radiation.py':'Radiation sampling along halo histories',
    'paper1_matched_halo_cubes.py':'Catalogue matching and tree tracking',
    'build_starcube_uid2116_no_extension.py':'Radiation interpolation and dissociation conversion',
    'build_starcube_uid2116_allstar_8000K.py':'Imported time and interpolation utilities; legacy CLI not recommended',
    'replace_quadratic_background.py':'Revised background prescription',
    'clean_middle_metallicity.py':'Cube-building orchestration and audits',
    'apply_fixed_initial_self_shielding.py':'Fixed initial H2 shielding profile',
    'shield_background_all_halos.py':'Background/local shielding and precision-safe rate assembly',
    'native_on_both_shielded.py':'Optional native-LW restoration',
    'full_paper1_radiation.py':'Radiation companion and endpoint adapter',
    'run_full_paper1_grid.py':'Full-history metallicity runner',
    'run_metallicity_grid_fixed_legacy_finaltime.py':'Shared chemistry settings and fixed endpoint runner',
    'parallel_metallicity_workers.py':'Independent parallel execution',
    'submit_quadratic_background_grid.py':'Grid audit and collapse summary',
    'run_square_pulse_grid.py':'Optional artificial time-dependent radiation forcing',
    'hybrid_square_experiment.py':'Optional example campaign wrapper',
    'test_pulse_smoke_times.py':'Zero-width and endpoint regression tests',
}


def main():
    if (OUT/'MANIFEST.json').exists():raise FileExistsError('Snapshot already exists; do not silently replace it')
    OUT.mkdir(parents=True,exist_ok=True)
    files={};edges={}
    def add(source,destination,role):
        source=source.resolve()
        if not source.is_file():raise FileNotFoundError(source)
        if destination in files:
            assert files[destination][0]==source
            return
        files[destination]=(source,role)
    pending=list(CORE)
    seen=set()
    while pending:
        name=pending.pop()
        if name in seen:continue
        seen.add(name)
        path=WORK/name
        add(path,'workflow/'+name,CORE.get(name,'Imported workflow support module'))
        deps=set()
        for node in ast.walk(ast.parse(path.read_text())):
            modules=([node.module] if isinstance(node,ast.ImportFrom) and node.module else
                     [a.name for a in node.names] if isinstance(node,ast.Import) else [])
            for module in modules:
                local=module.split('.')[0]+'.py'
                if (WORK/local).is_file():
                    deps.add(local);pending.append(local)
        edges[name]=sorted(deps)
    calculator=Path('/cephfs/azhong/p2p_reproduce/paper1_range32_star334267090_20261016/history_inputs/j21_calculator.py')
    add(calculator,'radiation/j21_calculator.py','Frozen corrected calculator used by selected histories')
    add(REPO/'background/recalculate_paper1_beta.py','radiation/recalculate_paper1_beta.py','Spectral beta generation; use campaign-specific frozen tables')
    add(P2P/'calculate_H2_self_shielding_from_hdf5.py','shielding/calculate_H2_self_shielding_from_hdf5.py','Column and shielding kernel')
    for name in ['models.py','__init__.py']:
        add(P2P/'yt_p2p'/name,'external/yt_p2p/yt_p2p/'+name,'yt_p2p source excerpt')
    for name in ['COPYING.txt','CREDITS','setup.py']:
        add(P2P/name,'external/yt_p2p/'+name,'Upstream licence, credits or package metadata')
    for name in ['src/python/pygrackle/one_zone.py','src/python/pygrackle/fluid_container.py',
                 'src/clib/solve_chemistry.c','src/clib/solve_rate_cool_g.F','LICENSE','CITATION']:
        add(GRACKLE/name,'external/grackle/'+name,'Grackle source excerpt or upstream notice')
    add(REPO/'LICENSE.md','LICENSES/ASLOTH_LICENSE.md','Upstream ASLOTH licence; not a blanket licence for other projects')
    add(Path(__file__),'tools/package_core_pipeline.py','Snapshot construction provenance')
    patterns=[r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',r'gh[pousr]_[A-Za-z0-9]{30,}',
              r'github_pat_[A-Za-z0-9_]{30,}',r'AKIA[0-9A-Z]{16}']
    manifest=[]
    for dest,(source,role) in sorted(files.items()):
        content=source.read_bytes()
        assert len(content)<5_000_000,(source,'Unexpected large source file')
        text=content.decode('utf-8')
        assert not any(re.search(pattern,text) for pattern in patterns),f'Potential credential in {source}'
        if source.suffix=='.py':compile(text,str(source),'exec')
        target=OUT/dest;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
        digest=hashlib.sha256(content).hexdigest()
        assert hashlib.sha256(target.read_bytes()).hexdigest()==digest
        manifest.append(dict(path=dest,source=str(source),role=role,bytes=len(content),sha256=digest))
    (OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (OUT/'LOCAL_IMPORTS.json').write_text(json.dumps(edges,indent=2)+'\n')
    with (OUT/'CODE_INDEX.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','role']);w.writeheader()
        w.writerows({k:r[k] for k in ['path','role']} for r in manifest)
    versions={}
    for pkg in ['numpy','scipy','pandas','matplotlib','h5py','yt','unyt','PyYAML']:
        try:versions[pkg]=metadata.version(pkg)
        except metadata.PackageNotFoundError:versions[pkg]=None
    commits={str(p):subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()
             for p in [REPO,P2P,GRACKLE]}
    (OUT/'ENVIRONMENT.json').write_text(json.dumps(dict(python=sys.version,packages=versions,
        upstream_commits=commits,note='Working trees may contain modifications; MANIFEST hashes identify copied files.'),indent=2)+'\n')
    print(json.dumps(dict(folder=str(OUT),source_files=len(manifest),bytes=sum(r['bytes'] for r in manifest),
                          python_syntax='passed',credential_pattern_scan='no matches; not a comprehensive security audit'),indent=2))


if __name__=='__main__':main()
