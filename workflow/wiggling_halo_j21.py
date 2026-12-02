#!/usr/bin/env python3
"""Select measured threshold-crossing halos and reuse the matched cube pipeline."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from artificial_j21_experiment import SOURCE, SAFE, ENDPOINTS, STAR, WORKFLOW
from plot_jcrit_exposure import time_above_threshold
from plot_multi_halo_j21_metallicity_comparison import read_outcome, time_weighted_mean

SURVEY = WORKFLOW.parents[1] / "cell_calculation/low_mass_halo_survey_to_starcube_end_relaxed"
BASE = Path("/cephfs/azhong/p2p_reproduce")
ART = BASE / "artificial_j21_star334267086_20261008"
EXPANDED = BASE / "artificial_j21_expanded_star334267086_20261008"
BACKGROUND = WORKFLOW.parents[1] / "cell_calculation/full_history_low_mass_halo_search_star334267081/trajectory_j21_uid7_to2657314/agarwal_background_star334267081_physical_z_with_beta.csv"


def select(root):
    if root.exists():
        raise FileExistsError(root)
    timing = json.loads((ART / "timing.json").read_text())
    start = timing["model_start_cosmic_Myr"]
    cube_end = timing["cube_end_cosmic_Myr"]
    data = pd.read_csv(SURVEY / "all_halo_j21_histories.csv")
    excluded = {2116, 7}
    for name in ["selected_expanded_metallicity_halos.csv", "selected_logspaced_j21_metallicity_halos.csv"]:
        excluded.update(pd.read_csv(SURVEY / name).start_uid)
    rows = []
    for uid, h in data.groupby("start_uid"):
        h = h.sort_values("cosmic_age_Gyr")
        if uid in excluded or not h.inside_grid.all():
            continue
        if h.mass_msun.min() < 1e5 or h.mass_msun.max() > 1e7:
            continue
        t = h.cosmic_age_Gyr.to_numpy() * 1000
        j = h.J21_local_total.to_numpy()
        if not np.isfinite(j).all() or (j < 0).any() or np.any(np.diff(t) <= 0):
            continue
        if t[0] > start or t[-1] < 370 or np.max(np.diff(h.snap)) > 1:
            continue
        mask = (t >= start) & (t <= cube_end)
        sample = j[mask]
        states = np.where(sample > 12, 1, np.where(sample < 8, -1, 0))
        states = states[states != 0]
        robust = int(np.count_nonzero(np.diff(states)))
        if robust < 2:
            continue
        stop = min(t[-1], cube_end)
        durations = time_above_threshold(t, j, [5., 20.], start, stop)
        rows.append(dict(halo_uid=int(uid), robust_crossings=robust,
                         threshold_crossings=int(np.count_nonzero(np.diff(sample > 10))),
                         near_fraction=(durations[0]-durations[1])/(stop-start),
                         final_J21=j[-1], measured_start_Myr=t[0], measured_end_Myr=t[-1],
                         min_mass_msun=h.mass_msun.min(), max_mass_msun=h.mass_msun.max(),
                         source_file=h.source_file.iloc[0], final_uid=int(h.uid.iloc[-1])))
    candidates = pd.DataFrame(rows)
    near = candidates[candidates.final_J21.between(5, 20)].sort_values(
        ["near_fraction", "robust_crossings"], ascending=False).head(6).copy()
    near["selection_group"] = "near-threshold endpoint"
    frequent = candidates[~candidates.halo_uid.isin(near.halo_uid)].sort_values(
        ["robust_crossings", "near_fraction"], ascending=False).head(4).copy()
    frequent["selection_group"] = "frequent crossings"
    chosen = pd.concat([near, frequent], ignore_index=True)
    if len(chosen) != 10:
        raise RuntimeError("Fewer than ten qualifying new histories; inspect selection")
    metadata = pd.read_csv(SURVEY / "halo_j21_rankings_with_relaxed_class.csv")
    chosen = chosen.merge(metadata[["start_uid", "status", "merger_snap", "selection_class"]],
                          left_on="halo_uid", right_on="start_uid", validate="one_to_one")
    root.mkdir(parents=True)
    candidates.to_csv(root / "candidate_screen.csv", index=False)
    chosen.to_csv(root / "selected_halos.csv", index=False)
    (root / "timing.json").write_text(json.dumps(timing, indent=2)+"\n")
    for uid in chosen.halo_uid:
        case = root / f"halo_uid{uid}"
        case.mkdir()
        data[data.start_uid==uid].sort_values("snap").to_csv(case / "trajectory.csv", index=False)
    print(chosen[["halo_uid", "robust_crossings", "near_fraction", "final_J21", "selection_group"]].to_string(index=False), flush=True)


def prepare(root):
    select(root)
    build_cubes(root)


def build_cubes(root):
    timing = json.loads((root / "timing.json").read_text())
    start, end = timing["model_start_cosmic_Myr"], timing["endpoint_8000K_cosmic_Myr"]
    tdyn = float(pd.read_csv(ART / "manifest.csv").reference_tdyn_Myr.iloc[0])
    with (ENDPOINTS / f"star_{STAR}/models_8000K.yaml").open() as f:
        final_time = float(yaml.safe_load(f)[STAR]["final_time"])
    rows = []
    for index, row in enumerate(pd.read_csv(root / "selected_halos.csv").itertuples()):
        uid = row.halo_uid
        case = root / f"halo_uid{uid}"
        def run(script, *args):
            with (case / "build.log").open("a") as log:
                subprocess.run([sys.executable, str(WORKFLOW / script), *map(str,args)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        run("build_starcube_uid2116_no_extension.py", "--input-star-cubes", SAFE,
            "--output-star-cubes", case / "unshielded", "--star-id", STAR,
            "--halo-uid", uid, "--trajectory-csv", case / "trajectory.csv",
            "--background-table", BACKGROUND, "--beta-table", WORKFLOW.parents[1] / "background/beta_box_per_snapshot.csv")
        with h5py.File(case / f"unshielded/star_{STAR}_radius.h5") as f:
            target = float(f.attrs["ASLOTH_target_cosmic_time_Myr"])
        run("apply_fixed_initial_self_shielding.py", "--source-cube-dir", case / "unshielded",
            "--safe-save-dir", SAFE, "--output-cube-dir", case / "star_cubes", "--star-id", STAR,
            "--halo-uid", uid, "--alpha", 1.1, "--required-target-cosmic-time-myr", target)
        run("audit_uid2116_no_extension_cube.py", "--safe-save-dir", SAFE,
            "--unshielded-dir", case / "unshielded", "--shielded-dir", case / "star_cubes",
            "--star-id", STAR, "--halo-uid", uid, "--output", case / "audit.json")
        h = pd.read_csv(case / f"unshielded/star_{STAR}_uid{uid}_history.csv")
        h.to_csv(case / "radiation_history.csv", index=False)
        t, j = h.cosmic_time_Myr.to_numpy(), h.J21_FOGGIE_local.to_numpy()
        above = float(time_above_threshold(t, j, [10.], start, end)[0])
        measured_stop = min(row.measured_end_Myr, timing["cube_end_cosmic_Myr"])
        rows.append(dict(task_id=index, case=case.name, halo_uid=uid, star_id=STAR,
                         final_time_code=final_time, audit_passed=True,
                         exposure_ratio=above/tdyn, exposure_Myr=above, reference_tdyn_Myr=tdyn,
                         integral_J21_Myr=time_weighted_mean(t,j,start,end)*(end-start),
                         measured_interval_integral_J21_Myr=time_weighted_mean(t,j,start,measured_stop)*(measured_stop-start)))
        print(f"UID {uid}: cube audit passed; exposure={above/tdyn:.4g}", flush=True)
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    provenance = root / "provenance"
    provenance.mkdir()
    for name in [Path(__file__).name, "build_starcube_uid2116_no_extension.py", "apply_fixed_initial_self_shielding.py",
                 "audit_uid2116_no_extension_cube.py", "run_metallicity_grid_fixed_legacy_finaltime.py",
                 "artificial_j21_array.slurm", "wiggling_halo_finalize.slurm", "submit_wiggling_halo_j21.sh", "WIGGLING_HALO_MEMO.md"]:
        shutil.copy2(WORKFLOW / name, provenance / name)
    histories(root)


def histories(root):
    chosen = pd.read_csv(root / "selected_halos.csv")
    timing = json.loads((root / "timing.json").read_text())
    start, end = timing["model_start_cosmic_Myr"], timing["endpoint_8000K_cosmic_Myr"]
    fig, axes = plt.subplots(5, 2, figsize=(14, 17), sharex=True, constrained_layout=True)
    for ax, row in zip(axes.flat, chosen.itertuples()):
        case = root / f"halo_uid{row.halo_uid}"
        raw = pd.read_csv(case / "trajectory.csv")
        h = pd.read_csv(case / "radiation_history.csv")
        ax.plot(raw.cosmic_age_Gyr*1000, raw.J21_local_total, '.', ms=3, color="#1976b8", label="Measured snapshots")
        grid = np.r_[start, h.cosmic_time_Myr[(h.cosmic_time_Myr>start)&(h.cosmic_time_Myr<end)], end]
        ax.plot(grid, np.interp(grid,h.cosmic_time_Myr,h.J21_FOGGIE_local), color="#1976b8", lw=1, label="Cube-sampled local J21")
        ax.axhline(10, color="black", ls=":", lw=1.5, label=r"Chosen $J_{\rm crit}=10$")
        ax.axhspan(8,12,color="#d7b342",alpha=.18)
        ax.axvspan(row.measured_end_Myr,end,color="0.5",alpha=.12,label="Held beyond halo history")
        ax.axvline(timing["cube_end_cosmic_Myr"],color="0.4",ls="--",label="Cube end")
        ax.set(yscale="log",xlim=(start,end),ylabel="Local unshielded J21",
               title=f"UID {row.halo_uid}: {row.robust_crossings} robust crossings")
        ax.grid(alpha=.2)
    for ax in axes[-1]:
        ax.set_xlabel("Cosmic time [Myr]")
    axes[0,0].legend(fontsize=7)
    fig.suptitle(f"Measured FOGGIE histories around Jcrit=10; star {STAR}")
    for ext in ["png","pdf"]:
        fig.savefig(root / f"halo_j21_histories_with_jcrit.{ext}",dpi=180)
    for ax in axes.flat:
        ax.set_xlim(start, chosen.measured_end_Myr.max())
    fig.suptitle(f"Measured-interval zoom: FOGGIE histories around Jcrit=10; star {STAR}")
    for ext in ["png","pdf"]:
        fig.savefig(root / f"halo_j21_histories_measured_zoom.{ext}",dpi=180)
    plt.close(fig)


def summarize(root, suite_label="additional measured threshold-crossing environments", new_label="New crossing halos"):
    manifest = pd.read_csv(root / "manifest.csv")
    outcomes = []
    for row in manifest.itertuples():
        case = root / row.case
        models = case / f"models_pc2/star_{STAR}"
        if not (case / "COMPLETE").exists() or len(list(models.glob("model_lZ_*.h5"))) != 62:
            raise RuntimeError(f"Incomplete grid: {case}")
        label,value = read_outcome(models)
        outcomes.append(dict(case=row.case,outcome=label,critical_lZ=value))
    result = manifest.merge(pd.DataFrame(outcomes),on="case",validate="one_to_one")
    result.to_csv(root / "metallicity_comparison.csv",index=False)
    oldroot = SOURCE / "comparison_plots/star334267086_integrated_j21"
    old = pd.read_csv(oldroot / "metallicity_vs_integrated_j21.csv").merge(
        pd.read_csv(oldroot / "metallicity_vs_exposure.csv")[["halo_uid","comparison_t_above_Myr"]],on="halo_uid")
    old["exposure_ratio"] = old.comparison_t_above_Myr / manifest.reference_tdyn_Myr.iloc[0]
    old["integral_J21_Myr"] = old.integrated_J21_Myr
    artificial = pd.concat([pd.read_csv(p / "metallicity_comparison.csv") for p in [ART,EXPANDED]])
    fig,axes=plt.subplots(1,2,figsize=(14,6),constrained_layout=True)
    for ax,x,label in zip(axes,["exposure_ratio","integral_J21_Myr"],
                         [r"$t(J_{21}>10)/t_{\rm dyn,ref}$",r"$\int J_{21}\,dt$ [J21 Myr]"]):
        for data,color,marker,name in [(old,"0.6","o","Previous FOGGIE"),
                                      (artificial,"#829cad",".","Artificial histories"),
                                      (result,"#bc352e","D",new_label)]:
            y=np.where(data.outcome=="primordial",-6.3,np.where(data.outcome=="no collapse",-2.7,data.critical_lZ))
            ax.scatter(data[x],y,c=color,marker=marker,s=45,label=name)
            if data is result:
                for k,(_,row) in enumerate(data.iterrows()):
                    ax.annotate(str(row.halo_uid),(row[x],y[k]),xytext=(4,5+(k%3)*9),textcoords="offset points",fontsize=7)
        ax.set_xscale("symlog",linthresh=.001 if x=="exposure_ratio" else 1)
        ax.set(xlabel=label,ylabel=r"Critical $\log_{10}(Z/Z_\odot)$",ylim=(-6.5,-2.5))
        ax.set_yticks([-6.3,-6,-5,-4,-3,-2.7],["Z=0","<= -6","-5","-4","-3","No collapse"])
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle(f"Star {STAR}: {suite_label}")
    for ext in ["png","pdf"]:
        fig.savefig(root / f"wiggling_halo_metallicity_comparison.{ext}",dpi=200)
    plt.close(fig)
    print(result[["halo_uid","exposure_ratio","integral_J21_Myr","outcome"]].to_string(index=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","histories","summarize"])
    parser.add_argument("--output-root",type=Path,required=True)
    args=parser.parse_args()
    {"prepare":prepare,"histories":histories,"summarize":summarize}[args.action](args.output_root)
