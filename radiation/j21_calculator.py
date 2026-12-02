#!/usr/bin/env python3
"""
Compute LW J21 on spherical shells around one target halo track or all branches.

This version can:
  1) keep the target halo track from one branches file
  2) read star tables from either:
       - one file via --stars
       - all tree folders under one or more batch directories via --stars_dirs
  3) sum contributions from all trees / all batches at each snapshot / shell radius
  4) read star tables from TSV/CSV and most common HDF5 layouts
  5) evaluate either:
       - one chosen branch
       - main branch only
       - all branches in the branches file

Typical use for all branches and all batches:
  python J21_radial_profile_vs_time_alltrees.py \
      --stars_dirs \
          /home/azhong/asloth_ref/batch_0000_output \
          /home/azhong/asloth_ref/batch_0001_output \
          /home/azhong/asloth_ref/batch_0002_output \
      --branches /home/azhong/asloth_ref/batch_0000_output/tree_0000_output_20260320_181358/branches_tree0000.csv \
      --use_all_branches \
      --bpass /home/azhong/asloth_ref/batch_0000_output/tree_0000_output_20260320_181358/age_edot.csv \
      --box_size_kpc 143885 \
      --rmin_kpc 0.05 \
      --rmax_kpc 300 \
      --nbins 30 \
      --nshell_points 64 \
      --out /home/azhong/asloth_ref/batch_0000_output/tree_0000_output_20260320_181358/J21_shell_field_vs_time_allbranches_allbatches.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, List, Tuple
import multiprocessing as mp
import numpy as np
import pandas as pd

try:
    import h5py
except Exception:
    h5py = None


# =====================================================================
# Constants (cgs)
# =====================================================================

KPC_TO_CM = 3.085677581e21
H_PLANCK = 6.62607015e-27
EV_TO_ERG = 1.602176634e-12

E_LW_MIN_EV = 11.2
E_LW_MAX_EV = 13.6

NU_LW_MIN = (E_LW_MIN_EV * EV_TO_ERG) / H_PLANCK
NU_LW_MAX = (E_LW_MAX_EV * EV_TO_ERG) / H_PLANCK
DNU_LW = NU_LW_MAX - NU_LW_MIN

E_AVG_EV = 0.5 * (E_LW_MIN_EV + E_LW_MAX_EV)
HNU_AVG = E_AVG_EV * EV_TO_ERG

SEC_PER_MYR = 1.0e6 * 365.25 * 24.0 * 3600.0


@dataclass
class GeometryConfig:
    use_box_fraction: bool = True
    box_size_kpc: float = 100000.0
    unit_kpc: float = 1.0
    positions_are_comoving: bool = False
    periodic: bool = True


# =====================================================================
# Readers
# =====================================================================

def _read_table_title_aware(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Cannot find table: {p}")

    suf = p.suffix.lower()

    if suf == ".tsv":
        df = pd.read_csv(p, sep="\t", comment="#")
    elif suf in {".csv", ".dat", ".txt"}:
        try:
            df = pd.read_csv(p, comment="#")
        except Exception:
            df = pd.read_csv(p, delim_whitespace=True, comment="#")
    elif suf in {".h5", ".hdf5"}:
        df = _read_hdf_flex(p)
    else:
        raise ValueError(f"Unsupported input format: {p.suffix}")

    df.columns = [str(c).strip() for c in df.columns]
    return df


def _read_hdf_flex(path: Path) -> pd.DataFrame:
    try:
        return pd.read_hdf(path)
    except Exception:
        pass

    for key in ["data", "df", "table", "stars", "/data", "/df", "/table", "/stars"]:
        try:
            return pd.read_hdf(path, key=key)
        except Exception:
            pass

    try:
        with pd.HDFStore(path, mode="r") as store:
            keys = store.keys()
            for key in keys:
                try:
                    out = store[key]
                    if isinstance(out, pd.DataFrame):
                        return out
                except Exception:
                    continue
    except Exception:
        pass

    if h5py is None:
        raise ValueError(f"Could not read HDF5 file {path}. Install h5py or convert to TSV.")

    with h5py.File(path, "r") as f:
        structured = []

        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                structured.append((name, obj))

        f.visititems(visitor)

        for _, ds in structured:
            try:
                arr = ds[()]
                if getattr(arr.dtype, "names", None):
                    return pd.DataFrame.from_records(arr)
            except Exception:
                pass

        for group_name in ["data", "stars", "table", "df", "/data", "/stars", "/table", "/df"]:
            if group_name in f:
                grp = f[group_name]
                if isinstance(grp, h5py.Group):
                    cols = {}
                    lengths = []
                    for k, v in grp.items():
                        if isinstance(v, h5py.Dataset) and v.ndim == 1:
                            cols[k] = v[()]
                            lengths.append(len(v))
                    if cols and len(set(lengths)) == 1:
                        return pd.DataFrame(cols)

        for group_name in ["stars", "/stars"]:
            if group_name in f:
                grp = f[group_name]
                nblocks = int(grp.attrs.get("nblocks", 0))
                cols = {}
                for iblock in range(nblocks):
                    items_name = f"block{iblock}_items"
                    values_name = f"block{iblock}_values"
                    if items_name not in grp or values_name not in grp:
                        continue
                    raw_items = grp[items_name][()]
                    items = [x.decode() if isinstance(x, bytes) else str(x) for x in raw_items]
                    vals = grp[values_name][()]
                    if vals.ndim == 1 and len(items) == 1:
                        cols[items[0]] = vals
                    elif vals.ndim == 2 and vals.shape[1] == len(items):
                        for j, item in enumerate(items):
                            cols[item] = vals[:, j]
                    elif vals.ndim == 2 and vals.shape[0] == len(items):
                        for j, item in enumerate(items):
                            cols[item] = vals[j, :]
                if cols:
                    return pd.DataFrame(cols)

        raise ValueError(f"Could not infer tabular layout from HDF5 file: {path}")


def read_star_table(path: str, zred_col: str = "z", zpos_col: str = "zpos") -> pd.DataFrame:
    df = _read_table_title_aware(path)
    lower = {c.lower(): c for c in df.columns}

    rename_map: Dict[str, str] = {}
    for key in [
        "pop", "mstar", "alive", "x", "y", "zpos", "snap",
        "uid", "bfid", "age_myr", "dt_since_form_sec",
        "formed_num", "num"
    ]:
        if key in lower:
            rename_map[lower[key]] = key

    if zred_col.lower() in lower:
        rename_map[lower[zred_col.lower()]] = "z"
    if zpos_col.lower() in lower:
        rename_map[lower[zpos_col.lower()]] = "zpos"

    df = df.rename(columns=rename_map)

    if "num" in df.columns and "formed_num" not in df.columns:
        df = df.rename(columns={"num": "formed_num"})

    if ("age_myr" not in df.columns) and ("dt_since_form_sec" in df.columns):
        df["age_myr"] = df["dt_since_form_sec"].astype(float) / SEC_PER_MYR

    required = ["pop", "mstar", "alive", "x", "y", "zpos", "snap"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Star table missing required column '{c}'. Columns seen: {list(df.columns)}")

    df["pop"] = df["pop"].astype(int)
    df["mstar"] = df["mstar"].astype(float)
    df["alive"] = df["alive"].astype(int)
    df["snap"] = df["snap"].astype(int)
    for c in ["x", "y", "zpos"]:
        df[c] = df[c].astype(float)

    if "z" in df.columns:
        df["z"] = df["z"].astype(float)
    if "age_myr" in df.columns:
        df["age_myr"] = df["age_myr"].astype(float)
    if "uid" in df.columns:
        df["uid"] = pd.to_numeric(df["uid"], errors="coerce").fillna(-1).astype(int)
    if "bfid" in df.columns:
        df["bfid"] = pd.to_numeric(df["bfid"], errors="coerce").fillna(-1).astype(int)
    if "formed_num" in df.columns:
        df["formed_num"] = pd.to_numeric(df["formed_num"], errors="coerce").fillna(1.0).astype(float)
    else:
        df["formed_num"] = 1.0

    return df


def read_bpass_edot_table(path: str) -> pd.DataFrame:
    df = _read_table_title_aware(path)
    lower = {c.lower(): c for c in df.columns}

    if "age_myr" in lower:
        df = df.rename(columns={lower["age_myr"]: "age_myr"})
    elif "age_yr" in lower:
        df = df.rename(columns={lower["age_yr"]: "age_yr"})
        df["age_myr"] = df["age_yr"].astype(float) / 1e6
    else:
        raise ValueError("BPASS table must contain age_myr or age_yr.")

    if "edot_erg_s_per_1e6msun" in lower:
        df = df.rename(columns={lower["edot_erg_s_per_1e6msun"]: "edot"})
    elif "edot" in lower:
        df = df.rename(columns={lower["edot"]: "edot"})
    else:
        raise ValueError("BPASS table must contain edot.")

    df["age_myr"] = df["age_myr"].astype(float)
    df["edot"] = df["edot"].astype(float)
    return df.sort_values("age_myr").reset_index(drop=True)


def read_branches_table(path: str) -> pd.DataFrame:
    df = _read_table_title_aware(path)
    required = [
        "branch_id", "branch_type", "uid", "Snap_idx", "z",
        "position_x", "position_y", "position_z", "virial_radius"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Branches table missing columns: {missing}")

    df = df.rename(columns={
        "Snap_idx": "snap",
        "position_x": "x",
        "position_y": "y",
        "position_z": "zpos",
        "virial_radius": "Rvir_kpc",
    })

    df["branch_id"] = df["branch_id"].astype(int)
    df["uid"] = df["uid"].astype(int)
    df["snap"] = df["snap"].astype(int)
    df["z"] = df["z"].astype(float)
    df["x"] = df["x"].astype(float)
    df["y"] = df["y"].astype(float)
    df["zpos"] = df["zpos"].astype(float)
    df["Rvir_kpc"] = df["Rvir_kpc"].astype(float)
    df["branch_type"] = df["branch_type"].astype(str)
    return df.sort_values(["branch_id", "snap"]).reset_index(drop=True)


def get_target_track(
    branches: pd.DataFrame,
    target_branch_id: Optional[int] = None,
    use_main_branch: bool = False,
    use_all_branches: bool = False,
) -> pd.DataFrame:
    if use_all_branches:
        return branches.sort_values(["branch_id", "snap"]).reset_index(drop=True)

    if use_main_branch:
        out = branches.loc[branches["branch_type"].str.lower() == "main"].copy()
        if out.empty:
            raise ValueError("No main branch found.")
        return out.sort_values("snap").reset_index(drop=True)

    if target_branch_id is None:
        raise ValueError("Must provide --target_branch_id or --use_main_branch or --use_all_branches")

    out = branches.loc[branches["branch_id"] == int(target_branch_id)].copy()
    if out.empty:
        raise ValueError(f"branch_id={target_branch_id} not found.")
    return out.sort_values("snap").reset_index(drop=True)


def collect_star_files(
    stars_dir: str,
    preferred_names: Tuple[str, ...] = ("star_tracks_positions.h5", "star_tracks_positions.tsv"),
) -> List[Path]:
    base = Path(stars_dir)
    if not base.exists():
        raise FileNotFoundError(f"--stars_dir does not exist: {base}")

    found: List[Path] = []
    patterns = (
        "tree_*_output_*",
        "tree_*_local_j21_fullbranches_*",
        "tree_*_iter_*",
        "tree_[0-9][0-9][0-9][0-9]",
    )
    seen = set()
    for pattern in patterns:
        for d in sorted(base.glob(pattern)):
            if not d.is_dir():
                continue
            picked = None
            for name in preferred_names:
                p = d / name
                if p.exists():
                    picked = p
                    break
            if picked is not None and picked not in seen:
                found.append(picked)
                seen.add(picked)

    if not found:
        raise FileNotFoundError(f"No star_tracks_positions.h5/tsv found under {base}")

    return found


def collect_star_files_many(
    stars_dirs: List[str],
    preferred_names: Tuple[str, ...] = ("star_tracks_positions.h5", "star_tracks_positions.tsv"),
) -> List[Path]:
    found: List[Path] = []

    for stars_dir in stars_dirs:
        found.extend(collect_star_files(stars_dir, preferred_names=preferred_names))

    found = sorted(set(found))

    if not found:
        raise FileNotFoundError("No star_tracks_positions.h5/tsv found under any provided --stars_dirs")

    return found


def load_many_star_tables(star_files: List[Path], zred_col: str = "z", zpos_col: str = "zpos") -> pd.DataFrame:
    dfs = []

    for i, path in enumerate(star_files, start=1):
        df = read_star_table(str(path), zred_col=zred_col, zpos_col=zpos_col)
        df["source_file"] = str(path)
        df["source_tree_dir"] = path.parent.name
        dfs.append(df)
        print(f"[LOAD {i:04d}/{len(star_files):04d}] {path} -> {len(df)} rows")

    out = pd.concat(dfs, ignore_index=True)
    print(f"[INFO] loaded {len(star_files)} star tables, combined rows = {len(out)}")
    return out


# =====================================================================
# Geometry helpers
# =====================================================================

def displacement_boxfraction(a: np.ndarray, b: np.ndarray, periodic: bool = True) -> np.ndarray:
    d = a - b
    if periodic:
        d = d - np.rint(d)
    return d


def radius_from_displacement_kpc(dxyz: np.ndarray, zred: Optional[float], geom: GeometryConfig) -> np.ndarray:
    if geom.use_box_fraction:
        r_frac = np.sqrt(np.sum(dxyz**2, axis=1))
        r_kpc = r_frac * geom.box_size_kpc
    else:
        r_kpc = np.sqrt(np.sum(dxyz**2, axis=1)) * geom.unit_kpc

    if geom.positions_are_comoving and (zred is not None) and np.isfinite(zred):
        r_kpc = r_kpc / (1.0 + float(zred))
    return r_kpc


def shell_points_fibonacci(npts: int) -> np.ndarray:
    if npts < 1:
        raise ValueError("npts must be >= 1")
    i = np.arange(npts, dtype=float)
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    theta = 2.0 * np.pi * i / phi
    z = 1.0 - 2.0 * (i + 0.5) / npts
    r_xy = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    x = r_xy * np.cos(theta)
    y = r_xy * np.sin(theta)
    return np.column_stack([x, y, z])


def add_displacement_to_center(center_xyz: np.ndarray, disp_xyz: np.ndarray, geom: GeometryConfig) -> np.ndarray:
    out = center_xyz + disp_xyz
    if geom.use_box_fraction and geom.periodic:
        out = np.mod(out, 1.0)
    return out


# =====================================================================
# LW models
# =====================================================================

def qlw_pop3_phot_s(m_msun: np.ndarray) -> np.ndarray:
    """LW photons/s per star; the caller applies the represented star count."""
    mass = np.asarray(m_msun, dtype=float)
    QLW = np.zeros_like(mass)
    valid = np.isfinite(mass) & (mass > 0)
    logM = np.log10(mass[valid])
    QLW[valid] = 10.0 ** (44.03 + 4.59 * logM - 0.77 * logM**2)
    return QLW


def j21_from_pop3(QLW_ph_s: np.ndarray, d_cm: np.ndarray, fesc: float) -> np.ndarray:
    d_cm = np.maximum(d_cm, 1e-30)
    # Point-source flux contributes F_nu/(4*pi) to angle-averaged intensity.
    J = (fesc / (4.0 * np.pi)) * (HNU_AVG / DNU_LW) * (QLW_ph_s / (4.0 * np.pi * d_cm**2))
    return J / 1e-21


def j21_from_pop2(
    edot_erg_s: np.ndarray,
    mstar_msun: np.ndarray,
    d_cm: np.ndarray,
    fesc: float,
    edot_norm_msun: float = 1e6,
) -> np.ndarray:
    d_cm = np.maximum(d_cm, 1e-30)
    Mnorm = mstar_msun / edot_norm_msun
    J = (fesc / (4.0 * np.pi)) * (edot_erg_s / DNU_LW) * (Mnorm / (4.0 * np.pi * d_cm**2))
    return J / 1e-21


# =====================================================================
# Main shell-field computation
# =====================================================================

def make_shell_radii(rmin_kpc: float, rmax_kpc: float, nbins: int, log_bins: bool) -> np.ndarray:
    if rmin_kpc <= 0:
        raise ValueError("rmin_kpc must be > 0.")
    if rmax_kpc <= rmin_kpc:
        raise ValueError("rmax_kpc must be > rmin_kpc.")
    if nbins < 1:
        raise ValueError("nbins must be >= 1.")
    if log_bins:
        edges = np.logspace(np.log10(rmin_kpc), np.log10(rmax_kpc), nbins + 1)
        return np.sqrt(edges[:-1] * edges[1:])
    else:
        edges = np.linspace(rmin_kpc, rmax_kpc, nbins + 1)
        return 0.5 * (edges[:-1] + edges[1:])

def process_one_target(args_tuple):
    (
        hrow_dict,
        stars,
        bpass,
        geom,
        fesc,
        shell_radii,
        unit_dirs,
        nshell_points,
        save_shell_points,
        shell_at_rvir,
    ) = args_tuple

    hrow = pd.Series(hrow_dict)

    snap_int = int(hrow["snap"])
    z_here = float(hrow["z"])
    center = np.array([[float(hrow["x"]), float(hrow["y"]), float(hrow["zpos"])]], dtype=float)
    target_uid = int(hrow["uid"])
    Rvir_kpc = float(hrow["Rvir_kpc"])
    branch_id = int(hrow["branch_id"])
    branch_type = str(hrow["branch_type"])

    age_tab = None
    edot_tab = None
    if bpass is not None:
        age_tab = bpass["age_myr"].to_numpy(dtype=float)
        edot_tab = bpass["edot"].to_numpy(dtype=float)

    rows = []
    shell_point_rows = []
    target_shell_radii = np.array([Rvir_kpc], dtype=float) if shell_at_rvir else shell_radii

    s_snap = stars.copy()


    if s_snap.empty:
        for ir, r_shell_kpc in enumerate(target_shell_radii):
            rows.append({
                "branch_id": branch_id,
                "branch_type": branch_type,
                "snap": snap_int,
                "z": z_here,
                "target_uid": target_uid,
                "Rvir_kpc": Rvir_kpc,
                "shell_index": ir,
                "r_shell_kpc": r_shell_kpc,
                "N_external_sources": 0,
                "J21_mean_pop3": 0.0,
                "J21_mean_pop2": 0.0,
                "J21_mean_total": 0.0,
                "J21_median_pop3": 0.0,
                "J21_median_pop2": 0.0,
                "J21_median_total": 0.0,
                "J21_sum_points_pop3": 0.0,
                "J21_sum_points_pop2": 0.0,
                "J21_sum_points_total": 0.0,
            })
        return rows, shell_point_rows

    star_xyz = s_snap[["x", "y", "zpos"]].to_numpy(dtype=float)

    if geom.use_box_fraction:
        d_center = displacement_boxfraction(
            star_xyz,
            np.repeat(center, len(s_snap), axis=0),
            periodic=geom.periodic,
        )
    else:
        d_center = star_xyz - np.repeat(center, len(s_snap), axis=0)

    r_star_kpc = radius_from_displacement_kpc(d_center, z_here, geom)
    s_snap["r_star_kpc"] = r_star_kpc

    for ir, r_shell_kpc in enumerate(target_shell_radii):
        s_ext = s_snap.loc[s_snap["r_star_kpc"] > r_shell_kpc].copy()

        if s_ext.empty:
            rows.append({
                "branch_id": branch_id,
                "branch_type": branch_type,
                "snap": snap_int,
                "z": z_here,
                "target_uid": target_uid,
                "Rvir_kpc": Rvir_kpc,
                "shell_index": ir,
                "r_shell_kpc": r_shell_kpc,
                "N_external_sources": 0,
                "J21_mean_pop3": 0.0,
                "J21_mean_pop2": 0.0,
                "J21_mean_total": 0.0,
                "J21_median_pop3": 0.0,
                "J21_median_pop2": 0.0,
                "J21_median_total": 0.0,
                "J21_sum_points_pop3": 0.0,
                "J21_sum_points_pop2": 0.0,
                "J21_sum_points_total": 0.0,
            })
            continue

        ext_xyz = s_ext[["x", "y", "zpos"]].to_numpy(dtype=float)
        ext_pop = s_ext["pop"].to_numpy(dtype=int)
        ext_mstar = s_ext["mstar"].to_numpy(dtype=float)
        ext_num = s_ext["formed_num"].to_numpy(dtype=float)

        if np.any(ext_pop == 2):
            if bpass is None:
                raise ValueError("Pop II stars present but no BPASS table provided.")
            if "age_myr" not in s_ext.columns:
                raise ValueError("Pop II requires age_myr (or dt_since_form_sec).")

        if geom.use_box_fraction:
            if geom.positions_are_comoving:
                r_frac = r_shell_kpc * (1.0 + z_here) / geom.box_size_kpc
            else:
                r_frac = r_shell_kpc / geom.box_size_kpc
            disp_shell = unit_dirs * r_frac
        else:
            if geom.positions_are_comoving:
                disp_shell = unit_dirs * (r_shell_kpc * (1.0 + z_here) / geom.unit_kpc)
            else:
                disp_shell = unit_dirs * (r_shell_kpc / geom.unit_kpc)

        shell_pts = add_displacement_to_center(center, disp_shell, geom)

        J_shell_pop3 = np.zeros(nshell_points, dtype=float)
        J_shell_pop2 = np.zeros(nshell_points, dtype=float)

        for ip in range(nshell_points):
            p = np.repeat(shell_pts[ip:ip + 1, :], len(s_ext), axis=0)

            if geom.use_box_fraction:
                d_sp = displacement_boxfraction(ext_xyz, p, periodic=geom.periodic)
            else:
                d_sp = ext_xyz - p

            d_kpc = radius_from_displacement_kpc(d_sp, z_here, geom)
            d_cm = np.maximum(d_kpc * KPC_TO_CM, 1e-30)

            is3 = (ext_pop == 3)
            if np.any(is3):
                QLW = qlw_pop3_phot_s(ext_mstar[is3]) * ext_num[is3]
                J_shell_pop3[ip] = np.sum(j21_from_pop3(QLW, d_cm[is3], fesc=fesc))

            is2 = (ext_pop == 2)
            if np.any(is2):
                age = s_ext.loc[is2, "age_myr"].to_numpy(dtype=float)
                age_safe = np.clip(age, np.min(age_tab), np.max(age_tab))
                edot_interp = np.interp(age_safe, age_tab, edot_tab)
                J_shell_pop2[ip] = np.sum(
                    j21_from_pop2(
                        edot_interp,
                        ext_mstar[is2] * ext_num[is2],
                        d_cm[is2],
                        fesc=fesc,
                        edot_norm_msun=1e6,
                    )
                )

            if save_shell_points:
                shell_point_rows.append({
                    "branch_id": branch_id,
                    "branch_type": branch_type,
                    "snap": snap_int,
                    "z": z_here,
                    "target_uid": target_uid,
                    "shell_index": ir,
                    "r_shell_kpc": r_shell_kpc,
                    "point_index": ip,
                    "J21_pop3": J_shell_pop3[ip],
                    "J21_pop2": J_shell_pop2[ip],
                    "J21_total": J_shell_pop3[ip] + J_shell_pop2[ip],
                    "N_external_sources": int(np.sum(ext_num)),
                })

        J_tot = J_shell_pop3 + J_shell_pop2

        rows.append({
            "branch_id": branch_id,
            "branch_type": branch_type,
            "snap": snap_int,
            "z": z_here,
            "target_uid": target_uid,
            "Rvir_kpc": Rvir_kpc,
            "shell_index": ir,
            "r_shell_kpc": r_shell_kpc,
            "N_external_sources": int(np.sum(ext_num)),
            "J21_mean_pop3": float(np.mean(J_shell_pop3)),
            "J21_mean_pop2": float(np.mean(J_shell_pop2)),
            "J21_mean_total": float(np.mean(J_tot)),
            "J21_median_pop3": float(np.median(J_shell_pop3)),
            "J21_median_pop2": float(np.median(J_shell_pop2)),
            "J21_median_total": float(np.median(J_tot)),
            "J21_sum_points_pop3": float(np.sum(J_shell_pop3)),
            "J21_sum_points_pop2": float(np.sum(J_shell_pop2)),
            "J21_sum_points_total": float(np.sum(J_tot)),
        })

    return rows, shell_point_rows


def read_snapshot_source_h5(path: str, snap: int) -> pd.DataFrame:
    if h5py is None:
        raise RuntimeError("h5py is required for --stars_snap_h5")
    group_name = f"snap_{int(snap):04d}"
    with h5py.File(path, "r") as h5:
        if group_name not in h5:
            return pd.DataFrame(columns=["pop", "mstar", "formed_num", "x", "y", "zpos", "snap", "z", "age_myr"])
        grp = h5[group_name]
        cols = {name: grp[name][()] for name in grp.keys()}
    df = pd.DataFrame(cols)
    for col in ["pop", "snap"]:
        if col in df.columns:
            df[col] = df[col].astype(int)
    if "formed_num" not in df.columns:
        df["formed_num"] = 1.0
    return df


def compute_shell_field_vs_time_snap_h5(
    stars_snap_h5: str,
    target_track: pd.DataFrame,
    bpass: Optional[pd.DataFrame],
    geom: GeometryConfig,
    fesc: float = 1.0,
    rmin_kpc: float = 0.05,
    rmax_kpc: float = 300.0,
    nbins: int = 30,
    log_bins: bool = True,
    nshell_points: int = 64,
    save_shell_points_path: Optional[str] = None,
    shell_at_rvir: bool = False,
) -> pd.DataFrame:
    shell_radii = make_shell_radii(rmin_kpc, rmax_kpc, nbins, log_bins)
    unit_dirs = shell_points_fibonacci(nshell_points)
    all_rows = []
    all_shell_point_rows = []
    last_snap = None
    stars_this_snap = None

    for _, hrow in target_track.sort_values(["snap", "branch_id"]).iterrows():
        snap_int = int(hrow["snap"])
        if last_snap != snap_int:
            stars_this_snap = read_snapshot_source_h5(stars_snap_h5, snap_int)
            last_snap = snap_int
            print(f"[SNAP_H5] snap={snap_int} live_sources={len(stars_this_snap)}", flush=True)
        task = (
            hrow.to_dict(),
            stars_this_snap,
            bpass,
            geom,
            fesc,
            shell_radii,
            unit_dirs,
            nshell_points,
            save_shell_points_path is not None,
            shell_at_rvir,
        )
        rows, shell_point_rows = process_one_target(task)
        all_rows.extend(rows)
        all_shell_point_rows.extend(shell_point_rows)

    if save_shell_points_path is not None:
        pd.DataFrame(all_shell_point_rows).to_csv(save_shell_points_path, index=False)
        print(f"[OK] wrote shell-point table: {save_shell_points_path}")

    return pd.DataFrame(all_rows).sort_values(["branch_id", "snap", "shell_index"]).reset_index(drop=True)

def compute_shell_field_vs_time(
    stars: pd.DataFrame,
    target_track: pd.DataFrame,
    bpass: Optional[pd.DataFrame],
    geom: GeometryConfig,
    fesc: float = 1.0,
    rmin_kpc: float = 0.05,
    rmax_kpc: float = 300.0,
    nbins: int = 30,
    log_bins: bool = True,
    nshell_points: int = 64,
    save_shell_points_path: Optional[str] = None,
    shell_at_rvir: bool = False,
    nproc: int = 1,
) -> pd.DataFrame:

    stars = stars.loc[stars["alive"] == 1].copy()
    stars["snap"] = stars["snap"].astype(int)

# pre-split once by snapshot
    stars_by_snap = {snap: df.copy() for snap, df in stars.groupby("snap", sort=False)}

    shell_radii = make_shell_radii(rmin_kpc, rmax_kpc, nbins, log_bins)
    unit_dirs = shell_points_fibonacci(nshell_points)

    tasks = []
    for _, hrow in target_track.sort_values(["snap", "branch_id"]).iterrows():
     snap_int = int(hrow["snap"])
     s_snap = stars_by_snap.get(snap_int, pd.DataFrame(columns=stars.columns))
     tasks.append((
        hrow.to_dict(),
        s_snap,
        bpass,
        geom,
        fesc,
        shell_radii,
        unit_dirs,
        nshell_points,
        save_shell_points_path is not None,
        shell_at_rvir,
      ))

    all_rows = []
    all_shell_point_rows = []

    if nproc <= 1:
        for task in tasks:
            rows, shell_point_rows = process_one_target(task)
            all_rows.extend(rows)
            all_shell_point_rows.extend(shell_point_rows)
    else:
        with mp.Pool(processes=nproc) as pool:
            for rows, shell_point_rows in pool.imap_unordered(process_one_target, tasks, chunksize=1):
                all_rows.extend(rows)
                all_shell_point_rows.extend(shell_point_rows)

    out_df = pd.DataFrame(all_rows).sort_values(["branch_id", "snap", "shell_index"]).reset_index(drop=True)

    if save_shell_points_path is not None:
       shell_df = pd.DataFrame(all_shell_point_rows)

       if save_shell_points_path.lower().endswith(".h5") or save_shell_points_path.lower().endswith(".hdf5"):
            write_j21_hdf5_h5py(save_shell_points_path, shell_df)
       else:
            shell_df.to_csv(save_shell_points_path, index=False)

    return out_df


# =====================================================================
# HDF5 writer without pytables
# =====================================================================

def write_j21_hdf5_h5py(out_path: str, out_df: pd.DataFrame) -> None:
    if h5py is None:
        raise RuntimeError("h5py is required to write HDF5 output without pytables")

    float_cols = [
        "z", "Rvir_kpc", "r_shell_kpc",
        "J21_mean_pop3", "J21_mean_pop2", "J21_mean_total",
        "J21_median_pop3", "J21_median_pop2", "J21_median_total",
        "J21_sum_points_pop3", "J21_sum_points_pop2", "J21_sum_points_total",
    ]
    int_cols = ["branch_id", "snap", "target_uid", "shell_index", "N_external_sources"]
    str_cols = ["branch_type"]

    missing = [c for c in float_cols + int_cols + str_cols if c not in out_df.columns]
    if missing:
        raise ValueError(f"Cannot write J21 HDF5; missing columns: {missing}")

    all_cols = [
        "branch_id", "branch_type", "snap", "z", "target_uid", "Rvir_kpc",
        "shell_index", "r_shell_kpc", "N_external_sources",
        "J21_mean_pop3", "J21_mean_pop2", "J21_mean_total",
        "J21_median_pop3", "J21_median_pop2", "J21_median_total",
        "J21_sum_points_pop3", "J21_sum_points_pop2", "J21_sum_points_total",
    ]

    float_values = out_df[float_cols].to_numpy(dtype=np.float64, copy=True)
    int_values = out_df[int_cols].to_numpy(dtype=np.int64, copy=True)
    branch_types = out_df["branch_type"].astype(str).to_numpy()
    branch_types = np.array([x.encode("utf-8") for x in branch_types], dtype=h5py.string_dtype(encoding="utf-8"))

    def fixed_ascii(values, width):
        return np.array([str(v).encode("ascii")[:width] for v in values], dtype=f"S{width}")

    with h5py.File(out_path, "w") as f:
        grp = f.create_group("j21")
        grp.attrs["CLASS"] = np.bytes_("GROUP")
        grp.attrs["TITLE"] = np.bytes_("")
        grp.attrs["VERSION"] = np.bytes_("1.0")
        grp.attrs["axis0_variety"] = np.bytes_("regular")
        grp.attrs["axis1_variety"] = np.bytes_("regular")
        grp.attrs["block0_items_variety"] = np.bytes_("regular")
        grp.attrs["block1_items_variety"] = np.bytes_("regular")
        grp.attrs["block2_items_variety"] = np.bytes_("regular")
        grp.attrs["encoding"] = np.bytes_("UTF-8")
        grp.attrs["errors"] = np.bytes_("strict")
        grp.attrs["nblocks"] = np.int64(3)
        grp.attrs["ndim"] = np.int64(2)
        grp.attrs["pandas_type"] = np.bytes_("frame")
        grp.attrs["pandas_version"] = np.bytes_("0.15.2")

        grp.create_dataset("axis0", data=fixed_ascii(all_cols, 20))
        grp.create_dataset("axis1", data=np.arange(len(out_df), dtype=np.int64))
        grp.create_dataset("block0_items", data=fixed_ascii(float_cols, 20))
        grp.create_dataset("block0_values", data=float_values)
        grp.create_dataset("block1_items", data=fixed_ascii(int_cols, 18))
        grp.create_dataset("block1_values", data=int_values)
        grp.create_dataset("block2_items", data=fixed_ascii(str_cols, 11))
        grp.create_dataset("block2_values", data=branch_types)

# =====================================================================
# CLI
# =====================================================================

def main():
    ap = argparse.ArgumentParser(
        description="Compute mean/median LW J21 on shells around one target halo track or all branches, optionally using stars from all trees and all batches."
    )

    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--stars", help="One star table file (TSV/CSV/HDF5)")
    src.add_argument(
        "--stars_dirs",
        nargs="+",
        help="One or more directories containing tree_*_output_* folders; one star_tracks_positions.* will be read from each tree folder",
    )
    src.add_argument("--stars_snap_h5", help="Snapshot-indexed HDF5 live-star source catalog built by build_iteration_source_h5.py")
    ap.add_argument("--nproc", type=int, default=1,
                help="Number of CPU processes for multiprocessing")
    ap.add_argument("--branches", required=True, help="Branches file for the target halo track")
    ap.add_argument("--target_branch_id", type=int, default=None)
    ap.add_argument("--use_main_branch", action="store_true")
    ap.add_argument("--use_all_branches", action="store_true")
    ap.add_argument("--bpass", default=None)
    ap.add_argument("--fesc", type=float, default=1.0)
    ap.add_argument("--zred_col", default="z")
    ap.add_argument("--zpos_col", default="zpos")
    ap.add_argument("--box_size_kpc", type=float, default=100000.0)
    ap.add_argument("--positions_are_comoving", action="store_true")
    ap.add_argument("--no_periodic", action="store_true")
    ap.add_argument("--rmin_kpc", type=float, default=0.05)
    ap.add_argument("--rmax_kpc", type=float, default=300.0)
    ap.add_argument("--nbins", type=int, default=30)
    ap.add_argument("--linear_bins", action="store_true")
    ap.add_argument("--nshell_points", type=int, default=64,
                    help="Number of angular sample points on each shell")
    ap.add_argument("--shell_at_rvir", action="store_true",
                    help="Evaluate one shell at each target halo physical virial radius")
    ap.add_argument("--out", default="J21_shell_field_vs_time.h5")
    ap.add_argument("--save_shell_points", default=None,
                    help="Optional CSV with one row per shell point")

    args = ap.parse_args()

    mode_count = int(bool(args.target_branch_id is not None)) + int(bool(args.use_main_branch)) + int(bool(args.use_all_branches))
    if mode_count != 1:
        raise ValueError("Choose exactly one of: --target_branch_id, --use_main_branch, --use_all_branches")

    stars = None
    if args.stars_dirs:
        star_files = collect_star_files_many(args.stars_dirs)
        print(f"[INFO] found {len(star_files)} star tables under all provided batch directories")
        stars = load_many_star_tables(star_files, zred_col=args.zred_col, zpos_col=args.zpos_col)
    elif args.stars:
        stars = read_star_table(args.stars, zred_col=args.zred_col, zpos_col=args.zpos_col)

    branches = read_branches_table(args.branches)
    bpass = read_bpass_edot_table(args.bpass) if args.bpass else None
    target_track = get_target_track(
        branches,
        target_branch_id=args.target_branch_id,
        use_main_branch=args.use_main_branch,
        use_all_branches=args.use_all_branches,
    )

    geom = GeometryConfig(
        use_box_fraction=True,
        box_size_kpc=float(args.box_size_kpc),
        unit_kpc=1.0,
        positions_are_comoving=bool(args.positions_are_comoving),
        periodic=not bool(args.no_periodic),
    )

    if args.stars_snap_h5:
        if int(args.nproc) != 1:
            print("[WARN] --stars_snap_h5 uses serial processing to keep memory bounded; ignoring --nproc", flush=True)
        out_df = compute_shell_field_vs_time_snap_h5(
            stars_snap_h5=args.stars_snap_h5,
            target_track=target_track,
            bpass=bpass,
            geom=geom,
            fesc=float(args.fesc),
            rmin_kpc=float(args.rmin_kpc),
            rmax_kpc=float(args.rmax_kpc),
            nbins=int(args.nbins),
            log_bins=not bool(args.linear_bins),
            nshell_points=int(args.nshell_points),
            save_shell_points_path=args.save_shell_points,
            shell_at_rvir=bool(args.shell_at_rvir),
        )
    else:
        out_df = compute_shell_field_vs_time(
            stars=stars,
            target_track=target_track,
            bpass=bpass,
            geom=geom,
            fesc=float(args.fesc),
            rmin_kpc=float(args.rmin_kpc),
            rmax_kpc=float(args.rmax_kpc),
            nbins=int(args.nbins),
            log_bins=not bool(args.linear_bins),
            nshell_points=int(args.nshell_points),
            save_shell_points_path=args.save_shell_points,
            shell_at_rvir=bool(args.shell_at_rvir),
            nproc=int(args.nproc),
        )
    if args.out.lower().endswith(".h5") or args.out.lower().endswith(".hdf5"):
        write_j21_hdf5_h5py(args.out, out_df)
    else:
        out_df.to_csv(args.out, index=False)

    print(f"[OK] wrote {args.out} ({len(out_df)} rows)")

if __name__ == "__main__":
    main()
