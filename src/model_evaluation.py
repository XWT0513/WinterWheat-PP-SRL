#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PAMP manuscript revision V3. Archived original point predictions + explicitly
separate retrospective extensions. No claim of prospective validation.
Run --help for options; --self-test uses synthetic data only.
"""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_k,'4')
import argparse, json, hashlib, datetime, math, warnings, re
from pathlib import Path
from math import erf, sqrt, pi
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.linalg import solve_triangular
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent.parent
YEARS=list(range(2017,2024))
STATES=['KS','NE','OK']
WINDOWS=['-90_-45','-45_-15','-15_10','10_45']
PHENO_WINDOWS=tuple(WINDOWS)
DROUGHT_YEARS={2022,2023}
PRIOR_COL='Prior_EB'; BASE_COL='Fixed_ChampionFamily'; HIER_REF='S0_Ref_H8e'; MIXED_REF='S7_MixedEffect'; MAIN_REF='S9_Mixed75_25'
MODELS=[PRIOR_COL,BASE_COL,MIXED_REF,HIER_REF,MAIN_REF]
KEYS=['sample_key','year','fips','state_alpha','geo_lat','geo_lon','yield_t_ha']
DEFAULT_ROOT=ROOT


class DataLoader:
    def __init__(self, results_dir: Path, organized_dir: Path = None):
        self.results_dir = results_dir
        self.org = organized_dir
        self.index = None
        self.used = {}

        if self.org is None:
            opts = [
                p for p in results_dir.glob('PAMP_全部实验结果*')
                if (p / '00_论文汇总表' / '08_全部结果文件索引.csv').is_file()
            ]
            if opts:
                self.org = max(
                    opts,
                    key=lambda p: (p / '00_整理报告.json').stat().st_mtime
                    if (p / '00_整理报告.json').exists() else p.stat().st_mtime
                )
        if self.org:
            ix = self.org / '00_论文汇总表' / '08_全部结果文件索引.csv'
            if ix.exists():
                self.index = pd.read_csv(ix, dtype=str).fillna('')

    def resolve(self, exp: str, filename: str) -> Path:
        key = (exp, filename)
        if key in self.used:
            return Path(self.used[key])
        hits = []
        if self.index is not None:
            d = self.index
            q = d[
                (d.Experiment == exp)
                & (d.Source_File.str.replace('\\', '/', regex=False).str.split('/').str[-1] == filename)
                & (d.Status == 'copied')
            ]
            hits = [self.org / p for p in q.Output_File if (self.org / p).is_file()]
        if not hits:
            for folder in self.results_dir.glob(exp + '_*'):
                if folder.is_dir():
                    hits.extend(folder.rglob(filename))
        hits = list(dict.fromkeys(hits))
        if len(hits) != 1:
            raise FileNotFoundError(f'{exp}/{filename}: expected 1 file, found {len(hits)}')
        self.used[key] = str(hits[0])
        return hits[0]

    def load(self) -> tuple[pd.DataFrame, list[str], list[str]]:
        req = [
            'sample_key', 'year', 'fips', 'state_alpha', 'geo_lat', 'geo_lon',
            'yield_t_ha', PRIOR_COL, BASE_COL, HIER_REF, MIXED_REF, MAIN_REF
        ]
        d_main = pd.read_csv(
            self.resolve('E3_10', 'E3_10_Predictions_AllModels.csv'),
            usecols=req, dtype={'sample_key': str, 'fips': str},
            encoding='utf-8-sig', low_memory=False
        )
        d_phys = pd.read_csv(
            self.resolve('E3_8', 'E3_8_Physical_Features.csv'),
            dtype={'sample_key': str}, encoding='utf-8-sig', low_memory=False
        )
        check(not d_main.sample_key.duplicated().any(), 'Duplicate E3.10 keys')
        check(not d_phys.sample_key.duplicated().any() and set(d_main.sample_key)<=set(d_phys.sample_key),'E3.8 physical key mismatch')
        phys_cols = [c for c in d_phys.columns if c not in d_main.columns]
        d_phys = d_phys[['sample_key'] + phys_cols]

        d_phen = pd.read_csv(
            self.resolve('E3_8', 'E3_8_Phenology_Proxies.csv'),
            dtype={'sample_key': str}, encoding='utf-8-sig', low_memory=False
        )
        check(not d_phen.sample_key.duplicated().any() and set(d_main.sample_key)<=set(d_phen.sample_key),'E3.8 phenology key mismatch')
        phen_cols = [c for c in d_phen.columns if c not in d_main.columns and c not in phys_cols]
        d_phen = d_phen[['sample_key'] + phen_cols]

        df = (
            d_main.merge(d_phys, on='sample_key', how='left',validate='one_to_one')
                  .merge(d_phen, on='sample_key', how='left',validate='one_to_one')
                  .sort_values(['year', 'fips', 'sample_key'])
                  .reset_index(drop=True)
        )
        assert len(df) == 1112 and df.fips.nunique() == 218 and set(df.year) == set(YEARS)
        return df, phys_cols, phen_cols

def safe_row_nanmedian_std(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = arr.shape[0]
    med = np.full(n, np.nan)
    sd = np.full(n, np.nan)
    cnt = np.sum(np.isfinite(arr), axis=1)
    m1 = cnt >= 1
    m2 = cnt >= 2
    if np.any(m1):
        med[m1] = np.nanmedian(arr[m1], axis=1)
    if np.any(m2):
        sd[m2] = np.nanstd(arr[m2], axis=1, ddof=1)
    avail = cnt / max(arr.shape[1], 1)
    return med, sd, avail

def build_parsimonious_stress_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compact (<=10 features) dimensionless physiological stress matrix."""
    feats = {}
    for w in ['-45_-15', '-15_10', '10_45']:
        apar_c = f'state_{w}_APAR_per_observed_day'
        twv_c = f'state_{w}_APAR_TWV_per_observed_day'
        w_c = f'state_{w}_APAR_W_per_observed_day'
        vpd_c = f'state_{w}_APAR_VPD_per_observed_day'
        if apar_c in df.columns:
            apar = pd.to_numeric(df[apar_c], errors='coerce').to_numpy(float)
            denom = np.where(np.isfinite(apar) & (apar > 1e-4), apar, np.nan)
            if twv_c in df.columns:
                num = pd.to_numeric(df[twv_c], errors='coerce').to_numpy(float)
                feats[f'fTWV_{w}'] = np.clip(num / denom, 0.0, 1.5)
            if w_c in df.columns and w == '-15_10':
                num = pd.to_numeric(df[w_c], errors='coerce').to_numpy(float)
                feats['fW_heading'] = np.clip(num / denom, 0.0, 1.5)
            if vpd_c in df.columns and w == '10_45':
                num = pd.to_numeric(df[vpd_c], errors='coerce').to_numpy(float)
                feats['fVPD_fill'] = np.clip(num / denom, 0.0, 1.5)

    if 'fTWV_-15_10' in feats and 'fTWV_-45_-15' in feats:
        feats['delta_fTWV_head'] = feats['fTWV_-15_10'] - feats['fTWV_-45_-15']
    if 'fTWV_10_45' in feats and 'fTWV_-15_10' in feats:
        feats['delta_fTWV_fill'] = feats['fTWV_10_45'] - feats['fTWV_-15_10']

    peak_cols = [
        c for c in [
            'MODIS_modis_evi_peak_offset', 'MODIS_modis_lai_peak_offset',
            'S2_s2_evi_peak_offset', 'S2_s2_ndre_peak_offset'
        ] if c in df.columns
    ]
    if peak_cols:
        arr = df[peak_cols].apply(pd.to_numeric, errors='coerce').to_numpy(float)
        p_med, _, p_avail = safe_row_nanmedian_std(arr)
        feats['phen_peak_median'] = p_med
        feats['phen_sensor_avail'] = p_avail

    out = pd.DataFrame(feats, index=df.index)
    valid_cols = [c for c in out.columns if out[c].notna().mean() >= 0.50]
    return out[valid_cols].copy()

def standardize_split(X_df: pd.DataFrame, tr_mask: np.ndarray, te_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = X_df.to_numpy(float)
    p = X.shape[1]
    med = np.zeros(p)
    for j in range(p):
        col = X[tr_mask, j]
        fin = col[np.isfinite(col)]
        med[j] = float(np.median(fin)) if len(fin) > 0 else 0.0
    X_imp = np.where(np.isfinite(X), X, med[None, :])
    mu = X_imp[tr_mask].mean(axis=0)
    sd = X_imp[tr_mask].std(axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    Z = np.clip((X_imp - mu[None, :]) / sd[None, :], -4.0, 4.0)
    return Z[tr_mask], Z[te_mask]

def ridge_group_cv(
    X_tr: np.ndarray, y_tr: np.ndarray, groups_tr: np.ndarray, X_te: np.ndarray,
    alphas=(3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    p = X_tr.shape[1]
    eye = np.eye(p)
    uniq_g = np.unique(groups_tr)

    def _fit(X, y, a):
        ym = float(np.mean(y))
        w = np.linalg.solve(X.T @ X + a * eye, X.T @ (y - ym))
        return ym, w

    best_a, best_mse, best_oof = alphas[-1], np.inf, np.zeros_like(y_tr)
    for a in alphas:
        oof = np.zeros_like(y_tr)
        for g in uniq_g:
            mv = (groups_tr == g)
            ym, w = _fit(X_tr[~mv], y_tr[~mv], a)
            oof[mv] = ym + X_tr[mv] @ w
        mse = float(np.mean((oof - y_tr) ** 2))
        if mse < best_mse:
            best_mse, best_a, best_oof = mse, a, oof

    ym, w = _fit(X_tr, y_tr, best_a)
    return ym + X_te @ w, best_oof, best_a, w

def compute_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - np.sum(e ** 2) / ss_tot) if ss_tot > 1e-12 else np.nan
    rmse = float(np.sqrt(np.mean(e ** 2)))
    mae = float(np.mean(np.abs(e)))
    bias = float(np.mean(e))
    r = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 1e-12 and np.std(y) > 1e-12 else np.nan
    return dict(R2=r2, R=r, RMSE=rmse, MAE=mae, Bias=bias, RRMSE_pct=100.0 * rmse / float(y.mean()), N=int(len(y)))

def winkler_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.10) -> float:
    width = hi - lo
    pen_lo = (2.0 / alpha) * np.maximum(lo - y, 0.0)
    pen_hi = (2.0 / alpha) * np.maximum(y - hi, 0.0)
    return float(np.mean(width + pen_lo + pen_hi))

def paired_block_bootstrap(df: pd.DataFrame, cand: str, ref: str, block_col: str, n_boot=3000, seed=2026) -> dict:
    rng = np.random.default_rng(seed)
    blocks = df[block_col].unique()
    grp = {b: df[df[block_col] == b] for b in blocks}
    y0, c0, r0 = df['yield_t_ha'].to_numpy(float), df[cand].to_numpy(float), df[ref].to_numpy(float)
    obs_dr2 = compute_metrics(y0, c0)['R2'] - compute_metrics(y0, r0)['R2']
    obs_drmse = compute_metrics(y0, c0)['RMSE'] - compute_metrics(y0, r0)['RMSE']

    dr2, drmse = [], []
    for _ in range(n_boot):
        ch = rng.choice(blocks, size=len(blocks), replace=True)
        ys = np.concatenate([grp[b]['yield_t_ha'].to_numpy(float) for b in ch])
        cs = np.concatenate([grp[b][cand].to_numpy(float) for b in ch])
        rs = np.concatenate([grp[b][ref].to_numpy(float) for b in ch])
        sst = np.sum((ys - ys.mean()) ** 2)
        if sst <= 1e-12:
            continue
        dr2.append((1.0 - np.sum((cs - ys) ** 2) / sst) - (1.0 - np.sum((rs - ys) ** 2) / sst))
        drmse.append(np.sqrt(np.mean((cs - ys) ** 2)) - np.sqrt(np.mean((rs - ys) ** 2)))
    dr2, drmse = np.asarray(dr2), np.asarray(drmse)
    return dict(
        Candidate=cand, Reference=ref, Block=block_col,
        Delta_R2=obs_dr2, R2_CI025=float(np.percentile(dr2, 2.5)),
        R2_CI975=float(np.percentile(dr2, 97.5)), Prob_R2_Gain=float(np.mean(dr2 > 0.0)),
        Delta_RMSE=obs_drmse, RMSE_CI025=float(np.percentile(drmse, 2.5)),
        RMSE_CI975=float(np.percentile(drmse, 97.5))
    )

def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    R = 6371.0088
    p1, p2 = np.deg2rad(lat1)[:, None], np.deg2rad(lat2)[None, :]
    l1, l2 = np.deg2rad(lon1)[:, None], np.deg2rad(lon2)[None, :]
    a = np.sin((p2 - p1) / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def moran_by_year(df: pd.DataFrame, models: list[str], decay_km: float = 150.0) -> pd.DataFrame:
    rows = []
    for yr, g in df.groupby('year'):
        lat, lon = g['geo_lat'].to_numpy(float), g['geo_lon'].to_numpy(float)
        W = np.exp(-haversine_km(lat, lon, lat, lon) / decay_km)
        np.fill_diagonal(W, 0.0)
        s0, n = float(W.sum()), len(g)
        y = g['yield_t_ha'].to_numpy(float)
        for m in models:
            ec = (g[m].to_numpy(float) - y)
            ec = ec - ec.mean()
            denom = float(ec @ ec)
            mi = (n / s0) * float(ec @ W @ ec) / denom if denom > 1e-12 else np.nan
            rows.append(dict(Year=int(yr), Model=m, Moran_I=mi))
    return pd.DataFrame(rows)

def df_to_md(df: pd.DataFrame, float_fmt: int = 4) -> str:
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: f'{v:.{float_fmt}f}' if np.isfinite(v) else 'NaN')
    headers = '| ' + ' | '.join(map(str, d.columns)) + ' |'
    sep = '| ' + ' | '.join(['---'] * len(d.columns)) + ' |'
    lines = [headers, sep]
    for _, row in d.iterrows():
        lines.append('| ' + ' | '.join(map(str, row.values)) + ' |')
    return '\n'.join(lines)

# Optional tree families from the previous Complete System.
try:
    import lightgbm as lgb
    HAS_LGBM=True
except (ImportError, OSError): HAS_LGBM=False
try:
    import xgboost as xgb
    HAS_XGB=True
except (ImportError, OSError): HAS_XGB=False
try:
    from catboost import CatBoostRegressor
    HAS_CAT=True
except (ImportError, OSError): HAS_CAT=False
HAS_SHAP=False


def pairwise_sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B * B, axis=1, keepdims=True).T
    return np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)

def kmeans_spatial_blocks(lat: np.ndarray, lon: np.ndarray, k: int = 5, seed: int = 42) -> np.ndarray:
    pts = np.column_stack([lat, lon])
    pts_n = (pts - pts.mean(axis=0)) / np.maximum(pts.std(axis=0), 1e-6)
    rng = np.random.default_rng(seed)
    centers = [pts_n[rng.integers(0, len(pts_n))]]
    for _ in range(1, k):
        d2 = np.min([np.sum((pts_n - c) ** 2, axis=1) for c in centers], axis=0)
        probs = d2 / np.maximum(d2.sum(), 1e-12)
        centers.append(pts_n[rng.choice(len(pts_n), p=probs)])
    centers_arr = np.asarray(centers)
    labels = np.zeros(len(pts_n), dtype=int)
    for _ in range(50):
        dist = np.sum((pts_n[:, None, :] - centers_arr[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dist, axis=1)
        new_c = np.array([
            pts_n[labels == j].mean(axis=0) if np.any(labels == j) else centers_arr[j]
            for j in range(k)
        ])
        if np.allclose(new_c, centers_arr, atol=1e-6):
            break
        centers_arr = new_c
    return labels

def build_e38_physical_features(df_e38: pd.DataFrame, max_window_idx: int = 3) -> pd.DataFrame:
    """
    从 E3_8 原始物理/物候表构建纯外生特征（回顾性窗口代理；实际日期可用性须另行验证）：
      - 原始 APAR 生产力代理
      - 无量纲生理胁迫标量 f_T, f_W, f_VPD, f_TWV = APAR_X / APAR
      - 胁迫导致的生产力损失 d_X = APAR - APAR_X
      - 生育期转换冲击 (拔节->孕穗->抽穗->灌浆)、冠层增长率、衰老速率、生殖期均值/最弱值
      - 多源物候偏移与传感器一致性（仅在冠层峰值形成后的 idx >= 2 启用）
    """
    active_windows = PHENO_WINDOWS[: max_window_idx + 1]
    feats: Dict[str, np.ndarray] = {}
    n = len(df_e38)

    for w in active_windows:
        apar_col = f"state_{w}_APAR_per_observed_day"
        if apar_col in df_e38.columns:
            apar = pd.to_numeric(df_e38[apar_col], errors="coerce").to_numpy(dtype=float)
            feats[f"raw_{w}_APAR"] = apar
            denom = np.where(np.isfinite(apar) & (apar > 1e-4), apar, np.nan)
        else:
            apar = np.full(n, np.nan)
            denom = np.full(n, np.nan)

        for t in ("APAR_T", "APAR_W", "APAR_VPD", "APAR_TWV"):
            col = f"state_{w}_{t}_per_observed_day"
            if col in df_e38.columns:
                vals = pd.to_numeric(df_e38[col], errors="coerce").to_numpy(dtype=float)
                feats[f"raw_{w}_{t}"] = vals
                feats[f"stress_{w}_{t.replace('APAR_', 'f')}"] = np.clip(vals / denom, 0.0, 1.5)
                feats[f"loss_{w}_{t.replace('APAR_', 'd')}"] = apar - vals

            lcol = f"local_{w}_{t}_per_observed_day"
            if lcol in df_e38.columns:
                feats[f"local_{w}_{t}"] = pd.to_numeric(df_e38[lcol], errors="coerce").to_numpy(dtype=float)

    # 阶段转换动态冲击
    if max_window_idx >= 1:
        for k in ("fW", "fVPD", "fTWV"):
            c0, c1 = f"stress_-90_-45_{k}", f"stress_-45_-15_{k}"
            if c0 in feats and c1 in feats:
                feats[f"delta_boot_{k}"] = feats[c1] - feats[c0]

    if max_window_idx >= 2:
        for k in ("fT", "fW", "fVPD", "fTWV"):
            c1, c2 = f"stress_-45_-15_{k}", f"stress_-15_10_{k}"
            if c1 in feats and c2 in feats:
                feats[f"delta_head_{k}"] = feats[c2] - feats[c1]
        if "raw_-45_-15_APAR" in feats and "raw_-15_10_APAR" in feats:
            feats["canopy_growth_head"] = feats["raw_-15_10_APAR"] - feats["raw_-45_-15_APAR"]

    if max_window_idx >= 3:
        for k in ("fT", "fW", "fVPD", "fTWV"):
            c2, c3 = f"stress_-15_10_{k}", f"stress_10_45_{k}"
            if c2 in feats and c3 in feats:
                feats[f"delta_fill_{k}"] = feats[c3] - feats[c2]
        if "raw_-15_10_APAR" in feats and "raw_10_45_APAR" in feats:
            feats["senescence_rate"] = feats["raw_10_45_APAR"] - feats["raw_-15_10_APAR"]
        for k in ("fW", "fVPD", "fTWV"):
            c2, c3 = f"stress_-15_10_{k}", f"stress_10_45_{k}"
            if c2 in feats and c3 in feats:
                feats[f"repro_mean_{k}"] = 0.5 * (feats[c2] + feats[c3])
                feats[f"repro_min_{k}"] = np.fmin(feats[c2], feats[c3])

    # 物候偏移与多传感器峰期一致性（仅抽穗及之后可用）
    if max_window_idx >= 2:
        if "local_shift_supported" in df_e38.columns:
            feats["phen_supported"] = pd.to_numeric(df_e38["local_shift_supported"], errors="coerce").to_numpy(float)
        if "local_shift_days" in df_e38.columns:
            sh = pd.to_numeric(df_e38["local_shift_days"], errors="coerce").to_numpy(float)
            feats["phen_shift_days"] = sh
            feats["phen_abs_shift"] = np.abs(sh)
        peak_cols = [
            c for c in (
                "MODIS_modis_evi_peak_offset", "MODIS_modis_lai_peak_offset",
                "S2_s2_evi_peak_offset", "S2_s2_ndre_peak_offset",
            ) if c in df_e38.columns
        ]
        if peak_cols:
            arr = df_e38[peak_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            with np.errstate(all="ignore"):
                feats["phen_peak_median"] = np.nanmedian(arr, axis=1)
                feats["phen_peak_spread"] = np.nanstd(arr, axis=1)
                feats["phen_sensor_avail"] = np.isfinite(arr).mean(axis=1)

    if "geo_lat" in df_e38.columns and "geo_lon" in df_e38.columns:
        feats["geo_lat"] = pd.to_numeric(df_e38["geo_lat"], errors="coerce").to_numpy(float)
        feats["geo_lon"] = pd.to_numeric(df_e38["geo_lon"], errors="coerce").to_numpy(float)

    out = pd.DataFrame(feats, index=df_e38.index)
    return out

class HierarchicalEmpiricalBayesPrior:
    """分层经验贝叶斯先验: global -> state_shrink -> county_shrink，训练集内部留年生成 cross_prior。"""

    def __init__(self, state_shrink: float = 8.0, county_shrink: float = 1.5):
        self.state_shrink = float(state_shrink)
        self.county_shrink = float(county_shrink)
        self.global_mean_: float = 0.0
        self.state_means_: Dict[str, float] = {}
        self.county_means_: Dict[str, float] = {}

    def fit(self, y: np.ndarray, states: np.ndarray, fips: np.ndarray) -> "HierarchicalEmpiricalBayesPrior":
        y = np.asarray(y, dtype=float)
        self.global_mean_ = float(np.mean(y))
        self.state_means_, self.county_means_ = {}, {}
        for st in np.unique(states):
            m = states == st
            n = float(m.sum())
            self.state_means_[str(st)] = (n * float(np.mean(y[m])) + self.state_shrink * self.global_mean_) / (n + self.state_shrink)
        for fp in np.unique(fips):
            m = fips == fp
            n = float(m.sum())
            st = str(states[m][0])
            st_prior = self.state_means_.get(st, self.global_mean_)
            self.county_means_[str(fp)] = (n * float(np.mean(y[m])) + self.county_shrink * st_prior) / (n + self.county_shrink)
        return self

    def predict(self, states: np.ndarray, fips: np.ndarray) -> np.ndarray:
        return np.array([
            self.county_means_.get(str(fp), self.state_means_.get(str(st), self.global_mean_))
            for st, fp in zip(states, fips)
        ], dtype=float)

    def fit_cross_prior(
        self, y: np.ndarray, states: np.ndarray, fips: np.ndarray, years: np.ndarray
    ) -> np.ndarray:
        uniq = np.unique(years)
        if len(uniq) < 2:
            return self.fit(y, states, fips).predict(states, fips)
        cross_pi = np.empty(len(y), dtype=float)
        for yr in uniq:
            va = years == yr
            tr = ~va
            eb = HierarchicalEmpiricalBayesPrior(self.state_shrink, self.county_shrink).fit(y[tr], states[tr], fips[tr])
            cross_pi[va] = eb.predict(states[va], fips[va])
        return cross_pi

def compute_fold_management_features(
    y_tr: np.ndarray,
    st_tr: np.ndarray,
    fp_tr: np.ndarray,
    yr_tr: np.ndarray,
    st_q: np.ndarray,
    fp_q: np.ndarray,
    yr_q: np.ndarray,
    is_train_self: bool = False,
) -> pd.DataFrame:
    """严格在折内构造经验贝叶斯县域生产力/波动率代理（灌溉 vs 雨养缓冲代理），训练集按留年防泄露。"""

    def _est(yt, stt, fpt, stq, fpq):
        g_mu = float(np.mean(yt))
        g_sd = float(np.std(yt, ddof=1)) if len(yt) > 1 else 0.5
        s_mu, s_sd = {}, {}
        for s in np.unique(stt):
            m = stt == s
            s_mu[str(s)] = float(np.mean(yt[m]))
            s_sd[str(s)] = float(np.std(yt[m], ddof=1)) if m.sum() > 1 else g_sd
        m_prior = 2.0
        c_mu, c_sd = {}, {}
        for fp in np.unique(fpt):
            m = fpt == fp
            n = float(m.sum())
            s = str(stt[m][0])
            pm, ps = s_mu.get(s, g_mu), s_sd.get(s, g_sd)
            c_mu[str(fp)] = (n * float(np.mean(yt[m])) + m_prior * pm) / (n + m_prior)
            sd_val = float(np.std(yt[m], ddof=1)) if n >= 2 else ps
            c_sd[str(fp)] = (max(n - 1.0, 0.0) * sd_val + m_prior * ps) / (max(n - 1.0, 0.0) + m_prior)
        mean_arr = np.array([c_mu.get(str(f), s_mu.get(str(s), g_mu)) for f, s in zip(fpq, stq)], dtype=float)
        vol_arr = np.array([c_sd.get(str(f), s_sd.get(str(s), g_sd)) for f, s in zip(fpq, stq)], dtype=float)
        return pd.DataFrame({"mgmt_eb_mean": mean_arr, "mgmt_eb_vol": vol_arr})

    if not is_train_self or len(np.unique(yr_tr)) < 2:
        return _est(y_tr, st_tr, fp_tr, st_q, fp_q)

    out = pd.DataFrame(np.zeros((len(yr_q), 2), dtype=float), columns=["mgmt_eb_mean", "mgmt_eb_vol"])
    for yr in np.unique(yr_tr):
        va = yr_tr == yr
        tr = ~va
        out.iloc[va] = _est(y_tr[tr], st_tr[tr], fp_tr[tr], st_q[va], fp_q[va]).values
    return out

def add_management_stress_interactions(
    X_phys: pd.DataFrame, mgmt_df: pd.DataFrame, train_stats: Optional[Dict[str, Tuple[float, float]]] = None
) -> Tuple[pd.DataFrame, Dict[str, Tuple[float, float]]]:
    """基于折内标准化统计量，构造管理代理 × 核心生殖期胁迫交互项。"""
    out = pd.DataFrame(index=X_phys.index)
    stats = {} if train_stats is None else dict(train_stats)

    z_cols = {}
    for col in ("mgmt_eb_mean", "mgmt_eb_vol"):
        v = mgmt_df[col].to_numpy(dtype=float)
        if train_stats is None:
            mu, sd = float(np.nanmean(v)), max(float(np.nanstd(v)), 1e-6)
            stats[col] = (mu, sd)
        else:
            mu, sd = stats[col]
        z = np.clip((v - mu) / sd, -4.0, 4.0)
        z_cols[col] = z
        out[f"{col}_z"] = z

    stress_candidates = [
        "repro_mean_fTWV", "repro_mean_fW", "repro_mean_fVPD",
        "stress_-15_10_fTWV", "stress_-15_10_fW", "stress_-15_10_fVPD",
        "stress_10_45_fTWV", "stress_-45_-15_fTWV", "stress_-90_-45_fTWV",
    ]
    used = [c for c in stress_candidates if c in X_phys.columns][:4]
    for cname in used:
        v = pd.to_numeric(X_phys[cname], errors="coerce").to_numpy(dtype=float)
        if train_stats is None:
            med = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
            v_imp = np.where(np.isfinite(v), v, med)
            mu, sd = float(np.mean(v_imp)), max(float(np.std(v_imp)), 1e-6)
            stats[cname] = (med, mu, sd)  # type: ignore
        else:
            med, mu, sd = stats[cname]    # type: ignore
            v_imp = np.where(np.isfinite(v), v, med)
        z_s = np.clip((v_imp - mu) / sd, -4.5, 4.5)
        out[f"inter_mgmtMean_x_{cname}"] = z_cols["mgmt_eb_mean"] * z_s
        out[f"inter_mgmtVol_x_{cname}"] = z_cols["mgmt_eb_vol"] * z_s

    return out, stats

class GroupBalancedPreprocessor:
    """
    在每个语义特征组内独立去高共线性 (|r| >= thresh) + 线性/非线性混合排序取 Top-K，
    同步输出：
      - X_native (DataFrame，保留原始 NaN 供 GBDT 原生分支使用)
      - X_scaled (ndarray，折内中位数填补 + 标准化 + 截断 [-4.5, 4.5] 供 GP / Ridge / ExtraTrees 使用)
    """

    def __init__(self, max_per_group: int = 28, corr_thresh: float = 0.98, seed: int = 42):
        self.max_per_group = max_per_group
        self.corr_thresh = corr_thresh
        self.seed = seed
        self.selected_cols_: List[str] = []
        self.imputer_ = SimpleImputer(strategy="median")
        self.scaler_ = StandardScaler()

    def _rank_group(self, df: pd.DataFrame, r: np.ndarray, seed: int) -> List[str]:
        if df.shape[1] == 0:
            return []
        valid_rates = 1.0 - df.isna().mean(axis=0)
        cols = valid_rates[valid_rates >= 0.20].index.tolist()
        if not cols:
            return []

        X_sub = df[cols]
        imp = SimpleImputer(strategy="median")
        X_num = imp.fit_transform(X_sub)
        stds = np.std(X_num, axis=0)
        cols = [c for c, s in zip(cols, stds) if s > 1e-8]
        if not cols:
            return []
        X_sub = df[cols]
        X_num = imp.fit_transform(X_sub)

        if len(cols) > 1:
            corr = np.abs(np.corrcoef(X_num, rowvar=False))
            np.nan_to_num(corr, copy=False, nan=0.0)
            rates = (1.0 - X_sub.isna().mean(axis=0)).to_numpy()
            order = np.argsort(-rates)
            kept: List[int] = []
            for idx in order:
                if all(corr[idx, k] < self.corr_thresh for k in kept):
                    kept.append(int(idx))
            cols = [cols[i] for i in kept]
            X_num = X_num[:, kept]

        if len(cols) <= self.max_per_group:
            return cols

        rc = r - np.mean(r)
        r_sd = np.std(rc) + 1e-12
        xc = X_num - np.mean(X_num, axis=0)
        x_sd = np.std(xc, axis=0) + 1e-12
        lin = np.abs(np.mean(xc * rc[:, None], axis=0) / (x_sd * r_sd))

        et = ExtraTreesRegressor(
            n_estimators=48, max_depth=5, min_samples_leaf=12, random_state=seed, n_jobs=1
        )
        et.fit(X_num, r)
        nl = et.feature_importances_
        combo = 0.5 * (lin / (np.max(lin) + 1e-12)) + 0.5 * (nl / (np.max(nl) + 1e-12))
        top_idx = np.argsort(-combo)[: self.max_per_group]
        return [cols[int(i)] for i in top_idx]

    def fit_transform(self, groups: Dict[str, pd.DataFrame], r: np.ndarray) -> Tuple[pd.DataFrame, np.ndarray]:
        self.selected_cols_ = []
        parts: List[pd.DataFrame] = []
        for gi, (gname, gdf) in enumerate(groups.items()):
            if gdf is None or gdf.shape[1] == 0:
                continue
            chosen = self._rank_group(gdf, r, seed=self.seed + gi)
            if not chosen:
                continue
            part = gdf[chosen].copy().reset_index(drop=True)
            prefixed = [f"{gname}__{c}" for c in chosen]
            part.columns = prefixed
            self.selected_cols_.extend(prefixed)
            parts.append(part)

        if not parts:
            dummy = pd.DataFrame(np.zeros((len(r), 1)), columns=["DUMMY__ZERO"])
            self.selected_cols_ = ["DUMMY__ZERO"]
            self.imputer_.fit(dummy.values)
            self.scaler_.fit(dummy.values)
            return dummy, np.zeros((len(r), 1), dtype=float)

        X_nat = pd.concat(parts, axis=1)
        X_imp = self.imputer_.fit_transform(X_nat.to_numpy(dtype=float))
        X_scl = np.clip(self.scaler_.fit_transform(X_imp), -4.5, 4.5)
        return X_nat, X_scl

    def transform(self, groups: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, np.ndarray]:
        if self.selected_cols_ == ["DUMMY__ZERO"]:
            n = len(next(iter(groups.values())))
            return pd.DataFrame(np.zeros((n, 1)), columns=["DUMMY__ZERO"]), np.zeros((n, 1), dtype=float)
        data = {}
        for pref_c in self.selected_cols_:
            gname, raw_c = pref_c.split("__", 1)
            data[pref_c] = groups[gname][raw_c].to_numpy(dtype=float)
        X_nat = pd.DataFrame(data)
        X_imp = self.imputer_.transform(X_nat.to_numpy(dtype=float))
        X_scl = np.clip(self.scaler_.transform(X_imp), -4.5, 4.5)
        return X_nat, X_scl

class YearGroupedRidge:
    """按年份分组留一交叉验证选 alpha 的 Ridge，彻底避免面板数据跨年外推爆炸。"""

    def __init__(self, alphas: Tuple[float, ...] = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)):
        self.alphas = alphas
        self.best_alpha_: float = 100.0
        self.intercept_: float = 0.0
        self.coef_: Optional[np.ndarray] = None

    @staticmethod
    def _solve(X: np.ndarray, y: np.ndarray, alpha: float) -> Tuple[float, np.ndarray]:
        ym = float(np.mean(y))
        yc = y - ym
        p = X.shape[1]
        A = X.T @ X + float(alpha) * np.eye(p)
        w = np.linalg.solve(A, X.T @ yc)
        return ym, w

    def fit(self, X: np.ndarray, y: np.ndarray, years: np.ndarray) -> "YearGroupedRidge":
        uniq = np.unique(years)
        best_a = self.alphas[len(self.alphas) // 2]
        if len(uniq) >= 2:
            best_mse = np.inf
            for a in self.alphas:
                oof = np.zeros_like(y, dtype=float)
                for yr in uniq:
                    va = years == yr
                    tr = ~va
                    if tr.sum() < 5 or va.sum() == 0:
                        continue
                    ym, w = self._solve(X[tr], y[tr], a)
                    oof[va] = ym + X[va] @ w
                mse = float(np.mean((oof - y) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_a = a
        self.best_alpha_ = float(best_a)
        self.intercept_, self.coef_ = self._solve(X, y, self.best_alpha_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return self.intercept_ + X @ self.coef_

class HierarchicalPhysicalExpert:
    """两阶段层级物理残差专家：Stage-1 年份分组 Ridge + Stage-2 经验贝叶斯州/县残差随机截距。"""

    def __init__(self, k_state: float = 25.0, k_county: float = 8.0, stage2_shrink: float = 0.50):
        self.k_state = k_state
        self.k_county = k_county
        self.stage2_shrink = stage2_shrink
        self.ridge_ = YearGroupedRidge()
        self.st_eff_: Dict[str, float] = {}
        self.ct_eff_: Dict[str, float] = {}

    def fit(
        self, X: np.ndarray, r: np.ndarray, years: np.ndarray, states: np.ndarray, fips: np.ndarray
    ) -> "HierarchicalPhysicalExpert":
        self.ridge_.fit(X, r, years)
        # 用折内留年 OOF 残差估计 Stage-2 随机截距，避免 Stage-1 过拟合残差
        uniq = np.unique(years)
        oof1 = np.zeros_like(r, dtype=float)
        if len(uniq) >= 2:
            for yr in uniq:
                va = years == yr
                ym, w = YearGroupedRidge._solve(X[~va], r[~va], self.ridge_.best_alpha_)
                oof1[va] = ym + X[va] @ w
        else:
            oof1 = self.ridge_.predict(X)
        res1 = r - oof1

        self.st_eff_, self.ct_eff_ = {}, {}
        for st in np.unique(states):
            m = states == st
            self.st_eff_[str(st)] = float(res1[m].sum() / (m.sum() + self.k_state))
        st_hat = np.array([self.st_eff_.get(str(s), 0.0) for s in states])
        rem = res1 - st_hat
        for fp in np.unique(fips):
            m = fips == fp
            self.ct_eff_[str(fp)] = float(rem[m].sum() / (m.sum() + self.k_county))
        return self

    def predict(self, X: np.ndarray, states: np.ndarray, fips: np.ndarray) -> np.ndarray:
        p1 = self.ridge_.predict(X)
        adj = np.array([
            self.st_eff_.get(str(s), 0.0) + self.ct_eff_.get(str(f), 0.0)
            for s, f in zip(states, fips)
        ], dtype=float)
        return p1 + self.stage2_shrink * adj

class CompositeKernelMixedGP:
    """
    Type-II 极大似然复合核时空混合效应高斯过程：
      K = v_s * Matern32(d_km / ell_s)
        + v_p * RBF(X / ell_p)
        + v_sp * I(state_i == state_j) * RBF(X / ell_p)
        + v_c * I(fips_i == fips_j)
        + v_n * I
    同步输出后验均值、认知不确定性 SD（用于门控）与总预测 SD（用于 QACP 异方差保形区间）。
    """

    ELL_S_GRID = (150.0, 300.0)
    ELL_P_GRID = (1.5, 3.0, 5.0)
    FRAC_GRID = (
        (0.18, 0.22, 0.10, 0.08, 0.42),
        (0.12, 0.28, 0.12, 0.08, 0.40),
        (0.10, 0.20, 0.08, 0.07, 0.55),
        (0.08, 0.16, 0.06, 0.05, 0.65),
        (0.22, 0.15, 0.08, 0.10, 0.45),
    )

    def __init__(self):
        self.best_cfg_: Dict[str, float] = {}
        self._state: Any = None

    def fit(
        self, X: np.ndarray, r: np.ndarray, lat: np.ndarray, lon: np.ndarray, states: np.ndarray, fips: np.ndarray
    ) -> "CompositeKernelMixedGP":
        n = len(r)
        r_mean = float(np.mean(r))
        rc = r - r_mean
        r_var = max(float(np.var(rc)), 1e-4)

        D_tt = haversine_km(lat, lon, lat, lon)
        d_feat = max(X.shape[1], 1)
        P_tt = pairwise_sqdist(X, X) / d_feat
        S_tt = (states[:, None] == states[None, :]).astype(float)
        C_tt = (fips[:, None] == fips[None, :]).astype(float)
        I_n = np.eye(n)

        best_lml = -np.inf
        best = None
        for ell_s in self.ELL_S_GRID:
            u = math.sqrt(3.0) * D_tt / ell_s
            Ks = (1.0 + u) * np.exp(-u)
            for ell_p in self.ELL_P_GRID:
                Kp = np.exp(-0.5 * P_tt / (ell_p ** 2))
                Ksp = S_tt * Kp
                for fs, fp_w, fsp, fc, fn in self.FRAC_GRID:
                    K = r_var * (fs * Ks + fp_w * Kp + fsp * Ksp + fc * C_tt + fn * I_n)
                    try:
                        L = np.linalg.cholesky(K)
                    except np.linalg.LinAlgError:
                        continue
                    alpha = solve_triangular(L.T, solve_triangular(L, rc, lower=True), lower=False)
                    lml = -0.5 * float(rc @ alpha) - float(np.sum(np.log(np.diag(L)))) - 0.5 * n * math.log(2.0 * math.pi)
                    if lml > best_lml:
                        best_lml = lml
                        best = (ell_s, ell_p, fs, fp_w, fsp, fc, fn, L, alpha)

        assert best is not None
        ell_s, ell_p, fs, fp_w, fsp, fc, fn, L, alpha = best
        self.best_cfg_ = dict(
            ell_s_km=ell_s, ell_p=ell_p, frac_spatial=fs, frac_phys=fp_w,
            frac_state_phys=fsp, frac_county=fc, frac_noise=fn, lml=round(best_lml, 3),
        )
        self._state = (
            r_mean, r_var, d_feat, X.copy(), lat.copy(), lon.copy(),
            states.copy(), fips.copy(), ell_s, ell_p, fs, fp_w, fsp, fc, fn, L, alpha
        )
        return self

    def predict_with_sd(
        self, X_te: np.ndarray, lat_te: np.ndarray, lon_te: np.ndarray, st_te: np.ndarray, fp_te: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        (
            r_mean, r_var, d_feat, X_tr, lat_tr, lon_tr, st_tr, fp_tr,
            ell_s, ell_p, fs, fp_w, fsp, fc, fn, L, alpha
        ) = self._state

        D_qt = haversine_km(lat_te, lon_te, lat_tr, lon_tr)
        P_qt = pairwise_sqdist(X_te, X_tr) / d_feat
        S_qt = (st_te[:, None] == st_tr[None, :]).astype(float)
        C_qt = (fp_te[:, None] == fp_tr[None, :]).astype(float)

        u_qt = math.sqrt(3.0) * D_qt / ell_s
        Ks_qt = (1.0 + u_qt) * np.exp(-u_qt)
        Kp_qt = np.exp(-0.5 * P_qt / (ell_p ** 2))
        K_qt = r_var * (fs * Ks_qt + fp_w * Kp_qt + fsp * (S_qt * Kp_qt) + fc * C_qt)

        mu = r_mean + K_qt @ alpha
        k_diag = r_var * (fs + fp_w + fsp + fc)
        V = solve_triangular(L, K_qt.T, lower=True)
        epi_var = np.maximum(k_diag - np.sum(V * V, axis=0), 1e-6)
        pred_var = epi_var + r_var * fn
        return mu, np.sqrt(epi_var), np.sqrt(pred_var)

def available_tree_names(smoke: bool = False) -> List[str]:
    names = ["ExtraTrees"]
    if HAS_LGBM:
        names.append("LightGBM")
    if not smoke:
        if HAS_XGB:
            names.append("XGBoost")
        if HAS_CAT:
            names.append("CatBoost")
    return names

def build_tree_model(name: str, seed: int, threads: int, smoke: bool = False):
    n_est = 90 if smoke else 240
    if name == "ExtraTrees":
        return ExtraTreesRegressor(
            n_estimators=120 if smoke else 320, max_depth=8, min_samples_leaf=8,
            max_features=0.60, random_state=seed, n_jobs=threads,
        )
    if name == "LightGBM" and HAS_LGBM:
        return lgb.LGBMRegressor(
            n_estimators=n_est, learning_rate=0.03, max_depth=4, num_leaves=12,
            min_child_samples=18, subsample=0.80, subsample_freq=1, colsample_bytree=0.55,
            reg_lambda=10.0, reg_alpha=1.0, deterministic=True, force_col_wise=True,
            random_state=seed, n_jobs=threads, verbose=-1,
        )
    if name == "XGBoost" and HAS_XGB:
        return xgb.XGBRegressor(
            n_estimators=n_est, learning_rate=0.03, max_depth=4, min_child_weight=16,
            subsample=0.80, colsample_bytree=0.55, reg_lambda=10.0, reg_alpha=1.0,
            tree_method="hist", seed=seed, n_jobs=threads, verbosity=0,
        )
    if name == "CatBoost" and HAS_CAT:
        return CatBoostRegressor(
            iterations=120 if smoke else 320, learning_rate=0.03, depth=4,
            l2_leaf_reg=14.0, rsm=0.60, random_seed=seed, thread_count=threads, verbose=0,
        )
    raise ValueError(f"不支持或未安装的树模型: {name}")

def fit_predict_tree_family(
    X_tr_nat: pd.DataFrame,
    X_tr_scl: np.ndarray,
    r_tr: np.ndarray,
    X_te_nat: pd.DataFrame,
    X_te_scl: np.ndarray,
    tree_names: List[str],
    seed: int,
    threads: int,
    smoke: bool = False,
    compute_shap: bool = False,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Optional[np.ndarray]]:
    preds: Dict[str, np.ndarray] = {}
    shap_list = []
    tr_nat_arr = X_tr_nat.to_numpy(dtype=float)
    te_nat_arr = X_te_nat.to_numpy(dtype=float)

    for idx, tn in enumerate(tree_names):
        mdl = build_tree_model(tn, seed + idx * 17, threads, smoke=smoke)
        if tn == "ExtraTrees":
            mdl.fit(X_tr_scl, r_tr)
            preds[tn] = mdl.predict(X_te_scl)
        else:
            mdl.fit(tr_nat_arr, r_tr)
            preds[tn] = mdl.predict(te_nat_arr)
            if compute_shap and HAS_SHAP:
                try:
                    sv = shap.TreeExplainer(mdl).shap_values(te_nat_arr)
                    shap_list.append(np.abs(np.asarray(sv)).mean(axis=0))
                except Exception:
                    pass

    fam_pred = np.mean(np.column_stack(list(preds.values())), axis=1)
    shap_mean = np.mean(shap_list, axis=0) if shap_list else None
    return fam_pred, preds, shap_mean

def apply_reliability_gate(
    epi_sd: np.ndarray, epi_scale: float, cov: np.ndarray, gamma: float, lam: float, cov_floor: float = 0.25
) -> np.ndarray:
    q_cov = np.clip((cov - cov_floor) / max(1.0 - cov_floor, 1e-6), 0.55, 1.0)
    q_epi = 1.0 / (1.0 + gamma * (epi_sd / max(epi_scale, 1e-4)) ** 2)
    return lam * np.clip(0.75 * q_epi + 0.25 * q_cov, 0.45, 1.0)

# ===== V2: explicit provenance, protocol separation, and additional experiments =====
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()

def check(ok,msg):
    if not ok: raise ValueError(msg)

def read(path):
    return pd.read_csv(path, dtype={'sample_key':str,'fips':str,'county_fips':str}, encoding='utf-8-sig',low_memory=False)

def validate(d, formal=True):
    check(set(KEYS+MODELS)<=set(d),'Missing metadata or original model columns')
    check(not d.sample_key.duplicated().any() and not d.duplicated(['year','fips']).any(),'Duplicate county-year')
    check(np.array_equal(d.sample_key.astype(str).to_numpy(),(d.year.astype(str)+'_'+d.fips.astype(str).str.zfill(5)).to_numpy()),'sample_key mismatch')
    check(np.isfinite(d[['geo_lat','geo_lon','yield_t_ha']+MODELS].to_numpy(float)).all() and (d.yield_t_ha>0).all(),'Non-finite data or nonpositive yield')
    check(d.state_alpha.eq(d.fips.str[:2].map({'20':'KS','31':'NE','40':'OK'})).all(),'State/FIPS mismatch')
    check(np.allclose(d[MAIN_REF],.75*d[HIER_REF]+.25*d[MIXED_REF],atol=1e-7,rtol=0),'Original S9 fusion formula mismatch')
    if formal: check(len(d)==1112 and d.fips.nunique()==218 and sorted(d.year.unique())==YEARS,'Expected 1112/218/2017-2023')

def resolve_fixed(loader, explicit=None):
    if explicit: return Path(explicit)
    direct=loader.results_dir/'E2_Upgrade_Results'/'E2_Calendar_Fixed_RS_Baseline.parquet'
    if direct.exists(): return direct
    if loader.index is not None:
        i=loader.index
        q=i[(i.Source_File.str.replace('\\','/',regex=False).str.split('/').str[-1]=='E2_Calendar_Fixed_RS_Baseline.parquet') & (i.Status=='copied')]
        hits=list(dict.fromkeys(loader.org / v for v in q.Output_File if (loader.org/v).is_file()))
        if len(hits)==1: return hits[0]
    raise FileNotFoundError('E2_Calendar_Fixed_RS_Baseline.parquet; use --fixed-file')

def load_fixed(path,d):
    x=pd.read_parquet(path); x['fips']=x.county_fips.astype(str).str.replace(r'\.0+$','',regex=True).str.zfill(5)
    x['sample_key']=x.year.astype(str)+'_'+x.fips
    check(not x.sample_key.duplicated().any(),'Duplicate E2 calendar keys')
    cols=[c for c in x if c.startswith('cal_') or c=='n_s2_obs_season']
    check(bool(cols),'No fixed calendar features')
    check(set(d.sample_key)<=set(x.sample_key),'Missing fixed calendar keys')
    return x.set_index('sample_key').loc[d.sample_key,cols].reset_index(drop=True).apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)

def attach_legacy(d,path):
    if path is None or not path.is_file(): return d, 'Legacy predictions missing; not regenerated'
    x=read(path); check(not x.sample_key.duplicated().any() and set(x.sample_key)==set(d.sample_key),'Legacy archive key mismatch')
    x=x.set_index('sample_key').loc[d.sample_key]
    for c in ['yield_t_ha']+MODELS:
        check(np.allclose(x[c],d[c],atol=1e-7,rtol=0),'Legacy archive mismatch: '+c)
    cols=[c for c in ['PAMP_Final','PAMP_Final_PlusStress'] if c in x]
    check(np.isfinite(x[cols].to_numpy(float)).all(),'Legacy nonfinite predictions')
    return pd.concat([d.reset_index(drop=True),x[cols].reset_index(drop=True)],axis=1), 'Legacy exploratory predictions copied unchanged; no new fitting'

def point_tables(d,nboot):
    models=MODELS+[c for c in ['PAMP_Final','PAMP_Final_PlusStress'] if c in d]
    def tab(g): return [dict(Model=m,**compute_metrics(g.yield_t_ha,g[m])) for m in models]
    t1=pd.DataFrame(tab(d)); t2a=pd.DataFrame([dict(Year=int(k),**r) for k,g in d.groupby('year') for r in tab(g)])
    t2b=pd.DataFrame([dict(Stratum='State_'+k,**r) for k,g in d.groupby('state_alpha') for r in tab(g)]+[dict(Stratum=label,**r) for label,m in [('2017-2021',d.year<=2021),('2022-2023',d.year>=2022)] if m.any() for r in tab(d[m])])
    pairs=[(BASE_COL,PRIOR_COL),(HIER_REF,BASE_COL),(MIXED_REF,BASE_COL),(MAIN_REF,BASE_COL),(MAIN_REF,PRIOR_COL),(MAIN_REF,HIER_REF),(MAIN_REF,MIXED_REF)]
    if 'PAMP_Final' in d: pairs.extend([('PAMP_Final',BASE_COL),('PAMP_Final',HIER_REF),('PAMP_Final',MAIN_REF)])
    if 'PAMP_Final_PlusStress' in d and 'PAMP_Final' in d: pairs.append(('PAMP_Final_PlusStress','PAMP_Final'))
    t3=pd.DataFrame([paired_block_bootstrap(d,c,r,b,n_boot=nboot) for c,r in pairs for b in ['year','fips']])
    t5=moran_by_year(d,models)
    return t1,t2a,t2b,t3,t5

def stress_features(d):
    # Fixed, named features only; no all-sample missingness threshold.
    f={}
    for w in WINDOWS:
        p='state_'+w+'_'; a=p+'APAR_per_observed_day'
        if a not in d: continue
        den=d[a].to_numpy(float); den=np.where(den>1e-4,den,np.nan)
        for k in ('T','W','VPD','TWV'):
            c=p+'APAR_'+k+'_per_observed_day'
            if c in d: f[w+'_ratio_'+k]=np.clip(d[c].to_numpy(float)/den,0,1.5)
        for c in d:
            if c.startswith(p) and c.endswith('_coverage'): f[c]=d[c].to_numpy(float)
    return pd.DataFrame(f,index=d.index).replace([np.inf,-np.inf],np.nan)

def scale_fit(X,err,fit,apply):
    # Prespecified conservative relative scale: no test or calibration labels used.
    # Restrict flexibility and bound the ratio, not the absolute yield error.
    if X.shape[1]==0: return np.ones(len(apply))
    cols=X.iloc[fit].notna().any(axis=0)
    if not cols.any(): return np.ones(len(apply))
    z=X.loc[:,cols]; target=np.log(np.maximum(np.abs(err[fit]),.05))
    mod=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=300.0))
    mod.fit(z.iloc[fit],target)
    center=float(np.median(mod.predict(z.iloc[fit])))
    return np.exp(np.clip(.25*(mod.predict(z.iloc[apply])-center),np.log(.8),np.log(1.25)))

def qhat(scores,level):
    s=np.sort(np.asarray(scores,float)); k=int(np.ceil((len(s)+1)*level/100))
    check(len(s)>0 and k<=len(s),'Calibration sample too small for finite interval')
    return float(s[k-1])

def interval_rows(d, X, pred, fit, cal, test, protocol, fold):
    check(not (set(fit)&set(cal) or set(fit)&set(test) or set(cal)&set(test)),'Overlapping interval roles')
    err=d.yield_t_ha.to_numpy(float)-pred
    a=scale_fit(X,err,fit,np.r_[cal,test]); n=len(cal)
    chunks=[]
    for mode,sc,st in [('Homo',np.ones(n),np.ones(len(test))),('Bounded_PhysicsQuality_Hetero',a[:n],a[n:])]:
        for level in (80,90):
            q=qhat(np.abs(err[cal])/sc,level); width=q*st
            g=d.iloc[test][KEYS].copy(); g['protocol']=protocol; g['fold']=fold; g['level']=level; g['mode']=mode
            g['center']=pred[test]; g['scale']=st; g['q']=q; g['lo']=pred[test]-width; g['hi']=pred[test]+width
            g['n_scale']=len(fit); g['n_cal']=len(cal); chunks.append(g)
    return chunks

def interval_metrics(z):
    rows=[]
    for (protocol,level,mode),g in z.groupby(['protocol','level','mode']):
        cover=(g.yield_t_ha>=g.lo)&(g.yield_t_ha<=g.hi)
        state=cover.groupby(g.state_alpha).mean(); gap=float(state.max()-state.min())
        strata=[('All',g)]+[(f'State_{k}',h) for k,h in g.groupby('state_alpha')]+[(f'Year_{k}',h) for k,h in g.groupby('year')]
        for label,h in strata:
            y=h.yield_t_ha.to_numpy(float); lo=h.lo.to_numpy(float); hi=h.hi.to_numpy(float)
            rows.append(dict(protocol=protocol,level=level,mode=mode,group=label,N=len(h),PICP=np.mean((y>=lo)&(y<=hi)),MPIW=np.mean(hi-lo),Winkler=winkler_score(y,lo,hi,1-level/100),State_PICP_Range=gap if label=='All' else np.nan))
    return pd.DataFrame(rows)

def interval_diagnostics(d,X):
    # Diagnostic only: global archived OOF predictions in other years may have used the held-out year.
    years=sorted(d.year.unique()); y=d.year.to_numpy(); p=d[MAIN_REF].to_numpy(float); out=[]; roles=[]
    for i,t in enumerate(years):
        c=years[(i-1)%len(years)]; fit=np.flatnonzero((y!=t)&(y!=c)); cal=np.flatnonzero(y==c); test=np.flatnonzero(y==t)
        out+=interval_rows(d,X,p,fit,cal,test,'Archived_cross_year_diagnostic',str(t))
        roles.append(dict(test_year=int(t),cal_year=int(c),scale_years=sorted(set(y[fit].tolist())),protocol='archived OOF; NOT strict nested'))
    return pd.concat(out,ignore_index=True),roles

def independent_intervals(d,X,path):
    # External predictions must come from ONE frozen S9-style fit per outer fold.
    # CSV: sample_key, outer_year, role (scale/cal/test), fit_years (JSON list), model, prediction.
    # Metadata checks are necessary, not proof that the supplied training actually obeyed them.
    x=read(path); req={'sample_key','outer_year','role','fit_years','model','prediction'}; check(req<=set(x),'Independent calibration CSV schema: '+str(req))
    check(not x.duplicated(['outer_year','sample_key']).any(),'Duplicate calibration keys')
    idx=pd.Series(np.arange(len(d)),index=d.sample_key); out=[]; roles=[]
    check(set(x.outer_year.astype(int))==set(d.year),'Independent calibration must cover all seven outer years')
    for yr,g in x.groupby('outer_year'):
        yr=int(yr); check(set(g.role)=={'scale','cal','test'} and g.model.nunique()==1 and g.model.iloc[0]==MAIN_REF,'Unexpected roles/model')
        check(g.fit_years.nunique()==1,'All roles must use the same frozen fit')
        fy=set(map(int,json.loads(g.fit_years.iloc[0]))); check(bool(fy) and fy<=set(d.year),'Invalid fit_years')
        check(set(g.sample_key)<=set(idx.index),'Unknown calibration key')
        ar={k:idx.loc[g.loc[g.role==k,'sample_key']].to_numpy(int) for k in ['scale','cal','test']}
        yrsets={k:set(d.iloc[v].year) for k,v in ar.items()}
        check(yrsets['test']=={yr} and len(ar['test'])==int((d.year==yr).sum()),'Incomplete outer test year')
        check(not any(fy & s for s in yrsets.values()) and not (yrsets['scale']&yrsets['cal'] or yrsets['scale']&yrsets['test'] or yrsets['cal']&yrsets['test']),'Years overlap among roles or fit')
        p=np.full(len(d),np.nan); p[idx.loc[g.sample_key].to_numpy(int)]=g.prediction.to_numpy(float)
        check(np.isfinite(g.prediction.to_numpy(float)).all(),'Nonfinite external predictions')
        out+=interval_rows(d,X,p,ar['scale'],ar['cal'],ar['test'],'External_split_calibration_metadata_checked',str(yr))
        roles.append(dict(test_year=yr,fit_years=sorted(fy),scale_years=sorted(yrsets['scale']),cal_years=sorted(yrsets['cal'])))
    return pd.concat(out,ignore_index=True),roles

def stage_matrix(d,k):
    # Exclude local shifts/peak proxies and full-season columns from stage experiments.
    # Even state heading dates are retrospectively determined: not a real-time claim.
    active=WINDOWS[:k]; allowed=[c for c in d if any(c.startswith('state_'+w+'_') for w in active)]
    z=d[allowed].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    core=build_e38_physical_features(z,max_window_idx=k-1)
    # Additional actual stage-specific EO/climate observations, no label or year fields.
    obs=[c for c in z if any(s in c for s in ['MODIS_','S2_','CLIM_'])]
    return pd.concat([core,z[obs]],axis=1).loc[:,lambda x:~x.columns.duplicated()]

def space_matrix(d):
    z=d[['geo_lat','geo_lon']].copy()
    return pd.concat([z,pd.get_dummies(d.state_alpha,prefix='state',dtype=float)],axis=1)

def fit_prior(d,tr,te,unseen=False):
    y=d.yield_t_ha.to_numpy(float); st=d.state_alpha.to_numpy(str); fp=d.fips.to_numpy(str); yr=d.year.to_numpy(int)
    if not unseen:
        eb=HierarchicalEmpiricalBayesPrior().fit(y[tr],st[tr],fp[tr]); return eb.fit_cross_prior(y[tr],st[tr],fp[tr],yr[tr]),eb.predict(st[te],fp[te])
    def statepred(fit,query):
        means=pd.Series(y[fit]).groupby(st[fit]).mean().to_dict(); return np.array([means.get(s,y[fit].mean()) for s in st[query]])
    p=np.empty(len(tr))
    # Crossfit training state prior by year to avoid self-target use.
    for a in np.unique(yr[tr]):
        m=yr[tr]==a; p[m]=statepred(tr[~m],tr[m])
    return p,statepred(tr,te)

def fold_groups(d,X,tr,te):
    s=space_matrix(d)
    stress=[c for c in X if c.startswith(('stress_','loss_','delta_','repro_'))]
    fixed=[c for c in X if c.startswith('fixed_')]
    other=[c for c in X if c not in stress and c not in fixed]
    groups={'Stress':X[stress],'Phenology_EO_Climate':X[other],'Space':s,'Fixed':X[fixed]}
    a={k:v.iloc[tr].reset_index(drop=True) for k,v in groups.items()}; b={k:v.iloc[te].reset_index(drop=True) for k,v in groups.items()}
    y=d.yield_t_ha.to_numpy(float); st=d.state_alpha.to_numpy(str); fp=d.fips.to_numpy(str); yr=d.year.to_numpy(int)
    # Reuse Complete System's fold-local management proxies, never precomputed yield history.
    m1=compute_fold_management_features(y[tr],st[tr],fp[tr],yr[tr],st[tr],fp[tr],yr[tr],is_train_self=True)
    m2=compute_fold_management_features(y[tr],st[tr],fp[tr],yr[tr],st[te],fp[te],yr[te],is_train_self=False)
    a['Management'],stats=add_management_stress_interactions(X.iloc[tr].reset_index(drop=True),m1)
    b['Management'],_=add_management_stress_interactions(X.iloc[te].reset_index(drop=True),m2,train_stats=stats)
    return a,b

def predict_experts(d,X,tr,te,r,seed,cap=28,tree=False,threads=4,quick=False):
    yr=d.year.to_numpy(int); st=d.state_alpha.to_numpy(str); fp=d.fips.to_numpy(str); lat=d.geo_lat.to_numpy(float); lon=d.geo_lon.to_numpy(float)
    tr_g,te_g=fold_groups(d,X,tr,te)
    prep=GroupBalancedPreprocessor(cap,.98,seed); nt,xt=prep.fit_transform(tr_g,r); ne,xe=prep.transform(te_g)
    ph=HierarchicalPhysicalExpert().fit(xt,r,yr[tr],st[tr],fp[tr]); hp=ph.predict(xe,st[te],fp[te])
    gp=CompositeKernelMixedGP().fit(xt,r,lat[tr],lon[tr],st[tr],fp[tr]); g,epi,_=gp.predict_with_sd(xe,lat[te],lon[te],st[te],fp[te]); _,epi_tr,_=gp.predict_with_sd(xt,lat[tr],lon[tr],st[tr],fp[tr])
    result={'Physical':hp,'GP':g};
    if tree:
        names=['ExtraTrees'] if quick else available_tree_names(False)
        result['Tree'],_,_=fit_predict_tree_family(nt,xt,r,ne,xe,names,seed=seed,threads=threads,smoke=quick)
    return result,epi,float(np.mean(epi_tr)),prep.selected_cols_

def predictions_long(d,te,values,**labels):
    g=d.iloc[te][KEYS].copy()
    for k,v in labels.items(): g[k]=v
    return pd.concat([g.assign(Model=m,Prediction=np.asarray(p,float)) for m,p in values.items()],ignore_index=True)

def summarize_predictions(z,by):
    rows=[]
    for key,g in z.groupby(by+['Model'],sort=False):
        check(not g.sample_key.duplicated().any(),'Duplicate prediction in protocol/model')
        rows.append(dict(zip(by+['Model'],key),**compute_metrics(g.yield_t_ha,g.Prediction)))
    return pd.DataFrame(rows)

def run_stage(d,threads,quick=False):
    out=[]; audit=[]; years=d.year.to_numpy(int); y=d.yield_t_ha.to_numpy(float)
    for k in range(5):
        X=None if k==0 else stage_matrix(d,k)
        if k: check(X.shape[1]>0,f'No stage {k} features')
        for yr in sorted(set(years)):
            tr=np.flatnonzero(years!=yr); te=np.flatnonzero(years==yr); pi,po=fit_prior(d,tr,te)
            values={'Prior_EB':po}
            if k:
                r=y[tr]-pi; ex,epi,episc,selected=predict_experts(d,X,tr,te,r,42,24,threads=threads,quick=quick)
                # Reuse previous Complete System 60:40 expert gate, with neutral quality (no full-season coverage).
                gate=apply_reliability_gate(epi,max(episc,1e-4),np.ones(len(te)),.20,.85+.03*(k-1))
                values.update(Physical_Ext=po+ex['Physical'],GP_Ext=po+ex['GP'],Stage_Gated_Ext=po+gate*(.60*ex['Physical']+.40*ex['GP']))
                audit.append(dict(protocol='retrospective_stage',stage=f'T{k}',test_year=int(yr),train_years=sorted(set(years[tr].tolist())),selected=selected,quality='neutral; no full-season coverage',mean_gate=float(gate.mean())))
            else: values['Stage_Gated_Ext']=po
            out.append(predictions_long(d,te,values,Stage=f'T{k}',Protocol='Retrospective_stage_extension',Fold=str(yr)))
        print('[Table6] completed stage',k,flush=True)
    z=pd.concat(out,ignore_index=True); return z,summarize_predictions(z,['Stage','Protocol']),audit

def fixed_predict(d,X,tr,te,r,threads,seed,quick):
    prep=GroupBalancedPreprocessor(40,.98,seed); nt,xt=prep.fit_transform({'Fixed':X.iloc[tr].reset_index(drop=True)},r); ne,xe=prep.transform({'Fixed':X.iloc[te].reset_index(drop=True)})
    rd=YearGroupedRidge().fit(xt,r,d.year.to_numpy(int)[tr]); p=rd.predict(xe)
    names=['ExtraTrees'] if quick else available_tree_names(False)
    trees,_,_=fit_predict_tree_family(nt,xt,r,ne,xe,names,seed=seed,threads=threads,smoke=quick)
    return .45*p+.55*trees,prep.selected_cols_

def run_transfer(d,fixed,threads,quick=False):
    yr=d.year.to_numpy(int); y=d.yield_t_ha.to_numpy(float)
    c=d.groupby('fips',as_index=False)[['geo_lat','geo_lon']].mean(); c['block']=kmeans_spatial_blocks(c.geo_lat.to_numpy(),c.geo_lon.to_numpy(),5,42)
    b=d.fips.map(c.set_index('fips').block).to_numpy(int); check(len(set(b))==5,'Expected five nonempty blocks')
    X=stage_matrix(d,4); X=pd.concat([X,fixed.add_prefix('fixed_')],axis=1)
    splits={'Spatial_Block':[(b!=k,b==k,str(k)) for k in sorted(set(b))], 'Spatiotemporal_Block':[((b!=k)&(yr!=a),(b==k)&(yr==a),f'{a}_{k}') for a in sorted(set(yr)) for k in sorted(set(b))]}
    out=[]; audit=[]
    for protocol,ss in splits.items():
        count=np.zeros(len(d),int)
        for i,(tm,vm,fold) in enumerate(ss):
            tr=np.flatnonzero(tm); te=np.flatnonzero(vm)
            if not len(te): continue
            check(len(tr)>=20 and len(set(yr[tr]))>=2,'Insufficient training rows')
            check(not set(d.fips.iloc[tr])&set(d.fips.iloc[te]),'County overlap')
            if protocol.startswith('Spatiotemporal'): check(not set(yr[tr])&set(yr[te]),'Year overlap')
            count[te]+=1; pi,po=fit_prior(d,tr,te,True); r=y[tr]-pi
            f,sel=fixed_predict(d,fixed,tr,te,r,threads,242+i,quick)
            ex,_,_,chosen=predict_experts(d,X,tr,te,r,342+i,tree=True,threads=threads,quick=quick)
            values={'State_Prior':po,'Fixed_Calendar_Ext':po+f,'Physical_Ext':po+ex['Physical'],'GP_Ext':po+ex['GP'],'Tree_Ext':po+ex['Tree'],'MultiSource_Ext':po+.35*ex['Physical']+.35*ex['GP']+.30*ex['Tree']}
            out.append(predictions_long(d,te,values,Protocol=protocol,Fold=fold)); audit.append(dict(protocol=protocol,fold=fold,n_train=len(tr),n_test=len(te),train_years=sorted(set(yr[tr].tolist())),fixed_selected=sel,selected=chosen))
        check(np.all(count==1),'Incomplete transfer prediction coverage')
        print('[Table7] completed',protocol,flush=True)
    z=pd.concat(out,ignore_index=True); return z,summarize_predictions(z,['Protocol']),c,audit

def mechanism(d):
    X=stress_features(d); y=d.yield_t_ha.to_numpy(float); yr=d.year.to_numpy(int); vals=[]
    if X.shape[1]==0: return pd.DataFrame(columns=['Feature','Mean_Std_Coef','SD_Across_Folds','Sign_Consistency'])
    for a in sorted(set(yr)):
        tr=np.flatnonzero(yr!=a); te=np.flatnonzero(yr==a); pi,_=fit_prior(d,tr,te); mask=yr!=a
        # Fixed alpha, fold-local imputation and scaling; no global OOF residuals.
        z,_=standardize_split(X,mask,~mask); m=Ridge(alpha=100.).fit(z,y[tr]-pi); vals.append(m.coef_)
    W=np.asarray(vals)
    return pd.DataFrame(dict(Feature=X.columns,Mean_Std_Coef=W.mean(0),SD_Across_Folds=W.std(0,ddof=1),Abs_Importance=np.abs(W.mean(0)),Sign_Consistency=np.maximum((W>0).mean(0),(W<0).mean(0)))).sort_values('Abs_Importance',ascending=False)

def synthetic():
    rng=np.random.default_rng(2026); rows=[]
    for yr in YEARS:
        for k in range(15):
            st=STATES[k%3]; fp={'KS':'20','NE':'31','OK':'40'}[st]+f'{k+1:03d}'; y=2.5+.06*k+.1*(yr-2020)+rng.normal(0,.2)
            rows.append(dict(sample_key=f'{yr}_{fp}',year=yr,fips=fp,state_alpha=st,geo_lat=34+.5*k,geo_lon=-102+.4*k,yield_t_ha=y))
    d=pd.DataFrame(rows); y=d.yield_t_ha.to_numpy(); d[PRIOR_COL]=y+rng.normal(0,.6,len(d)); d[BASE_COL]=y+rng.normal(0,.4,len(d)); d[HIER_REF]=y+rng.normal(0,.3,len(d)); d[MIXED_REF]=y+rng.normal(0,.4,len(d)); d[MAIN_REF]=.75*d[HIER_REF]+.25*d[MIXED_REF]
    for w in WINDOWS:
        a=rng.uniform(2,10,len(d)); d[f'state_{w}_APAR_per_observed_day']=a
        for k in ['T','W','VPD','TWV']: d[f'state_{w}_APAR_{k}_per_observed_day']=a*rng.uniform(.3,1,len(d))
        d[f'state_{w}_APAR_coverage']=rng.uniform(.4,1,len(d)); d[f'state_{w}_MODIS_modis_evi']=rng.uniform(.1,.8,len(d))
    fixed=pd.DataFrame({'cal_evi_cal1':rng.normal(size=len(d)),'cal_lai_cal2':rng.normal(size=len(d))})
    return d,fixed


def extension_bootstrap(z,d,blocks,nboot,stage=False):
    # Pair predictions on identical county-year observations before resampling.
    groups=['Stage','Protocol'] if stage else ['Protocol']; rows=[]
    for key,g in z.groupby(groups if stage else groups[0]):
        if not isinstance(key,tuple): key=(key,)
        wide=g.pivot(index='sample_key',columns='Model',values='Prediction')
        check(set(wide.index)==set(d.sample_key),'Extension cohort mismatch')
        w=d[KEYS].merge(wide.reset_index(),on='sample_key',validate='one_to_one')
        if blocks is not None:
            w=w.merge(blocks[['fips','block']],on='fips',validate='many_to_one')
        pairs=([('GP_Ext','Prior_EB'),('GP_Ext','Physical_Ext'),('Stage_Gated_Ext','GP_Ext')] if stage else [('GP_Ext','Fixed_Calendar_Ext'),('GP_Ext','State_Prior'),('GP_Ext','Physical_Ext'),('MultiSource_Ext','GP_Ext')])
        for c,r in pairs:
            if c not in w or r not in w: continue
            check(np.isfinite(w[[c,r]].to_numpy()).all(),'Incomplete paired predictions')
            for block in (['year','fips'] if stage else ['block','year','fips']):
                rows.append(dict(zip(groups,key),NBlocks=w[block].nunique(),**paired_block_bootstrap(w,c,r,block,n_boot=nboot)))
    return pd.DataFrame(rows)




def main():
    ap=argparse.ArgumentParser(description='Original S9 manuscript tables; separate retrospective extensions')
    ap.add_argument('--root',type=Path,default=ROOT); ap.add_argument('--results-dir',type=Path); ap.add_argument('--organized-dir',type=Path); ap.add_argument('--output-dir',type=Path); ap.add_argument('--fixed-file',type=Path); ap.add_argument('--legacy-file',type=Path); ap.add_argument('--calibration-oof',type=Path,help='Optional externally produced same-fit split calibration CSV; see source independent_intervals')
    ap.add_argument('--n-boot',type=int,default=3000); ap.add_argument('--threads',type=int,default=4); ap.add_argument('--skip-extensions',action='store_true'); ap.add_argument('--self-test',action='store_true'); args=ap.parse_args()
    check(args.n_boot>=100 and args.threads>=1,'Invalid bootstrap/thread count')
    results=args.results_dir or args.root/'results'; stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out=args.output_dir or (Path.cwd()/'PAMP_V3_Synthetic' if args.self_test else results/'PAMP_Manuscript_V3_Final')/stamp
    out.mkdir(parents=True,exist_ok=False); sources={}; status={}; tables={}; audit=[]; fixed=None
    def save(name,z):
        z.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig'); tables[name]=z
    if args.self_test: d,fixed=synthetic(); legacy_note='synthetic only'
    else:
        loader=DataLoader(results,args.organized_dir); d,_,_=loader.load(); d=d.reset_index(drop=True).copy(); d['fips']=d.fips.str.zfill(5)
        sources.update({f'{k[0]}/{k[1]}':v for k,v in loader.used.items()})
        legacy=args.legacy_file or (loader.org or results)/'E3_14_Manuscript_Final'/'01_Predictions_and_Uncertainty_Full.csv'
        d,legacy_note=attach_legacy(d,legacy)
        if legacy.is_file(): sources['legacy']=str(legacy)
        if not args.skip_extensions:
            try:
                path=resolve_fixed(loader,args.fixed_file); fixed=load_fixed(path,d); sources['fixed_calendar']=str(path)
            except (FileNotFoundError,ImportError,ValueError) as e: status['Table7']='NOT RUN: '+str(e); print(status['Table7'])
    validate(d,not args.self_test)
    predcols=KEYS+MODELS+[c for c in ['PAMP_Final','PAMP_Final_PlusStress'] if c in d]
    save('01_Original_Predictions',d[predcols]);
    identity=[dict(Check='S9_75_25',MaxAbsDiff=float(np.max(np.abs(d[MAIN_REF]-(.75*d[HIER_REF]+.25*d[MIXED_REF])))))]
    if {'PAMP_Final','PAMP_Final_PlusStress'}<=set(d): identity.append(dict(Check='Legacy_Stress_minus_Final',MaxAbsDiff=float(np.max(np.abs(d.PAMP_Final_PlusStress-d.PAMP_Final)))))
    save('Model_Identity',pd.DataFrame(identity)); t1,t2a,t2b,t3,t5=point_tables(d,min(args.n_boot,100) if args.self_test else args.n_boot)
    for name,z in [('Table1_Overall_LOYO_Metrics',t1),('Table2a_Metrics_by_Year',t2a),('Table2b_Metrics_by_State_and_Period',t2b),('Table3_Paired_Block_Bootstrap',t3),('Table5_Residual_Morans_I',t5)]: save(name,z)
    status['Table1_2_3_5']='Archived retrospective OOF; not retrained; separate year/county bootstrap conditional on saved predictions'
    print(t1.to_string(index=False),flush=True)
    print('[Table3] S9 comparisons:',t3[t3.Candidate==MAIN_REF].to_string(index=False),sep='\n',flush=True)
    X=stress_features(d); z,roles=interval_diagnostics(d,X)
    status['Table4']='Archived cross-year diagnostic only; strict future-year calibration NOT RUN'
    if args.calibration_oof:
        z2,r2=independent_intervals(d,X,args.calibration_oof); z=pd.concat([z,z2],ignore_index=True); roles+=r2; sources['external_calibration']=str(args.calibration_oof); status['Table4']+='; external disjoint-year split evaluated, training provenance not independently verified'
    save('Table4_Interval_OOF',z); im=interval_metrics(z); save('Table4a_Probabilistic_Calibration',im[im.group=='All']); save('Table4b_Conditional_Coverage',im[im.group!='All']); (out/'Table4_Roles.json').write_text(json.dumps(roles,indent=2),encoding='utf-8')
    print('[Table4] S9 interval diagnostics:',im[im.group=='All'].to_string(index=False),sep='\n',flush=True)
    save('Table8_Physical_Stress_Sensitivity',mechanism(d)); status['Table8']='Fold-local EB anomaly ridge associations; not causal or S9 feature importance'
    if not args.skip_extensions:
        with threadpool_limits(limits=args.threads):
            z,mt,au=run_stage(d,args.threads,args.self_test); save('Table6_Extension_OOF',z); save('Table6_InSeason_LeadTime',mt); audit+=au
            save('Table6_Paired_Bootstrap',extension_bootstrap(z,d,None,min(args.n_boot,100) if args.self_test else args.n_boot,True))
            print(mt.to_string(index=False),flush=True)
            status['Table6']='Separate stage-specific extension, Complete System experts; retrospective state-heading windows, not exact S9 or prospective forecast'
            if fixed is not None:
                z,mt,c,au=run_transfer(d,fixed,args.threads,args.self_test); save('Table7_Extension_OOF',z); save('Table7_Spatial_Spatiotemporal_CV',mt); save('Spatial_Blocks',c); audit+=au
                save('Table7_Paired_Bootstrap',extension_bootstrap(z,d,c,min(args.n_boot,100) if args.self_test else args.n_boot))
                print(mt.to_string(index=False),flush=True)
                status['Table7']='Separate GP/physical/tree extension on E38 state windows + E2 genuine fixed-calendar features; not original S9'
    else: status.update(Table6='SKIPPED',Table7='SKIPPED')
    (out/'Extension_Fold_Audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    status['ExtensionBootstrap']='Conditional on saved predictions; separate block resampling; only five spatial blocks and seven years; exploratory' if not args.skip_extensions else 'SKIPPED'
    manifest=dict(synthetic=args.self_test,main_model=MAIN_REF,legacy=legacy_note,source_files={k:dict(path=v,sha256=sha(v)) for k,v in sources.items()},status=status,tree_family=['ExtraTrees'] if args.self_test else available_tree_names(False),notes=['Original S9 formula and predictions preserved.','V3 relative scale: ridge alpha 300, log-scale shrinkage .25, ratio bounds .8–1.25; fixed exploratory settings after V2 review, not independently validated. Homo retained as primary diagnostic.','V2 stage and transfer training functions unchanged.','2022-2023 is a period label, not independently verified drought classification.','Actual heading date availability and upstream preprocessing not audited.','No model/weight selected using outer test scores in V2 extensions; inner Ridge alpha selection shares outer-training preprocessing, so not claimed fully nested.','Table6/7 are not the original S9.','Original S9 proper split calibration requires new upstream prediction caches.','No guarantee that modified extensions outperform historical results.'])
    (out/'Run_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    summary=['# PAMP Manuscript V3 Final','', '## Protocol status','',*['- '+k+': '+v for k,v in status.items()]]
    for name,z in tables.items():
        if 'OOF' in name or name in ['01_Original_Predictions','Spatial_Blocks']: continue
        summary+=['','## '+name,df_to_md(z)]
    (out/'00_Manuscript_Master_Tables.md').write_text('\n'.join(summary),encoding='utf-8')
    print('Output:',out,'\nStatus:',status,flush=True)

if __name__=='__main__': main()
