#!/usr/bin/env python3
"""
Unified 6-Family (9-Model) x 7-Park x 4-Level Multi-Scale Movement Benchmark Engine
Local CPU parametric, FP32 neural, diffusion and RadialSafe_v2 models.
Zero data leakage (strict animal-level holdout + training-only spatial fields + causal origin ERA5 weather).
"""
import argparse, json, math, os, time, zlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.ndimage import gaussian_filter, distance_transform_edt
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_DIR = OUT_DIR = Path(__file__).resolve().parent
REGISTRY = DATA_DIR.parents[1] / "09_multiscale_benchmark_execution/raw_outputs/parks_registry.json"
SEED = 20261206
N_RINGS = 4
N_ANGLES = 8
K_CAND = N_RINGS * N_ANGLES  # 32 stratified candidates
HIST_LEN = 12
PATCH_R = 2  # 5x5 local spatial patch
PATCH_SIDE = 2 * PATCH_R + 1

WX_COLS = [
    "wx_temp_c",
    "wx_rh_pct",
    "wx_precip_1h_mm",
    "wx_wind_kmh",
    "wx_precip_24h_lag_mm",
    "wx_temp_24h_anom_c",
]


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def wrap_angle(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class TrainingLandscapeGrid:
    """Strictly training-animal-derived 4-channel landscape grid (zero test leakage)."""
    def __init__(self, x_train, y_train, grid_res_m=None):
        span = max(np.ptp(x_train), np.ptp(y_train), 5000.0)
        if grid_res_m is None:
            grid_res_m = max(100.0, min(1000.0, span / 160.0))
        self.res = float(grid_res_m)
        pad = max(12000.0, 0.25 * span)
        self.xmin = float(np.min(x_train) - pad)
        self.xmax = float(np.max(x_train) + pad)
        self.ymin = float(np.min(y_train) - pad)
        self.ymax = float(np.max(y_train) + pad)
        self.nx = int(math.ceil((self.xmax - self.xmin) / self.res)) + 1
        self.ny = int(math.ceil((self.ymax - self.ymin) / self.res)) + 1
        if max(self.nx, self.ny) > 400:
            self.res = max((self.xmax - self.xmin), (self.ymax - self.ymin)) / 380.0
            self.nx = int(math.ceil((self.xmax - self.xmin) / self.res)) + 1
            self.ny = int(math.ceil((self.ymax - self.ymin) / self.res)) + 1

        ix = np.clip(((x_train - self.xmin) / self.res).astype(int), 0, self.nx - 1)
        iy = np.clip(((y_train - self.ymin) / self.res).astype(int), 0, self.ny - 1)
        hist = np.zeros((self.ny, self.nx), dtype=np.float32)
        np.add.at(hist, (iy, ix), 1.0)

        s_fine = max(1.0, 250.0 / self.res)
        s_meso = max(2.0, 1200.0 / self.res)
        s_macro = max(4.0, 4500.0 / self.res)
        c0 = np.log1p(gaussian_filter(hist, sigma=s_fine))
        c1 = np.log1p(gaussian_filter(hist, sigma=s_meso))
        c2 = np.log1p(gaussian_filter(hist, sigma=s_macro))
        pos = c2[c2 > 0]
        thr = float(np.quantile(pos, 0.10)) if len(pos) > 0 else 0.01
        inside = c2 >= thr
        dist_out = distance_transform_edt(~inside) * self.res
        dist_in = distance_transform_edt(inside) * self.res
        c3 = (dist_in - dist_out) / max(span * 0.1, 1000.0)

        chans = np.stack([c0, c1, c2, c3], axis=0).astype(np.float32)
        self.mean = chans.mean(axis=(1, 2), keepdims=True)
        self.std = np.maximum(chans.std(axis=(1, 2), keepdims=True), 1e-4)
        self.grid = (chans - self.mean) / self.std  # [4, ny, nx]
        self.inside_mask = inside  # [ny, nx] bool

    def sample_point(self, x, y):
        ix = np.clip(((np.asarray(x) - self.xmin) / self.res).astype(int), 0, self.nx - 1)
        iy = np.clip(((np.asarray(y) - self.ymin) / self.res).astype(int), 0, self.ny - 1)
        return np.moveaxis(self.grid[:, iy, ix], 0, -1)

    def sample_patch(self, x, y):
        x_a = np.asarray(x)
        y_a = np.asarray(y)
        orig_shape = x_a.shape
        xf = x_a.ravel()
        yf = y_a.ravel()
        ix = np.clip(((xf - self.xmin) / self.res).astype(int), PATCH_R, self.nx - 1 - PATCH_R)
        iy = np.clip(((yf - self.ymin) / self.res).astype(int), PATCH_R, self.ny - 1 - PATCH_R)
        offs = np.arange(-PATCH_R, PATCH_R + 1)
        oy, ox = np.meshgrid(offs, offs, indexing="ij")
        gy = iy[:, None, None] + oy[None, :, :]
        gx = ix[:, None, None] + ox[None, :, :]
        patches = np.transpose(self.grid[:, gy, gx], (1, 0, 2, 3))
        return patches.reshape(*orig_shape, 4, PATCH_SIDE, PATCH_SIDE)

    def patch_indices(self, x, y):
        ix = np.clip(((x - self.xmin) / self.res).astype(int), PATCH_R, self.nx - 1 - PATCH_R)
        iy = np.clip(((y - self.ymin) / self.res).astype(int), PATCH_R, self.ny - 1 - PATCH_R)
        return iy * self.nx + ix

    def is_inside_core(self, x, y):
        ix = np.clip(((np.asarray(x) - self.xmin) / self.res).astype(int), 0, self.nx - 1)
        iy = np.clip(((np.asarray(y) - self.ymin) / self.res).astype(int), 0, self.ny - 1)
        return self.inside_mask[iy, ix]


def extract_sequences_and_steps(df, target_dt_h):
    df = df.sort_values(["animal_id", "timestamp_utc"]).reset_index(drop=True)
    records = []
    wx_vals = df[WX_COLS].to_numpy(dtype=np.float32)
    for aid, grp in df.groupby("animal_id", sort=True):
        idx = grp.index.to_numpy()
        if len(idx) < HIST_LEN + 5:
            continue
        x = grp["x_m"].to_numpy(dtype=np.float64)
        y = grp["y_m"].to_numpy(dtype=np.float64)
        ts = grp["timestamp_utc"].to_numpy()
        sh = grp["solar_hour"].to_numpy(dtype=np.float64)
        reg = grp["regime_tag"].astype(str).to_numpy()
        wx = wx_vals[idx]
        dt_h = np.zeros(len(idx), dtype=np.float64)
        dt_h[1:] = (pd.Series(ts[1:]) - pd.Series(ts[:-1])).dt.total_seconds().to_numpy() / 3600.0
        dx = np.zeros(len(idx), dtype=np.float64)
        dy = np.zeros(len(idx), dtype=np.float64)
        dx[1:] = x[1:] - x[:-1]
        dy[1:] = y[1:] - y[:-1]
        sl = np.hypot(dx, dy)
        hd = np.arctan2(dy, dx)
        valid_step = (dt_h >= 0.65 * target_dt_h) & (dt_h <= 1.45 * target_dt_h) & (sl >= 1.0)
        ta = np.zeros(len(idx), dtype=np.float64)
        ta[2:] = wrap_angle(hd[2:] - hd[1:-1])
        records.append({
            "animal_id": str(aid),
            "x": x, "y": y, "ts": ts, "solar_hour": sh, "regime": reg, "wx": wx,
            "dt_h": dt_h, "dx": dx, "dy": dy, "sl": sl, "hd": hd, "ta": ta,
            "valid_step": valid_step,
        })
    return records


def split_animals(records, regime_mode=None):
    if regime_mode == "fence_pre_to_post":
        return records, records, records, "fence_pre_to_post"
    aids = sorted([r["animal_id"] for r in records])
    rng = np.random.default_rng(SEED)
    perm = list(rng.permutation(aids))
    n = len(perm)
    n_test = max(2, int(round(0.25 * n)))
    n_val = max(1, int(round(0.15 * n)))
    if n <= 7:
        n_test = 2
        n_val = 1
    test_ids = set(perm[:n_test])
    val_ids = set(perm[n_test:n_test + n_val])
    train_ids = set(perm[n_test + n_val:])
    tr = [r for r in records if r["animal_id"] in train_ids]
    va = [r for r in records if r["animal_id"] in val_ids]
    te = [r for r in records if r["animal_id"] in test_ids]
    assert not (train_ids & test_ids) and not (val_ids & test_ids) and not (train_ids & val_ids)
    return tr, va, te, "animal_holdout"


def build_samples(records, target_dt_h, max_samples=None, regime_filter=None, require_horizon_h=0.0, ts_min=None, ts_max=None):
    out = []
    horizon_steps = int(round(require_horizon_h / target_dt_h)) if require_horizon_h > 0 else 0
    for r in records:
        n = len(r["x"])
        times = pd.DatetimeIndex(r["ts"])
        if times.hasnans or not times.is_monotonic_increasing:
            raise ValueError("Expected sorted, complete timestamps")
        seconds = (times - times[0]).total_seconds().to_numpy()
        # A range is clean iff its prefix counts of forbidden rows are equal.
        bad = np.zeros(n, dtype=bool) if regime_filter is None else r["regime"] != regime_filter
        bad_hist = np.r_[0, np.cumsum(bad | (times < ts_min if ts_min is not None else False))]
        bad_target = np.r_[0, np.cumsum(bad | (times > ts_max if ts_max is not None else False))]
        offsets = np.arange(1, int(round(72.0 / target_dt_h)) + 1) * target_dt_h
        for i in range(HIST_LEN + 1, n - 1 - horizon_steps):
            # The first turn is a difference of two headings, so it consumes one
            # more location than the first step length (i-HIST_LEN).
            hist_start = i - HIST_LEN - 1
            if bad_hist[i + 2] != bad_hist[hist_start] or bad_target[i + 2] != bad_target[i]:
                continue
            if horizon_steps and bad_target[i + horizon_steps + 1] != bad_target[i]:
                continue
            max_target_idx = i + 1
            if not (r["valid_step"][i] and r["valid_step"][i + 1]):
                continue
            hist_sl = r["sl"][i - HIST_LEN + 1:i + 1]
            hist_ta = r["ta"][i - HIST_LEN + 1:i + 1]
            hist_sh = r["solar_hour"][i - HIST_LEN + 1:i + 1]
            hist_v = r["valid_step"][i - HIST_LEN + 1:i + 1].astype(np.float32)
            obs_future = None
            if horizon_steps > 0:
                elap_h = (seconds[i:min(n, i + horizon_steps + 24)] - seconds[i]) / 3600
                idx24 = np.argmin(np.abs(elap_h - 24.0))
                idx72 = np.argmin(np.abs(elap_h - 72.0))
                if abs(elap_h[idx24] - 24.0) > max(2.0, target_dt_h) or abs(elap_h[idx72] - 72.0) > max(3.0, target_dt_h):
                    continue
                idx168 = np.argmin(np.abs(elap_h - 168.0))
                has168 = abs(elap_h[idx168] - 168.0) <= max(4.0, target_dt_h)
                n_steps_72 = int(round(72.0 / target_dt_h))
                obs_xy_72 = np.full((n_steps_72, 2), np.nan, dtype=np.float64)
                # argmin takes the first row on an exact tie, as in 09.
                nearest = np.argmin(np.abs(elap_h[:, None] - offsets), axis=0)
                used = np.abs(elap_h[nearest] - offsets) <= 0.45 * target_dt_h
                used_rows = nearest[used]
                max_target_idx = i + max(1, idx24, idx72, int(used_rows.max(initial=0)),
                                         idx168 if has168 else 0)
                if bad_target[max_target_idx + 1] != bad_target[i]:
                    continue
                obs_xy_72[used, 0] = r["x"][i + used_rows]
                obs_xy_72[used, 1] = r["y"][i + used_rows]
                obs_future = {
                    "xy24": (float(r["x"][i + idx24]), float(r["y"][i + idx24])),
                    "xy72": (float(r["x"][i + idx72]), float(r["y"][i + idx72])),
                    "xy168": (float(r["x"][i + idx168]), float(r["y"][i + idx168])) if has168 else None,
                    "obs_xy_72": obs_xy_72,
                    "source_rows": i + used_rows,
                    "wx_origin": r["wx"][i].copy(),
                }
            out.append({
                "animal_id": r["animal_id"],
                "orig_idx": i, "hist_start_idx": hist_start, "max_target_idx": max_target_idx,
                "min_hist_ts": times[hist_start], "max_target_ts": times[max_target_idx],
                "x0": float(r["x"][i]), "y0": float(r["y"][i]),
                "hd0": float(r["hd"][i]), "sl0": float(r["sl"][i]),
                "x1": float(r["x"][i + 1]), "y1": float(r["y"][i + 1]),
                "sl1": float(r["sl"][i + 1]), "ta1": float(r["ta"][i + 1]),
                "dt1": float(r["dt_h"][i + 1]),
                "solar_hour": float(r["solar_hour"][i]),
                "wx": r["wx"][i].astype(np.float32),
                "regime": str(r["regime"][i]),
                "hist_sl": np.where(hist_v > 0, hist_sl, 0.0).astype(np.float32),
                "hist_ta": np.where(hist_v > 0, hist_ta, 0.0).astype(np.float32),
                "hist_sh": hist_sh.astype(np.float32),
                "hist_v": hist_v,
                "obs_future": obs_future,
            })
    if max_samples is not None and len(out) > max_samples:
        if require_horizon_h > 0:
            min_gap = max(1, int(round(48.0 / target_dt_h)))
            by_a = {}
            for s in out:
                by_a.setdefault(s["animal_id"], []).append(s)
            picked = []
            per_a = max(4, max_samples // max(1, len(by_a)))
            for aid in sorted(by_a.keys()):
                last_i = -10**9
                kept = []
                for s in by_a[aid]:
                    if s["orig_idx"] - last_i >= min_gap:
                        kept.append(s)
                        last_i = s["orig_idx"]
                if len(kept) > per_a:
                    sel = np.linspace(0, len(kept) - 1, per_a, dtype=int)
                    kept = [kept[j] for j in sel]
                picked.extend(kept)
            out = picked[:max_samples]
        else:
            rng = np.random.default_rng(SEED + len(out))
            sel = np.sort(rng.choice(len(out), size=max_samples, replace=False))
            out = [out[j] for j in sel]
    return out


def audit_window(samples, records, regime, lower=None, upper=None, check_coords=False):
    by_id = {r["animal_id"]: r for r in records}
    for s in samples:
        r = by_id[s["animal_id"]]
        start, i, end = s["hist_start_idx"], s["orig_idx"], s["max_target_idx"]
        assert start == i - HIST_LEN - 1 and end >= i + 1
        assert np.all(r["regime"][start:end + 1] == regime)
        assert s["min_hist_ts"] == r["ts"][start] and s["max_target_ts"] == r["ts"][end]
        assert lower is None or s["min_hist_ts"] >= lower
        assert upper is None or s["max_target_ts"] <= upper
        if check_coords:
            future = s["obs_future"]
            xy, rows = future["obs_xy_72"], future["source_rows"]
            assert np.all((rows >= i) & (rows <= end))
            expected = np.column_stack([r["x"][rows], r["y"][rows]])
            observed = xy[~np.isnan(xy).all(axis=1)]
            np.testing.assert_array_equal(observed, expected)
    return min(s["min_hist_ts"] for s in samples), max(s["max_target_ts"] for s in samples)


def fit_gamma_kernel(train_samples):
    sls = np.array([s["sl1"] for s in train_samples], dtype=np.float64)
    sls = np.clip(sls, 1.0, np.quantile(sls, 0.995))
    shape, _, scale = stats.gamma.fit(sls, floc=0.0)
    shape = float(np.clip(shape, 0.25, 8.0))
    scale = float(np.clip(scale, 5.0, 50000.0))
    q_edges = np.linspace(0.0, 1.0, N_RINGS + 1)
    q_mids = 0.5 * (q_edges[:-1] + q_edges[1:])
    ring_edges = stats.gamma.ppf(np.clip(q_edges, 1e-4, 1.0 - 1e-4), a=shape, scale=scale)
    ring_mids = stats.gamma.ppf(q_mids, a=shape, scale=scale)
    tas = np.array([s["ta1"] for s in train_samples], dtype=np.float64)
    Rbar = float(np.clip(np.mean(np.cos(tas)), 0.01, 0.95))
    kappa = float(Rbar * (2.0 - Rbar**2) / max(1.0 - Rbar**2, 1e-3))
    sl_scale = float(np.median(sls))
    return {
        "shape": shape, "scale": scale, "kappa": kappa, "sl_scale": sl_scale,
        "ring_edges": ring_edges.tolist(), "ring_mids": ring_mids.tolist(),
        "sl_max": float(np.quantile(sls, 0.995)),
    }


def make_matched_candidates(samples, gamma_cfg, rng):
    N = len(samples)
    edges = np.array(gamma_cfg["ring_edges"], dtype=np.float64)
    shape, scale = gamma_cfg["shape"], gamma_cfg["scale"]
    q_edges = np.linspace(0.0, 1.0, N_RINGS + 1)

    cand_x = np.zeros((N, K_CAND), dtype=np.float64)
    cand_y = np.zeros((N, K_CAND), dtype=np.float64)
    cand_sl = np.zeros((N, K_CAND), dtype=np.float64)
    cand_ta = np.zeros((N, K_CAND), dtype=np.float64)
    cand_ring = np.zeros((N, K_CAND), dtype=np.int64)
    base_logp = np.zeros((N, K_CAND), dtype=np.float64)

    for n_i, s in enumerate(samples):
        obs_sl = float(s["sl1"])
        obs_ta = float(s["ta1"])
        obs_ring = int(np.clip(np.searchsorted(edges[1:-1], obs_sl), 0, N_RINGS - 1))
        cand_x[n_i, 0] = s["x1"]
        cand_y[n_i, 0] = s["y1"]
        cand_sl[n_i, 0] = obs_sl
        cand_ta[n_i, 0] = obs_ta
        cand_ring[n_i, 0] = obs_ring

        col = 1
        ang_shift = rng.uniform(-np.pi, np.pi, size=N_RINGS)
        for r in range(N_RINGS):
            m_need = (N_ANGLES - 1) if r == obs_ring else N_ANGLES
            u = rng.uniform(q_edges[r] + 1e-4, q_edges[r + 1] - 1e-4, size=m_need)
            r_sls = stats.gamma.ppf(u, a=shape, scale=scale)
            r_sls = np.clip(r_sls, 1.0, gamma_cfg["sl_max"] * 1.25)
            base_angs = np.linspace(-np.pi, np.pi, m_need, endpoint=False) + ang_shift[r]
            r_tas = wrap_angle(base_angs + rng.uniform(-np.pi / (2 * m_need), np.pi / (2 * m_need), size=m_need))
            abs_ang = s["hd0"] + r_tas
            cand_x[n_i, col:col + m_need] = s["x0"] + r_sls * np.cos(abs_ang)
            cand_y[n_i, col:col + m_need] = s["y0"] + r_sls * np.sin(abs_ang)
            cand_sl[n_i, col:col + m_need] = r_sls
            cand_ta[n_i, col:col + m_need] = r_tas
            cand_ring[n_i, col:col + m_need] = r
            col += m_need

        raw_b = gamma_cfg["kappa"] * np.cos(cand_ta[n_i])
        for r in range(N_RINGS):
            mask = cand_ring[n_i] == r
            rb = raw_b[mask]
            rb = rb - np.max(rb)
            lse = np.log(np.sum(np.exp(rb)))
            base_logp[n_i, mask] = (rb - lse) - math.log(N_RINGS)

    return {
        "cand_x": cand_x, "cand_y": cand_y, "cand_sl": cand_sl,
        "cand_ta": cand_ta, "cand_ring": cand_ring, "base_logp": base_logp,
    }


def extract_tabular_features(samples, cand, grid, wx_mean, wx_std, sl_scale, mode="static"):
    log_sl = np.log1p(cand["cand_sl"] / sl_scale)
    lin_sl = cand["cand_sl"] / sl_scale
    cos_ta = np.cos(cand["cand_ta"])
    env = grid.sample_point(cand["cand_x"], cand["cand_y"])
    feats = [log_sl[..., None], lin_sl[..., None], cos_ta[..., None], env]
    if mode == "dynamic_smooth":
        sh = np.array([s["solar_hour"] for s in samples], dtype=np.float64)[:, None]
        s1 = np.sin(2.0 * np.pi * sh / 24.0)
        c1 = np.cos(2.0 * np.pi * sh / 24.0)
        s2 = np.sin(4.0 * np.pi * sh / 24.0)
        c2 = np.cos(4.0 * np.pi * sh / 24.0)
        wx = (np.stack([s["wx"] for s in samples], axis=0) - wx_mean) / wx_std
        wx_t = wx[:, None, 0]
        wx_p = wx[:, None, 4]
        env_sq = env ** 2
        inter = np.stack([
            log_sl * s1, log_sl * c1, log_sl * s2, log_sl * c2,
            cos_ta * s1, cos_ta * c1,
            log_sl * wx_t, log_sl * wx_p,
            env[:, :, 0] * wx_t, env[:, :, 3] * wx_p,
            (log_sl ** 2),
        ], axis=-1)
        feats.extend([env_sq, inter])
    return np.concatenate(feats, axis=-1).astype(np.float64)


def fit_cond_logit(X, l2=1e-2):
    N, K, Fdim = X.shape
    X_diff = X - X[:, 0:1, :]

    def loss_and_grad(w):
        logits = np.tensordot(X_diff, w, axes=([2], [0]))
        m = np.max(logits, axis=1, keepdims=True)
        ex = np.exp(logits - m)
        s = np.sum(ex, axis=1, keepdims=True)
        probs = ex / s
        nll = np.mean(m[:, 0] + np.log(s[:, 0])) + 0.5 * l2 * np.dot(w, w)
        grad = np.einsum("nk,nkf->f", probs, X_diff) / N + l2 * w
        return float(nll), grad

    res = optimize.minimize(loss_and_grad, np.zeros(Fdim), jac=True, method="L-BFGS-B", options={"maxiter": 200})
    return res.x.astype(np.float64)


def fit_langevin_sde(train_samples, grid):
    v_prev, v_next, dts, grads = [], [], [], []
    eps_m = max(150.0, grid.res)
    for s in train_samples:
        dt = max(s["dt1"], 0.1)
        vx0 = s["sl0"] * math.cos(s["hd0"]) / dt
        vy0 = s["sl0"] * math.sin(s["hd0"]) / dt
        vx1 = (s["x1"] - s["x0"]) / dt
        vy1 = (s["y1"] - s["y0"]) / dt
        g_xp = grid.sample_point(s["x0"] + eps_m, s["y0"])
        g_xm = grid.sample_point(s["x0"] - eps_m, s["y0"])
        g_yp = grid.sample_point(s["x0"], s["y0"] + eps_m)
        g_ym = grid.sample_point(s["x0"], s["y0"] - eps_m)
        gx = ((g_xp[1] + g_xp[2]) - (g_xm[1] + g_xm[2])) / (2.0 * eps_m)
        gy = ((g_yp[1] + g_yp[2]) - (g_ym[1] + g_ym[2])) / (2.0 * eps_m)
        v_prev.append([vx0, vy0])
        v_next.append([vx1, vy1])
        dts.append(dt)
        grads.append([gx, gy])
    v_prev = np.asarray(v_prev, dtype=np.float64)
    v_next = np.asarray(v_next, dtype=np.float64)
    dts = np.asarray(dts, dtype=np.float64)
    grads = np.asarray(grads, dtype=np.float64)
    dt_med = float(np.median(dts))

    num = np.sum(v_prev * v_next)
    den = max(np.sum(v_prev * v_prev), 1e-6)
    alpha = float(np.clip(num / den, 0.02, 0.92))
    beta = float(-math.log(alpha) / max(dt_med, 0.1))
    res = v_next - np.exp(-beta * dts)[:, None] * v_prev
    g_scale = np.maximum(np.sum(grads * grads), 1e-12)
    c_grad = float(np.clip(np.sum(res * grads) / g_scale, -5e6, 5e6))
    pred_res = res - c_grad * grads
    var_factor = np.maximum((1.0 - np.exp(-2.0 * beta * dts)) / (2.0 * beta), 1e-4)
    sigma2 = float(np.mean(np.sum(pred_res ** 2, axis=1) / (2.0 * var_factor)))
    sigma = float(math.sqrt(max(sigma2, 1.0)))
    return {"beta": beta, "c_grad": c_grad, "sigma": sigma, "eps_m": float(eps_m)}


def score_langevin_candidates(samples, cand, grid, l_cfg):
    N, K = cand["cand_x"].shape
    logits = np.zeros((N, K), dtype=np.float64)
    beta, c_grad, sigma, eps_m = l_cfg["beta"], l_cfg["c_grad"], l_cfg["sigma"], l_cfg["eps_m"]
    for i, s in enumerate(samples):
        dt = max(s["dt1"], 0.1)
        vx0 = s["sl0"] * math.cos(s["hd0"]) / dt
        vy0 = s["sl0"] * math.sin(s["hd0"]) / dt
        g_xp = grid.sample_point(s["x0"] + eps_m, s["y0"])
        g_xm = grid.sample_point(s["x0"] - eps_m, s["y0"])
        g_yp = grid.sample_point(s["x0"], s["y0"] + eps_m)
        g_ym = grid.sample_point(s["x0"], s["y0"] - eps_m)
        gx = ((g_xp[1] + g_xp[2]) - (g_xm[1] + g_xm[2])) / (2.0 * eps_m)
        gy = ((g_yp[1] + g_yp[2]) - (g_ym[1] + g_ym[2])) / (2.0 * eps_m)
        a = math.exp(-beta * dt)
        mu_vx = a * vx0 + (1.0 - a) * c_grad * gx
        mu_vy = a * vy0 + (1.0 - a) * c_grad * gy
        var = max((sigma ** 2) * (1.0 - math.exp(-2.0 * beta * dt)) / (2.0 * beta), 1.0)
        cand_vx = (cand["cand_x"][i] - s["x0"]) / dt
        cand_vy = (cand["cand_y"][i] - s["y0"]) / dt
        logits[i] = -0.5 * ((cand_vx - mu_vx) ** 2 + (cand_vy - mu_vy) ** 2) / var
    return logits


class SpatialPatchEncoder(nn.Module):
    def __init__(self, in_ch=4, out_dim=48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 32, kernel_size=3, padding=0),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(32 * 9, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, patches):
        # Identical integer grid cells have identical patches. Encode each once;
        # gather preserves multiplicities and accumulates all their gradients.
        grid = self.grid
        unique, inverse = torch.unique(patches, return_inverse=True)
        ids = unique.numpy()
        x = grid.xmin + (ids % grid.nx + 0.5) * grid.res
        y = grid.ymin + (ids // grid.nx + 0.5) * grid.res
        raw = torch.from_numpy(grid.sample_patch(x, y))
        return self.net(raw)[inverse.reshape(patches.shape)]


class DeepSSFNet(nn.Module):
    def __init__(self, use_weather=False, wx_dim=6):
        super().__init__()
        self.use_weather = use_weather
        self.patch_enc = SpatialPatchEncoder(in_ch=4, out_dim=48)
        in_dim = 48 + 4 + 4 + (wx_dim if use_weather else 0)
        self.head = nn.Sequential(
            nn.Linear(in_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(96, 48),
            nn.GELU(),
            nn.Linear(48, 1),
        )

    def forward(self, patches, kin, diel, wx=None):
        B, K = kin.shape[:2]
        pe = self.patch_enc(patches)
        parts = [pe, kin, diel[:, None, :].expand(B, K, -1)]
        if self.use_weather:
            parts.append(wx[:, None, :].expand(B, K, -1))
        return self.head(torch.cat(parts, dim=-1)).squeeze(-1)


class AGTMoveFormerNet(nn.Module):
    def __init__(self, radial_safe_v2=False, wx_dim=6, d_model=64, alpha=4.0):
        super().__init__()
        self.radial_safe_v2 = radial_safe_v2
        self.alpha = float(alpha)
        self.patch_enc = SpatialPatchEncoder(in_ch=4, out_dim=48)
        self.hist_in = nn.Linear(6, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, HIST_LEN, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.wx_q = nn.Linear(wx_dim + 4, d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.1, batch_first=True)
        self.ctx_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(48 + 4 + d_model, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(96, 48),
            nn.GELU(),
            nn.Linear(48, 1),
        )

    def forward(self, patches, kin, diel, wx, hist, base_logp=None, cand_ring=None, return_health=False):
        B, K = kin.shape[:2]
        h_tok = self.hist_in(hist) + self.pos_emb
        h_enc = self.transformer(h_tok)
        q = self.wx_q(torch.cat([wx, diel], dim=-1)).unsqueeze(1)
        ctx, _ = self.cross_attn(q, h_enc, h_enc)
        ctx = self.ctx_norm(ctx.squeeze(1) + h_enc[:, -1, :])
        pe = self.patch_enc(patches)
        delta = self.head(torch.cat([pe, kin, ctx[:, None, :].expand(B, K, -1)], dim=-1)).squeeze(-1)

        if not self.radial_safe_v2:
            if return_health:
                return delta, {}
            return delta

        assert base_logp is not None and cand_ring is not None
        # Compute RadialSafe_v2 ring conservation in FP32 for exact < 1e-6 mass preservation
        delta32 = delta.float()
        base32 = base_logp.float()
        out_logp = torch.empty_like(base32)
        centered_all = torch.empty_like(delta32)
        bounded_all = torch.empty_like(delta32)
        ring_errs = []
        neg_inf = torch.tensor(-1e9, device=delta32.device, dtype=torch.float32)
        for r in range(N_RINGS):
            mask = (cand_ring == r)
            m_f = mask.float()
            cnt = m_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            r_mean = (delta32 * m_f).sum(dim=1, keepdim=True) / cnt
            d_c = (delta32 - r_mean) * m_f
            d_b = self.alpha * torch.tanh(d_c / self.alpha) * m_f
            b_r = torch.where(mask, base32, neg_inf)
            b_mass = torch.logsumexp(b_r, dim=1, keepdim=True)
            comb_r = torch.where(mask, base32 + d_b, neg_inf)
            comb_lse = torch.logsumexp(comb_r, dim=1, keepdim=True)
            new_r = (base32 + d_b) - comb_lse + b_mass
            out_logp = torch.where(mask, new_r, out_logp)
            centered_all = torch.where(mask, d_c, centered_all)
            bounded_all = torch.where(mask, d_b, bounded_all)
            if return_health:
                new_mass = torch.logsumexp(torch.where(mask, new_r, neg_inf), dim=1)
                ring_errs.append((new_mass.exp() - b_mass.squeeze(1).exp()).abs().max())

        if return_health:
            sat_frac = (bounded_all.abs() > 0.95 * self.alpha).float().mean().item()
            wr_std = centered_all.std().item()
            max_err = max(e.item() for e in ring_errs) if ring_errs else 0.0
            return out_logp, {
                "saturation_frac": float(sat_frac),
                "within_ring_std": float(wr_std),
                "max_ring_mass_err": float(max_err),
            }
        return out_logp


class TrajDiffFlowNet(nn.Module):
    def __init__(self, h_steps, wx_dim=6, hidden=192):
        super().__init__()
        self.h_steps = h_steps
        self.traj_dim = 2 * h_steps
        cond_dim = 4 + wx_dim + 4 + 12
        self.t_emb = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 32))
        self.net = nn.Sequential(
            nn.Linear(self.traj_dim + cond_dim + 32, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.traj_dim),
        )

    def forward(self, z_t, t, cond):
        te = self.t_emb(t)
        return self.net(torch.cat([z_t, cond, te], dim=-1))

    @torch.no_grad()
    def sample(self, cond, n_draws=50, n_steps=16):
        B, C = cond.shape
        device = cond.device
        c_rep = cond[:, None, :].expand(B, n_draws, C).reshape(B * n_draws, C)
        z = torch.randn(B * n_draws, self.traj_dim, device=device)
        dt = 1.0 / n_steps
        for k in range(n_steps):
            t_val = torch.full((B * n_draws, 1), (k + 0.5) * dt, device=device)
            v = self.forward(z, t_val, c_rep)
            z = z + dt * v
        return z.reshape(B, n_draws, self.h_steps, 2)


def pack_neural_tensors(samples, cand, grid, wx_mean, wx_std, sl_scale):
    patches = grid.patch_indices(cand["cand_x"], cand["cand_y"])
    kin = np.stack([
        np.log1p(cand["cand_sl"] / sl_scale),
        cand["cand_sl"] / sl_scale,
        np.cos(cand["cand_ta"]),
        np.sin(cand["cand_ta"]),
    ], axis=-1).astype(np.float32)
    sh = np.array([s["solar_hour"] for s in samples], dtype=np.float32)
    diel = np.stack([
        np.sin(2.0 * np.pi * sh / 24.0), np.cos(2.0 * np.pi * sh / 24.0),
        np.sin(4.0 * np.pi * sh / 24.0), np.cos(4.0 * np.pi * sh / 24.0),
    ], axis=-1).astype(np.float32)
    wx = ((np.stack([s["wx"] for s in samples], axis=0) - wx_mean) / wx_std).astype(np.float32)
    hist = np.stack([
        np.stack([
            np.log1p(s["hist_sl"] / sl_scale),
            np.cos(s["hist_ta"]),
            np.sin(s["hist_ta"]),
            np.sin(2.0 * np.pi * s["hist_sh"] / 24.0),
            np.cos(2.0 * np.pi * s["hist_sh"] / 24.0),
            s["hist_v"],
        ], axis=-1) for s in samples
    ], axis=0).astype(np.float32)
    return {
        "patches": patches, "kin": kin, "diel": diel, "wx": wx, "hist": hist,
        "base_logp": cand["base_logp"].astype(np.float32),
        "cand_ring": cand["cand_ring"].astype(np.int64),
    }


def train_neural_ssf(model, tr_pack, va_pack, device, epochs=12, batch_size=256, lr=2e-3, is_agt=False):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    N = len(tr_pack["diel"])
    tr_t = {k: torch.from_numpy(v).to(device) for k, v in tr_pack.items()}
    va_t = {k: torch.from_numpy(v).to(device) for k, v in va_pack.items()}
    best_val = float("inf")
    best_state = None
    best_ep = 0
    patience = 4
    bad = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N, device=device)
        for start in range(0, N, batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(True):
                if is_agt:
                    logits = model(tr_t["patches"][idx], tr_t["kin"][idx], tr_t["diel"][idx],
                                   tr_t["wx"][idx], tr_t["hist"][idx],
                                   base_logp=tr_t["base_logp"][idx], cand_ring=tr_t["cand_ring"][idx])
                else:
                    logits = model(tr_t["patches"][idx], tr_t["kin"][idx], tr_t["diel"][idx], tr_t["wx"][idx])
                loss = F.cross_entropy(logits.float(), torch.zeros(len(idx), dtype=torch.long, device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            if is_agt:
                v_logits = model(va_t["patches"], va_t["kin"], va_t["diel"], va_t["wx"], va_t["hist"],
                                 base_logp=va_t["base_logp"], cand_ring=va_t["cand_ring"])
            else:
                v_logits = model(va_t["patches"], va_t["kin"], va_t["diel"], va_t["wx"])
            v_loss = float(F.cross_entropy(v_logits.float(), torch.zeros(len(va_t["diel"]), dtype=torch.long, device=device)).item())
        if v_loss < best_val - 1e-4:
            best_val = v_loss
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"best_val_nll": best_val, "best_epoch": best_ep}


def build_trajdiff_cond(samples, grid, wx_mean, wx_std, sl_scale):
    env0 = np.stack([grid.sample_point(s["x0"], s["y0"]) for s in samples], axis=0)
    wx = (np.stack([s["wx"] for s in samples], axis=0) - wx_mean) / wx_std
    sh = np.array([s["solar_hour"] for s in samples], dtype=np.float32)
    diel = np.stack([
        np.sin(2.0 * np.pi * sh / 24.0), np.cos(2.0 * np.pi * sh / 24.0),
        np.sin(4.0 * np.pi * sh / 24.0), np.cos(4.0 * np.pi * sh / 24.0),
    ], axis=-1)
    h_sum = np.stack([
        np.concatenate([
            np.log1p(s["hist_sl"][-4:] / sl_scale),
            np.cos(s["hist_ta"][-4:]),
            [np.mean(np.log1p(s["hist_sl"] / sl_scale)), np.std(np.log1p(s["hist_sl"] / sl_scale)),
             math.cos(s["hd0"]), math.sin(s["hd0"])],
        ]) for s in samples
    ], axis=0)
    return np.concatenate([env0, wx, diel, h_sum], axis=-1).astype(np.float32)


def train_trajdiff(train_records, grid, target_dt_h, wx_mean, wx_std, sl_scale, device, epochs=25, regime_filter=None, ts_max=None):
    h_steps = int(round(72.0 / target_dt_h))
    trajs = []
    tr_samps = build_samples(train_records, target_dt_h, max_samples=2400, regime_filter=regime_filter, require_horizon_h=72.0, ts_max=ts_max)
    if len(tr_samps) < 40:
        tr_samps = build_samples(train_records, target_dt_h, max_samples=2400, regime_filter=regime_filter, require_horizon_h=24.0, ts_max=ts_max)
    valid_samps = []
    for s in tr_samps:
        xy = s["obs_future"]["obs_xy_72"]
        if np.isnan(xy).mean() > 0.35:
            continue
        df_xy = pd.DataFrame(xy, columns=["x", "y"]).interpolate(limit_direction="both")
        arr = df_xy.to_numpy(dtype=np.float64)
        pts = np.vstack([[s["x0"], s["y0"]], arr])
        dxy = np.diff(pts, axis=0) / max(sl_scale, 10.0)
        ch, sh_a = math.cos(-s["hd0"]), math.sin(-s["hd0"])
        rx = dxy[:, 0] * ch - dxy[:, 1] * sh_a
        ry = dxy[:, 0] * sh_a + dxy[:, 1] * ch
        trajs.append(np.stack([rx, ry], axis=-1).reshape(-1))
        valid_samps.append(s)
    if len(valid_samps) < 16:
        return None, h_steps, {"trained": False, "n_trajs": len(valid_samps)}
    td_start, td_end = audit_window(valid_samps, train_records, regime_filter, upper=ts_max, check_coords=True)
    cond_np = build_trajdiff_cond(valid_samps, grid, wx_mean, wx_std, sl_scale)
    traj_np = np.clip(np.asarray(trajs, dtype=np.float32), -12.0, 12.0)

    model = TrajDiffFlowNet(h_steps=h_steps).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    C_t = torch.from_numpy(cond_np).to(device)
    X1_t = torch.from_numpy(traj_np).to(device)
    N = len(valid_samps)
    bs = min(256, max(16, N // 4))
    last_loss = 0.0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=device)
        for st in range(0, N, bs):
            idx = perm[st:st + bs]
            x1 = X1_t[idx]
            x0 = torch.randn_like(x1)
            t = torch.rand(len(idx), 1, device=device)
            zt = (1.0 - t) * x0 + t * x1
            target_v = x1 - x0
            opt.zero_grad(set_to_none=True)
            pred_v = model(zt, t, C_t[idx])
            loss = F.mse_loss(pred_v, target_v)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            last_loss = float(loss.item())
    model.eval()
    return model, h_steps, {"trained": True, "n_trajs": N, "final_flow_mse": last_loss,
                            "min_hist_ts_utc": str(td_start), "max_target_ts_utc": str(td_end),
                            "regime_filter": regime_filter, "ts_max_utc": str(ts_max) if ts_max is not None else None}


def compute_unbiased_es(draws_xy, obs_xy):
    M = len(draws_xy)
    d_obs = np.linalg.norm(draws_xy - obs_xy[None, :], axis=1).mean()
    diff = draws_xy[:, None, :] - draws_xy[None, :, :]
    pair = np.linalg.norm(diff, axis=-1)
    d_pair = pair.sum() / (M * (M - 1))
    return float(d_obs - 0.5 * d_pair)


def compute_ud_metrics(sim_pts, obs_pts, res_m=2000.0):
    if len(obs_pts) < 10 or len(sim_pts) < 10:
        return {"ud_bhatt": float("nan"), "ud_tv": float("nan"), "ud_w1_m": float("nan")}
    all_pts = np.vstack([obs_pts, sim_pts])
    xmin, ymin = all_pts.min(axis=0) - res_m
    xmax, ymax = all_pts.max(axis=0) + res_m
    nx = max(4, min(200, int(math.ceil((xmax - xmin) / res_m))))
    ny = max(4, min(200, int(math.ceil((ymax - ymin) / res_m))))
    ho, _, _ = np.histogram2d(obs_pts[:, 0], obs_pts[:, 1], bins=[nx, ny], range=[[xmin, xmax], [ymin, ymax]])
    hs, _, _ = np.histogram2d(sim_pts[:, 0], sim_pts[:, 1], bins=[nx, ny], range=[[xmin, xmax], [ymin, ymax]])
    po = ho.ravel() / max(ho.sum(), 1.0)
    ps = hs.ravel() / max(hs.sum(), 1.0)
    bhatt = float(np.sum(np.sqrt(po * ps)))
    tv = float(0.5 * np.sum(np.abs(po - ps)))
    angs = np.linspace(0.0, np.pi, 8, endpoint=False)
    w1s = [stats.wasserstein_distance(obs_pts @ np.array([math.cos(a), math.sin(a)]),
                                      sim_pts @ np.array([math.cos(a), math.sin(a)])) for a in angs]
    return {"ud_bhatt": bhatt, "ud_tv": tv, "ud_w1_m": float(np.mean(w1s))}


def rollout_step_model(model_name, model_obj, test_origins, grid, gamma_cfg, wx_mean, wx_std, target_dt_h,
                       n_draws, crn_sl, crn_ta, crn_u, device):
    N, M, T, K = crn_sl.shape
    sl_scale = gamma_cfg["sl_scale"]
    ring_vec = np.repeat(np.arange(N_RINGS, dtype=np.int64), N_ANGLES)
    ring_t = torch.from_numpy(ring_vec).to(device)

    x = np.repeat(np.array([s["x0"] for s in test_origins])[:, None], M, axis=1)
    y = np.repeat(np.array([s["y0"] for s in test_origins])[:, None], M, axis=1)
    hd = np.repeat(np.array([s["hd0"] for s in test_origins])[:, None], M, axis=1)
    sh0 = np.array([s["solar_hour"] for s in test_origins], dtype=np.float64)[:, None]
    wx_norm = ((np.stack([s["wx"] for s in test_origins], axis=0) - wx_mean) / wx_std).astype(np.float32)
    wx_rep = np.repeat(wx_norm[:, None, :], M, axis=1).reshape(N * M, 6)
    wx_gpu = torch.from_numpy(wx_rep).to(device)

    hist_buf = np.zeros((N, M, HIST_LEN, 6), dtype=np.float32)
    for i, s in enumerate(test_origins):
        h6 = np.stack([
            np.log1p(s["hist_sl"] / sl_scale), np.cos(s["hist_ta"]), np.sin(s["hist_ta"]),
            np.sin(2.0 * np.pi * s["hist_sh"] / 24.0), np.cos(2.0 * np.pi * s["hist_sh"] / 24.0), s["hist_v"],
        ], axis=-1)
        hist_buf[i] = h6[None, :, :]
    hist_gpu = torch.from_numpy(hist_buf.reshape(N * M, HIST_LEN, 6)).to(device)

    paths = np.zeros((N, M, T, 2), dtype=np.float64)
    B = N * M
    kappa = gamma_cfg["kappa"]

    for t in range(T):
        sh_t = (sh0 + t * target_dt_h) % 24.0
        sls = crn_sl[:, :, t, :]
        tas = crn_ta[:, :, t, :]
        abs_a = hd[:, :, None] + tas
        cx = x[:, :, None] + sls * np.cos(abs_a)
        cy = y[:, :, None] + sls * np.sin(abs_a)

        if model_name == "F0_Isotropic_Null":
            logits = np.zeros((B, K), dtype=np.float64)
        elif model_name in ("F1_Static_iSSF", "F2_Dynamic_Smooth_iSSF"):
            env = grid.sample_point(cx.reshape(B, K), cy.reshape(B, K))
            ls = np.log1p(sls.reshape(B, K) / sl_scale)
            ln = sls.reshape(B, K) / sl_scale
            ct = np.cos(tas.reshape(B, K))
            parts = [ls[..., None], ln[..., None], ct[..., None], env]
            if model_name == "F2_Dynamic_Smooth_iSSF":
                sh_b = np.repeat(sh_t, M, axis=1).reshape(B, 1)
                s1, c1 = np.sin(2 * np.pi * sh_b / 24.0), np.cos(2 * np.pi * sh_b / 24.0)
                s2, c2 = np.sin(4 * np.pi * sh_b / 24.0), np.cos(4 * np.pi * sh_b / 24.0)
                wt = wx_rep[:, 0:1]
                wp = wx_rep[:, 4:5]
                inter = np.stack([
                    ls * s1, ls * c1, ls * s2, ls * c2, ct * s1, ct * c1,
                    ls * wt, ls * wp, env[:, :, 0] * wt, env[:, :, 3] * wp, ls ** 2,
                ], axis=-1)
                parts.extend([env ** 2, inter])
            X_t = np.concatenate(parts, axis=-1)
            logits = np.tensordot(X_t, model_obj, axes=([2], [0]))
        else:
            patches = torch.from_numpy(grid.patch_indices(cx.reshape(B, K), cy.reshape(B, K))).to(device)
            kin = torch.from_numpy(np.stack([
                np.log1p(sls.reshape(B, K) / sl_scale),
                sls.reshape(B, K) / sl_scale,
                np.cos(tas.reshape(B, K)),
                np.sin(tas.reshape(B, K)),
            ], axis=-1).astype(np.float32)).to(device)
            sh_b = np.repeat(sh_t, M, axis=1).reshape(B).astype(np.float32)
            diel = torch.from_numpy(np.stack([
                np.sin(2 * np.pi * sh_b / 24.0), np.cos(2 * np.pi * sh_b / 24.0),
                np.sin(4 * np.pi * sh_b / 24.0), np.cos(4 * np.pi * sh_b / 24.0),
            ], axis=-1)).to(device)
            model_obj.eval()
            with torch.no_grad():
                if model_name in ("F3_DeepSSF_WX0", "F3_DeepSSF_WX1"):
                    lg = model_obj(patches, kin, diel, wx_gpu)
                else:
                    raw_b = kappa * np.cos(tas.reshape(B, K))
                    b_lp = np.zeros_like(raw_b, dtype=np.float32)
                    for r in range(N_RINGS):
                        s0, s1_i = r * N_ANGLES, (r + 1) * N_ANGLES
                        rb = raw_b[:, s0:s1_i]
                        rb = rb - rb.max(axis=1, keepdims=True)
                        b_lp[:, s0:s1_i] = (rb - np.log(np.exp(rb).sum(axis=1, keepdims=True))) - math.log(N_RINGS)
                    blp_t = torch.from_numpy(b_lp).to(device)
                    ring_exp = ring_t.unsqueeze(0).expand(B, -1)
                    lg = model_obj(patches, kin, diel, wx_gpu, hist_gpu, base_logp=blp_t, cand_ring=ring_exp)
                logits = lg.float().cpu().numpy()

        lg_s = logits - logits.max(axis=1, keepdims=True)
        pr = np.exp(lg_s)
        pr = pr / np.maximum(pr.sum(axis=1, keepdims=True), 1e-12)
        cdf = np.cumsum(pr, axis=1)
        u = crn_u[:, :, t].reshape(B, 1)
        chosen = np.argmax(cdf >= u, axis=1)
        ar = np.arange(B)
        nx_v = cx.reshape(B, K)[ar, chosen].reshape(N, M)
        ny_v = cy.reshape(B, K)[ar, chosen].reshape(N, M)
        chosen_sl = sls.reshape(B, K)[ar, chosen]
        chosen_ta = tas.reshape(B, K)[ar, chosen]
        hd = np.arctan2(ny_v - y, nx_v - x)
        x, y = nx_v, ny_v
        paths[:, :, t, 0] = x
        paths[:, :, t, 1] = y

        if model_name in ("F5a_MoveFormer_Seq_SSF", "F6_AGT_WX_RadialSafe_v2"):
            sh_b = np.repeat(sh_t, M, axis=1).reshape(B).astype(np.float32)
            new_tok = torch.from_numpy(np.stack([
                np.log1p(chosen_sl / sl_scale), np.cos(chosen_ta), np.sin(chosen_ta),
                np.sin(2 * np.pi * sh_b / 24.0), np.cos(2 * np.pi * sh_b / 24.0), np.ones(B, dtype=np.float32),
            ], axis=-1).astype(np.float32)).to(device)
            hist_gpu = torch.cat([hist_gpu[:, 1:, :], new_tok.unsqueeze(1)], dim=1)

    return paths


def rollout_langevin(l_cfg, test_origins, grid, target_dt_h, n_draws, T, rng):
    N = len(test_origins)
    beta, c_grad, sigma, eps_m = l_cfg["beta"], l_cfg["c_grad"], l_cfg["sigma"], l_cfg["eps_m"]
    x = np.repeat(np.array([s["x0"] for s in test_origins])[:, None], n_draws, axis=1)
    y = np.repeat(np.array([s["y0"] for s in test_origins])[:, None], n_draws, axis=1)
    vx = np.repeat(np.array([s["sl0"] * math.cos(s["hd0"]) / max(s["dt1"], 0.1) for s in test_origins])[:, None], n_draws, axis=1)
    vy = np.repeat(np.array([s["sl0"] * math.sin(s["hd0"]) / max(s["dt1"], 0.1) for s in test_origins])[:, None], n_draws, axis=1)
    a = math.exp(-beta * target_dt_h)
    sd = math.sqrt(max((sigma ** 2) * (1.0 - math.exp(-2.0 * beta * target_dt_h)) / (2.0 * beta), 1.0))
    paths = np.zeros((N, n_draws, T, 2), dtype=np.float64)
    for t in range(T):
        g_xp = grid.sample_point(x + eps_m, y)
        g_xm = grid.sample_point(x - eps_m, y)
        g_yp = grid.sample_point(x, y + eps_m)
        g_ym = grid.sample_point(x, y - eps_m)
        gx = ((g_xp[..., 1] + g_xp[..., 2]) - (g_xm[..., 1] + g_xm[..., 2])) / (2.0 * eps_m)
        gy = ((g_yp[..., 1] + g_yp[..., 2]) - (g_ym[..., 1] + g_ym[..., 2])) / (2.0 * eps_m)
        vx = a * vx + (1.0 - a) * c_grad * gx + sd * rng.standard_normal((N, n_draws))
        vy = a * vy + (1.0 - a) * c_grad * gy + sd * rng.standard_normal((N, n_draws))
        spd = np.hypot(vx, vy)
        cap = np.minimum(1.0, 15000.0 / np.maximum(spd, 1e-6))
        vx *= cap
        vy *= cap
        x = x + vx * target_dt_h
        y = y + vy * target_dt_h
        paths[:, :, t, 0] = x
        paths[:, :, t, 1] = y
    return paths


def rollout_trajdiff(td_model, test_origins, grid, wx_mean, wx_std, sl_scale, n_draws, T, device):
    N = len(test_origins)
    cond = torch.from_numpy(build_trajdiff_cond(test_origins, grid, wx_mean, wx_std, sl_scale)).to(device)
    dxy_rot = td_model.sample(cond, n_draws=n_draws, n_steps=16).cpu().numpy() * sl_scale
    paths = np.zeros((N, n_draws, T, 2), dtype=np.float64)
    for i, s in enumerate(test_origins):
        ch, sh_a = math.cos(s["hd0"]), math.sin(s["hd0"])
        dx = dxy_rot[i, :, :T, 0] * ch - dxy_rot[i, :, :T, 1] * sh_a
        dy = dxy_rot[i, :, :T, 0] * sh_a + dxy_rot[i, :, :T, 1] * ch
        paths[i, :, :, 0] = s["x0"] + np.cumsum(dx, axis=1)
        paths[i, :, :, 1] = s["y0"] + np.cumsum(dy, axis=1)
    return paths


def evaluate_rollout_metrics(paths, test_origins, grid, target_dt_h):
    N, M, T, _ = paths.shape
    idx24 = min(T - 1, int(round(24.0 / target_dt_h)) - 1)
    idx72 = T - 1

    obs_d24, sim_d24 = [], []
    obs_pts_all, sim_pts_all = [], []
    brier_out_list, pred_out_list, obs_out_list = [], [], []
    by_animal = {}

    es24_extreme, es72_extreme, es72_normal = [], [], []
    es168_list = []
    # Extreme causal weather threshold (top 20% temp OR top 20% 24h lagged rain across test origins)
    wx_t_arr = np.array([s["wx"][0] for s in test_origins], dtype=np.float64)
    wx_p_arr = np.array([s["wx"][4] for s in test_origins], dtype=np.float64)
    thr_t = float(np.quantile(wx_t_arr, 0.80)) if len(wx_t_arr) > 4 else 1e9
    thr_p = float(np.quantile(wx_p_arr, 0.80)) if len(wx_p_arr) > 4 else 1e9

    for i, s in enumerate(test_origins):
        aid = s["animal_id"]
        o24 = np.array(s["obs_future"]["xy24"], dtype=np.float64)
        o72 = np.array(s["obs_future"]["xy72"], dtype=np.float64)
        p24 = paths[i, :, idx24, :]
        p72 = paths[i, :, idx72, :]
        e24 = compute_unbiased_es(p24, o24)
        e72 = compute_unbiased_es(p72, o72)
        is_ext = (s["wx"][0] >= thr_t) or (s["wx"][4] > 0.5 and s["wx"][4] >= thr_p)
        if is_ext:
            es24_extreme.append(e24)
            es72_extreme.append(e72)
        else:
            es72_normal.append(e72)
        obs_d24.append(float(np.hypot(o24[0] - s["x0"], o24[1] - s["y0"])))
        sim_d24.extend(np.hypot(p24[:, 0] - s["x0"], p24[:, 1] - s["y0"]).tolist())

        obs_out = float(not grid.is_inside_core(o72[0], o72[1]))
        pred_out = float(np.mean(~grid.is_inside_core(p72[:, 0], p72[:, 1])))
        obs_out_list.append(obs_out)
        pred_out_list.append(pred_out)
        brier_out_list.append((pred_out - obs_out) ** 2)

        obs_traj = s["obs_future"]["obs_xy_72"]
        vis = ~np.isnan(obs_traj[:, 0])
        if vis.sum() > 0:
            obs_pts_all.append(obs_traj[vis])
            sim_pts_all.append(paths[i, :, vis, :].reshape(-1, 2))

        by_animal.setdefault(aid, {"es24": [], "es72": []})
        by_animal[aid]["es24"].append(e24)
        by_animal[aid]["es72"].append(e72)

    obs_pts = np.vstack(obs_pts_all) if obs_pts_all else np.zeros((0, 2))
    sim_pts = np.vstack(sim_pts_all) if sim_pts_all else np.zeros((0, 2))
    ud = compute_ud_metrics(sim_pts, obs_pts, res_m=max(1000.0, grid.res * 4.0))

    a_es24 = float(np.mean([np.mean(v["es24"]) for v in by_animal.values()]))
    a_es72 = float(np.mean([np.mean(v["es72"]) for v in by_animal.values()]))
    surv24 = float(np.mean(np.all(np.isfinite(paths[:, :, idx24, :]), axis=-1)))
    surv72 = float(np.mean(np.all(np.isfinite(paths[:, :, idx72, :]), axis=-1)))
    w1_disp24 = float(stats.wasserstein_distance(obs_d24, sim_d24))
    radial_ratio24 = float(np.median(sim_d24) / max(np.median(obs_d24), 1.0))
    # 72h displacement W1 & radial ratio
    obs_d72 = [float(np.hypot(s["obs_future"]["xy72"][0] - s["x0"], s["obs_future"]["xy72"][1] - s["y0"])) for s in test_origins]
    sim_d72 = np.hypot(paths[:, :, idx72, 0] - np.array([s["x0"] for s in test_origins])[:, None],
                       paths[:, :, idx72, 1] - np.array([s["y0"] for s in test_origins])[:, None]).ravel()
    w1_disp72 = float(stats.wasserstein_distance(obs_d72, sim_d72))
    radial_ratio72 = float(np.median(sim_d72) / max(np.median(obs_d72), 1.0))

    return {
        "es24_m": a_es24,
        "es72_m": a_es72,
        "es24_extreme_wx_m": float(np.mean(es24_extreme)) if es24_extreme else float("nan"),
        "es72_extreme_wx_m": float(np.mean(es72_extreme)) if es72_extreme else float("nan"),
        "es72_normal_wx_m": float(np.mean(es72_normal)) if es72_normal else float("nan"),
        "w1_disp24_m": w1_disp24,
        "w1_disp72_m": w1_disp72,
        "radial_ratio24": radial_ratio24,
        "radial_ratio72": radial_ratio72,
        "s24": surv24,
        "s72": surv72,
        "ud_bhatt": ud["ud_bhatt"],
        "ud_tv": ud["ud_tv"],
        "ud_w1_m": ud["ud_w1_m"],
        "outside_core_obs_rate": float(np.mean(obs_out_list)),
        "outside_core_pred_rate": float(np.mean(pred_out_list)),
        "outside_core_brier": float(np.mean(brier_out_list)),
        "per_animal": {k: {"es24": float(np.mean(v["es24"])), "es72": float(np.mean(v["es72"])), "n": len(v["es24"])}
                       for k, v in by_animal.items()},
    }


def evaluate_1step(logits, cand_ta, samples):
    lg = logits - logits.max(axis=1, keepdims=True)
    lse = np.log(np.sum(np.exp(lg), axis=1))
    nll_vec = -(lg[:, 0] - lse)
    probs = np.exp(lg - lse[:, None])
    e_cos = np.sum(probs * np.cos(cand_ta), axis=1)
    e_sin = np.sum(probs * np.sin(cand_ta), axis=1)
    o_cos = np.cos(cand_ta[:, 0])
    o_sin = np.sin(cand_ta[:, 0])
    ang_err = float(np.mean(np.hypot(e_cos - o_cos, e_sin - o_sin)))
    by_a = {}
    for i, s in enumerate(samples):
        by_a.setdefault(s["animal_id"], []).append(float(nll_vec[i]))
    a_nll = float(np.mean([np.mean(v) for v in by_a.values()]))
    return {"nll_1step": a_nll, "ang_resultant_err": ang_err,
            "per_animal_nll": {k: float(np.mean(v)) for k, v in by_a.items()}}


def run_park_experiment(park_id, park_meta, mode="smoke", regime_mode=None, run_seed=SEED):
    t0 = time.time()
    set_seed(run_seed)
    device = torch.device("cpu")
    df = pd.read_parquet(park_meta["parquet"])
    target_dt_h = float(park_meta["target_dt_h"])
    records = extract_sequences_and_steps(df, target_dt_h)
    tr_rec, va_rec, te_rec, split_kind = split_animals(records, regime_mode=regime_mode)

    max_tr = 3500 if mode == "smoke" else 18000
    max_va = 800 if mode == "smoke" else 3500
    max_te_1s = 800 if mode == "smoke" else 3500
    max_te_roll = 48 if mode == "smoke" else 140
    n_draws = 30 if mode == "smoke" else 50
    nn_epochs = 8 if mode == "smoke" else 24
    td_epochs = 15 if mode == "smoke" else 40

    tr_filter = "pre_fence_removal" if regime_mode == "fence_pre_to_post" else None
    te_filter = "post_fence_removal" if regime_mode == "fence_pre_to_post" else None

    if regime_mode == "fence_pre_to_post":
        # Strict chronological split inside pre_fence_removal with 72h embargo (zero train/val/test overlap)
        pre_ts = np.concatenate([r["ts"][r["regime"] == "pre_fence_removal"] for r in tr_rec])
        pre_ts_sorted = pd.to_datetime(np.sort(pre_ts), utc=True)
        val_split_ts = pre_ts_sorted[int(0.80 * len(pre_ts_sorted))]
        tr_ts_max = val_split_ts - pd.Timedelta(hours=72)
        va_ts_min = val_split_ts
        tr_samps = build_samples(tr_rec, target_dt_h, max_samples=max_tr, regime_filter=tr_filter, ts_max=tr_ts_max)
        va_samps = build_samples(va_rec, target_dt_h, max_samples=max_va, regime_filter=tr_filter, ts_min=va_ts_min)
        te_1s = build_samples(te_rec, target_dt_h, max_samples=max_te_1s, regime_filter=te_filter)
        te_roll = build_samples(te_rec, target_dt_h, max_samples=max_te_roll, regime_filter=te_filter, require_horizon_h=72.0)
    else:
        tr_ts_max = None
        tr_samps = build_samples(tr_rec, target_dt_h, max_samples=max_tr, regime_filter=tr_filter)
        va_samps = build_samples(va_rec, target_dt_h, max_samples=max_va, regime_filter=tr_filter)
        te_1s = build_samples(te_rec, target_dt_h, max_samples=max_te_1s, regime_filter=te_filter)
        te_roll = build_samples(te_rec, target_dt_h, max_samples=max_te_roll, regime_filter=te_filter, require_horizon_h=72.0)

    if len(tr_samps) < 100 or len(te_1s) < 30 or len(te_roll) < 12:
        return {"park_id": park_id, "regime_mode": regime_mode, "skipped": True,
                "counts": {"tr": len(tr_samps), "va": len(va_samps), "te_1s": len(te_1s), "te_roll": len(te_roll)}}

    tr_x = np.array([s["x0"] for s in tr_samps])
    tr_y = np.array([s["y0"] for s in tr_samps])
    grid = TrainingLandscapeGrid(tr_x, tr_y)
    gamma_cfg = fit_gamma_kernel(tr_samps)
    wx_tr = np.stack([s["wx"] for s in tr_samps], axis=0)
    wx_mean = wx_tr.mean(axis=0, keepdims=True)
    wx_std = np.maximum(wx_tr.std(axis=0, keepdims=True), 1e-4)

    rng = np.random.default_rng(run_seed + zlib.crc32(park_id.encode("utf-8")) % 10000)
    tr_cand = make_matched_candidates(tr_samps, gamma_cfg, rng)
    va_cand = make_matched_candidates(va_samps, gamma_cfg, rng)
    te_cand = make_matched_candidates(te_1s, gamma_cfg, rng)

    T_steps = int(round(72.0 / target_dt_h))
    N_ro = len(te_roll)
    q_edges = np.linspace(0.0, 1.0, N_RINGS + 1)
    crn_sl = np.zeros((N_ro, n_draws, T_steps, K_CAND), dtype=np.float64)
    crn_ta = np.zeros((N_ro, n_draws, T_steps, K_CAND), dtype=np.float64)
    for r in range(N_RINGS):
        u_r = rng.uniform(q_edges[r] + 1e-4, q_edges[r + 1] - 1e-4, size=(N_ro, n_draws, T_steps, N_ANGLES))
        sl_r = np.clip(stats.gamma.ppf(u_r, a=gamma_cfg["shape"], scale=gamma_cfg["scale"]), 1.0, gamma_cfg["sl_max"] * 1.25)
        shift = rng.uniform(-np.pi, np.pi, size=(N_ro, n_draws, T_steps, 1))
        base_a = np.linspace(-np.pi, np.pi, N_ANGLES, endpoint=False)[None, None, None, :]
        ta_r = wrap_angle(base_a + shift + rng.uniform(-np.pi / (2 * N_ANGLES), np.pi / (2 * N_ANGLES), size=(N_ro, n_draws, T_steps, N_ANGLES)))
        crn_sl[:, :, :, r * N_ANGLES:(r + 1) * N_ANGLES] = sl_r
        crn_ta[:, :, :, r * N_ANGLES:(r + 1) * N_ANGLES] = ta_r
    crn_u = rng.uniform(0.0, 1.0, size=(N_ro, n_draws, T_steps))

    results = {}
    print(f"[{run_seed}] samples and rollout random draws ready", flush=True)

    # Phase A (CPU)
    lg0 = np.zeros((len(te_1s), K_CAND))
    m0_1s = evaluate_1step(lg0, te_cand["cand_ta"], te_1s)
    p0 = rollout_step_model("F0_Isotropic_Null", None, te_roll, grid, gamma_cfg, wx_mean, wx_std, target_dt_h, n_draws, crn_sl, crn_ta, crn_u, device)
    m0_ro = evaluate_rollout_metrics(p0, te_roll, grid, target_dt_h)
    results["F0_Isotropic_Null"] = {**m0_1s, **m0_ro, "family": "F0_Null", "compute": "CPU"}

    X1_tr = extract_tabular_features(tr_samps, tr_cand, grid, wx_mean, wx_std, gamma_cfg["sl_scale"], mode="static")
    X1_te = extract_tabular_features(te_1s, te_cand, grid, wx_mean, wx_std, gamma_cfg["sl_scale"], mode="static")
    w1 = fit_cond_logit(X1_tr, l2=1e-2)
    lg1 = np.tensordot(X1_te, w1, axes=([2], [0]))
    m1_1s = evaluate_1step(lg1, te_cand["cand_ta"], te_1s)
    p1 = rollout_step_model("F1_Static_iSSF", w1, te_roll, grid, gamma_cfg, wx_mean, wx_std, target_dt_h, n_draws, crn_sl, crn_ta, crn_u, device)
    m1_ro = evaluate_rollout_metrics(p1, te_roll, grid, target_dt_h)
    results["F1_Static_iSSF"] = {**m1_1s, **m1_ro, "family": "F1_Static_iSSF", "compute": "CPU"}

    X2_tr = extract_tabular_features(tr_samps, tr_cand, grid, wx_mean, wx_std, gamma_cfg["sl_scale"], mode="dynamic_smooth")
    X2_te = extract_tabular_features(te_1s, te_cand, grid, wx_mean, wx_std, gamma_cfg["sl_scale"], mode="dynamic_smooth")
    w2 = fit_cond_logit(X2_tr, l2=5e-2)
    lg2 = np.tensordot(X2_te, w2, axes=([2], [0]))
    m2_1s = evaluate_1step(lg2, te_cand["cand_ta"], te_1s)
    p2 = rollout_step_model("F2_Dynamic_Smooth_iSSF", w2, te_roll, grid, gamma_cfg, wx_mean, wx_std, target_dt_h, n_draws, crn_sl, crn_ta, crn_u, device)
    m2_ro = evaluate_rollout_metrics(p2, te_roll, grid, target_dt_h)
    results["F2_Dynamic_Smooth_iSSF"] = {**m2_1s, **m2_ro, "family": "F2_Dynamic_Smooth_iSSF", "compute": "CPU"}

    l_cfg = fit_langevin_sde(tr_samps, grid)
    lg4 = score_langevin_candidates(te_1s, te_cand, grid, l_cfg)
    m4_1s = evaluate_1step(lg4, te_cand["cand_ta"], te_1s)
    p4 = rollout_langevin(l_cfg, te_roll, grid, target_dt_h, n_draws, T_steps, rng)
    m4_ro = evaluate_rollout_metrics(p4, te_roll, grid, target_dt_h)
    results["F4_Continuous_Langevin_SDE"] = {**m4_1s, **m4_ro, "family": "F4_Langevin_SDE", "compute": "CPU", "sde_params": l_cfg}

    del X1_tr, X1_te, X2_tr, X2_te
    # Local FP32 neural fits
    tr_pack = pack_neural_tensors(tr_samps, tr_cand, grid, wx_mean, wx_std, gamma_cfg["sl_scale"])
    va_pack = pack_neural_tensors(va_samps, va_cand, grid, wx_mean, wx_std, gamma_cfg["sl_scale"])
    te_pack = pack_neural_tensors(te_1s, te_cand, grid, wx_mean, wx_std, gamma_cfg["sl_scale"])
    te_t = {k: torch.from_numpy(v).to(device) for k, v in te_pack.items()}

    neural_specs = [
        ("F3_DeepSSF_WX0", "F3_DeepSSF", lambda: DeepSSFNet(use_weather=False), False),
        ("F3_DeepSSF_WX1", "F3_DeepSSF", lambda: DeepSSFNet(use_weather=True), False),
        ("F5a_MoveFormer_Seq_SSF", "F5_Generative_Seq", lambda: AGTMoveFormerNet(radial_safe_v2=False), True),
        ("F6_AGT_WX_RadialSafe_v2", "F6_RadialSafe_v2", lambda: AGTMoveFormerNet(radial_safe_v2=True), True),
    ]
    for mname, fam, ctor, is_agt in neural_specs:
        set_seed(run_seed)
        net = ctor()
        net.patch_enc.grid = grid
        print(f"[{run_seed}] {mname}", flush=True)
        tr_info = train_neural_ssf(net, tr_pack, va_pack, device, epochs=nn_epochs, is_agt=is_agt)
        net.eval()
        health = {}
        with torch.no_grad():
            if is_agt:
                out = net(te_t["patches"], te_t["kin"], te_t["diel"], te_t["wx"], te_t["hist"],
                          base_logp=te_t["base_logp"], cand_ring=te_t["cand_ring"], return_health=True)
                lg_t, health = out
            else:
                lg_t = net(te_t["patches"], te_t["kin"], te_t["diel"], te_t["wx"])
            lg_np = lg_t.float().cpu().numpy()
        m_1s = evaluate_1step(lg_np, te_cand["cand_ta"], te_1s)
        p_m = rollout_step_model(mname, net, te_roll, grid, gamma_cfg, wx_mean, wx_std, target_dt_h, n_draws, crn_sl, crn_ta, crn_u, device)
        m_ro = evaluate_rollout_metrics(p_m, te_roll, grid, target_dt_h)
        results[mname] = {**m_1s, **m_ro, "train_info": tr_info, "residual_health": health, "family": fam, "compute": "CPU"}

    set_seed(run_seed)
    td_net, h_steps, td_info = train_trajdiff(tr_rec, grid, target_dt_h, wx_mean, wx_std, gamma_cfg["sl_scale"], device, epochs=td_epochs, regime_filter=tr_filter, ts_max=tr_ts_max)
    if td_net is not None:
        p_td = rollout_trajdiff(td_net, te_roll, grid, wx_mean, wx_std, gamma_cfg["sl_scale"], n_draws, T_steps, device)
        m_td_ro = evaluate_rollout_metrics(p_td, te_roll, grid, target_dt_h)
        results["F5b_TrajDiff_MultiStep"] = {
            "nll_1step": None, "ang_resultant_err": None, **m_td_ro,
            "train_info": td_info, "family": "F5_Generative_Diff", "compute": "CPU",
        }

    assert td_info["trained"]
    tr_lo, tr_hi = audit_window(tr_samps, tr_rec, tr_filter, upper=tr_ts_max)
    va_lo, va_hi = audit_window(va_samps, va_rec, tr_filter, lower=va_ts_min)
    te_lo, te_hi = audit_window(te_1s + te_roll, te_rec, te_filter)
    td_lo, td_hi = (pd.Timestamp(td_info[k]) for k in ("min_hist_ts_utc", "max_target_ts_utc"))
    tr_lo, tr_hi = min(tr_lo, td_lo), max(tr_hi, td_hi)
    embargo = (va_lo - tr_hi) / pd.Timedelta(hours=1)
    gap = (te_lo - va_hi) / pd.Timedelta(days=1)
    assert tr_hi <= tr_ts_max and va_lo >= va_ts_min and embargo >= 72 and gap >= 117
    audit = dict(train_min_hist_ts_utc=str(tr_lo), train_max_target_ts_utc=str(tr_hi),
                 val_min_hist_ts_utc=str(va_lo), val_max_target_ts_utc=str(va_hi),
                 test_min_hist_ts_utc=str(te_lo), test_max_target_ts_utc=str(te_hi),
                 trajdiff_min_hist_ts_utc=str(td_lo), trajdiff_max_target_ts_utc=str(td_hi),
                 train_cutoff_utc=str(tr_ts_max), validation_split_utc=str(va_ts_min),
                 train_to_val_embargo_hours=embargo, val_to_test_gap_days=gap,
                 zero_boundary_violations=True)
    nll_models = [k for k, v in results.items() if v.get("nll_1step") is not None]
    nll_vals = np.array([results[k]["nll_1step"] for k in nll_models])
    es24_vals = np.array([results[k]["es24_m"] for k in nll_models])
    es72_vals = np.array([results[k]["es72_m"] for k in nll_models])
    w1_vals = np.array([results[k]["w1_disp24_m"] for k in nll_models])
    tau_24, p_24 = stats.kendalltau(nll_vals, es24_vals)
    tau_72, p_72 = stats.kendalltau(nll_vals, es72_vals)
    tau_w1, p_w1 = stats.kendalltau(nll_vals, w1_vals)

    common_animals = sorted(set.intersection(*[set(results[k]["per_animal"].keys()) & set(results[k]["per_animal_nll"].keys()) for k in nll_models]))
    boot_tau72 = []
    if len(common_animals) >= 2:
        brng = np.random.default_rng(SEED)
        for _ in range(1000):
            draw_a = brng.choice(common_animals, size=len(common_animals), replace=True)
            bn = [np.mean([results[k]["per_animal_nll"][a] for a in draw_a]) for k in nll_models]
            be = [np.mean([results[k]["per_animal"][a]["es72"] for a in draw_a]) for k in nll_models]
            t_b, _ = stats.kendalltau(bn, be)
            if np.isfinite(t_b):
                boot_tau72.append(float(t_b))
    ci_tau72 = [float(np.quantile(boot_tau72, 0.025)), float(np.quantile(boot_tau72, 0.975))] if boot_tau72 else [None, None]

    best_1step = min(nll_models, key=lambda k: results[k]["nll_1step"])
    best_24h = min(results.keys(), key=lambda k: results[k]["es24_m"])
    best_72h = min(results.keys(), key=lambda k: results[k]["es72_m"])

    tag = f"{park_id}__{regime_mode}" if regime_mode else park_id
    out_obj = {
        "park_id": park_id,
        "tag": tag,
        "mode": mode,
        "run_seed": int(run_seed),
        "split_kind": split_kind,
        "source_doi": park_meta.get("source_doi"),
        "target_dt_h": target_dt_h,
        "device": str(device),
        "gpu_name": "CPU",
        "candidate_rng_seed": int(run_seed + zlib.crc32(park_id.encode("utf-8")) % 10000),
        "cpu_threads": torch.get_num_threads(),
        "elapsed_s": round(time.time() - t0, 2),
        "counts": {
            "train_animals": len(tr_rec), "val_animals": len(va_rec), "test_animals": len(te_rec),
            "train_steps": len(tr_samps), "val_steps": len(va_samps),
            "test_1step": len(te_1s), "test_rollout_origins": len(te_roll),
            "rollout_draws": n_draws, "rollout_steps": T_steps,
        },
        "boundary_audit": audit,
        "rankings": {
            "models_with_1step": nll_models,
            "best_1step_nll": best_1step,
            "best_24h_es": best_24h,
            "best_72h_es": best_72h,
            "kendall_tau_1step_vs_es24": float(tau_24), "p_1step_vs_es24": float(p_24),
            "kendall_tau_1step_vs_es72": float(tau_72), "p_1step_vs_es72": float(p_72),
            "kendall_tau_1step_vs_es72_ci95": ci_tau72,
            "kendall_tau_1step_vs_w1_24": float(tau_w1), "p_1step_vs_w1_24": float(p_w1),
            "wx1_minus_wx0_nll": float(results["F3_DeepSSF_WX1"]["nll_1step"] - results["F3_DeepSSF_WX0"]["nll_1step"]),
            "radialsafe_minus_moveformer_es72": float(results["F6_AGT_WX_RadialSafe_v2"]["es72_m"] - results["F5a_MoveFormer_Seq_SSF"]["es72_m"]),
        },
        "models": results,
    }
    out_path = OUT_DIR / f"{mode}__{tag}__hardened__s{run_seed}.json"
    temp = out_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(out_obj, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(out_path)
    print(f"[DONE] {tag} s={run_seed} ({mode}) in {out_obj['elapsed_s']}s | best1s={best_1step} best24={best_24h} best72={best_72h} | tau72={tau_72:.3f} | WX1-WX0={out_obj['rankings']['wx1_minus_wx0_nll']:+.4f} | RSv2-MF_es72={out_obj['rankings']['radialsafe_minus_moveformer_es72']:+.1f}m | RSv2_health={results['F6_AGT_WX_RadialSafe_v2']['residual_health']}", flush=True)
    return out_obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--split-kind", choices=["fence_pre_to_post"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[SEED])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    pid = "ZA_FENCE_ELEPHANT"
    meta = json.loads(REGISTRY.read_text(encoding="utf-8"))["parks"][pid]
    meta["parquet"] = DATA_DIR / (pid + ".parquet")
    for seed in args.seeds:
        out = run_park_experiment(pid, meta, args.mode, args.split_kind, seed)
        assert "boundary_audit" in out


if __name__ == "__main__":
    main()
