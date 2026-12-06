"""Render the manuscript panels from the frozen summary and tables."""

import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "figure_candidates"
SI = ROOT / "figures"
DATA = ROOT / "data"
# Keep even first-run font discovery inside the output workspace.
_cache = TemporaryDirectory(prefix=".render-", dir=ROOT / "scripts")
os.environ["MPLCONFIGDIR"] = _cache.name

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Rectangle
import numpy as np
import pandas as pd
from PIL import Image

MM = 72 / 25.4
WIDTH = 159.2 * MM
INK, MUTED, GRID, BAND = "#222222", "#505B62", "#E5E7EB", "#F4F5F7"
WHITE = "#FFFFFF"
PALETTES = {
    "A": ("#1F3A5F", "#B24A34", "#2B2B2B", "#556879", "#83909A"),
    "B": ("#1B6B63", "#C45A3B", "#3B6E9C", "#C78D20", "#7A8694"),
    "C": ("#0072B2", "#D55E00", "#009E73", "#56B4E9", "#666666"),
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False,
    "figure.facecolor": WHITE, "savefig.facecolor": WHITE, "savefig.bbox": None,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .75,
    "axes.edgecolor": INK, "lines.solid_capstyle": "round",
})


def table(prefix):
    path, = DATA.glob(prefix + "_*.csv")
    return pd.read_csv(path)


def number(v, precision=0):
    return f"{v:.{precision}f}".replace("-", "−")


def linear(x0, x1, lo, hi):
    return lambda v: x0 + (v - lo) * (x1 - x0) / (hi - lo)


class Page:
    """An exact-size print canvas. All placements and line widths are in points."""

    def __init__(self, height_mm, variant):
        self.h = height_mm * MM
        self.v = variant
        self.main, self.accent, self.blue, self.ochre, self.gray = PALETTES[variant]
        self.fig = plt.figure(figsize=(159.2 / 25.4, height_mm / 25.4))
        self.fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        self.ax = self.fig.add_subplot()
        self.ax.set(xlim=(0, WIDTH), ylim=(self.h, 0))
        self.ax.set_axis_off()

    def text(self, x, y, value, size=8.3, color=INK, bold=False, align="left", clear_grid=False):
        self.ax.text(x, y, str(value), ha=align, va="center", color=color,
                     weight="bold" if bold else "normal", fontsize=size, zorder=6,
                     bbox={"facecolor": WHITE, "edgecolor": "none", "pad": .35} if clear_grid else None)

    def header(self, x, letter, title):
        self.text(x, 13, letter, 12, bold=True)
        self.text(x + 15, 13, title, 10.3, bold=True)

    def line(self, x0, y0, x1, y1, color=MUTED, lw=.75, ls="-", alpha=1, z=2):
        self.ax.add_line(Line2D([x0, x1], [y0, y1], color=color, lw=lw, ls=ls,
                                alpha=alpha, zorder=z))

    def rect(self, x, y, w, h, color, alpha=1, z=0):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=color,
                                    edgecolor="none", alpha=alpha, zorder=z))

    def dot(self, x, y, color, size=4, marker="o", open_=False, z=4, lw=.9):
        self.ax.plot(x, y, ls="none", marker=marker, ms=size, mew=lw, mec=color,
                     mfc=WHITE if open_ else color, zorder=z)

    def ruled_axis(self, left, right, y, lo, hi, ticks, *, grid_top=None, fmt=number):
        x = linear(left, right, lo, hi)
        self.line(left, y, right, y, INK)
        for tick in ticks:
            at = x(tick)
            if self.v == "B" and grid_top is not None:
                self.line(at, grid_top, at, y, GRID, .45, z=.6)
            self.line(at, y, at, y + 3, INK)
            self.text(at, y + 10, fmt(tick), 8.5, align="center")
        return x

    def zero(self, x, top, bottom):
        self.line(x, top, x, bottom, MUTED, .8, (0, (3, 2)), z=1)

    def interval(self, xlo, xmid, xhi, y, color, marker="o", size=4, open_=False):
        if self.v == "B":
            self.line(xlo, y, xhi, y, color, 4, alpha=.18, z=1.5)
        elif self.v == "A":
            for x in [xlo, xhi]:
                self.line(x, y-1.8, x, y+1.8, color, .7)
        self.line(xlo, y, xhi, y, color, 1.05)
        self.dot(xmid, y, color, size, marker, open_)

    def regime_bands(self, rows, groups, left=7, right=444, pad=7):
        if self.v == "C":
            for i, regime in enumerate(dict.fromkeys(groups)):
                ys = [y for y, group in zip(rows, groups) if group == regime]
                if i % 2 == 0:
                    self.rect(left, min(ys)-pad, right-left, max(ys)-min(ys)+2*pad, BAND)

    def save(self, path, title):
        self.fig.savefig(path.with_suffix(".pdf"), metadata={"Title": title,
                         "Creator": "Matplotlib", "CreationDate": None})
        with io.BytesIO() as buf:
            self.fig.savefig(buf, format="png", dpi=600, transparent=False)
            buf.seek(0)
            with Image.open(buf) as rgba:
                rgba.convert("RGB").save(path.with_suffix(".png"), dpi=(600, 600))
        plt.close(self.fig)


class Results:
    def __init__(self):
        self.s = json.loads((DATA / "canonical_master_summary.json").read_text(encoding="utf-8"))
        self.sites = table("table1").set_index("scenario")
        self.diag = pd.DataFrame(self.s["scenario_rank_diagnostics"]).set_index("scenario").loc[self.sites.index]
        leader = table("tableS1")
        self.models = list(leader.model.drop_duplicates())
        self.matrix = leader.pivot(index="scenario", columns="model",
                                   values="es72_pct_above_scenario_best").loc[self.sites.index, self.models]
        self.radial = table("table2").query("population == 'all8' and aggregation == 'scenario'").set_index("scenario")
        self.pairs = table("tableS2").set_index(["scenario", "left", "metric"])
        self.seeds = self.s["scope"]["seeds"]
        self.seed_cols = [f"delta_s{seed}" for seed in self.seeds]
        self.fence, = self.sites.index[self.sites.split_kind == "fence_pre_to_post"]
        self.f5, = [m for m in self.models if m.startswith("F5a_")]
        self.f6, = [m for m in self.models if m.startswith("F6_")]
        self.hec = table("table3")
        self.sensitivity = table("tableS3").query("arm == 'F6_minus_F5a' and aggregation == 'seed'")
        self.policy = table("tableS5").query("population == 'all8'").groupby("park", sort=False)[
            ["oracle", "compromise", "regret", "one_step", "random_available"]].mean().loc[self.sites.index]
        self.ruaha = table("tableS6").query("metric == 'ES_m'")
        self.routing = self.s["F1_F2A"]["all8"]
        np.testing.assert_allclose(self.policy.compromise.mean(), self.routing["compromise_mean_pct"])
        np.testing.assert_allclose(self.policy.regret.mean(), self.routing["lopo"]["joint_mean_pct"])


def fig1(d, v):
    p = Page(106, v)
    p.header(8, "a", "One-step rank agreement")
    p.header(206, "b", "Endpoint regret by model")
    p.text(8, 32, "One-step NLL vs 72 h energy score", color=MUTED)
    p.text(206, 32, "72 h ES above the scenario minimum (%)", color=MUTED)
    groups = d.sites.regime.tolist()
    headers, rows = [], []
    cursor = 59
    for group in dict.fromkeys(groups):
        headers.append((cursor, group))
        cursor += 16
        for _ in d.sites[d.sites.regime == group].index:
            rows.append(cursor)
            cursor += 17
        cursor += 3
    p.regime_bands(rows, groups, right=201)
    for y, regime in headers:
        p.text(8, y, regime, bold=True, color=p.main)
        if v != "A":
            p.line(207, y, 444, y, GRID, .45)
    x = p.ruled_axis(84, 156, rows[-1]+13, -.4, .8, [-.4, 0, .4, .8],
                     fmt=lambda t: number(t, 1) if t else "0")
    p.zero(x(0), rows[0]-6, rows[-1]+10)
    med = d.s["kendall_tau"]["all8"]["tau_es72"]["median"]
    p.line(x(med), rows[0]-6, x(med), rows[-1]+10, p.accent, .8, (0, (1.5, 1.8)), z=1)
    p.text(180, 48, "Rank", 8.5, align="center", bold=True)
    cmap = LinearSegmentedColormap.from_list("excess", [WHITE, p.main])
    norm = Normalize(0, np.nanmax(d.matrix.to_numpy()))
    x0, step = 205, 26.6
    for j, model in enumerate(d.models):
        label = model.split("_")[0] if "DeepSSF" not in model else model.rsplit("_", 1)[1]
        p.text(x0+(j+.5)*step, 48, label, 8.5, align="center", bold=True)
    for (sid, r), y in zip(d.diag.iterrows(), rows):
        p.text(8, y, r.label, 8.5)
        regime_colors = [p.main, p.blue, p.ochre if v == "B" else p.gray]
        color = p.main if v == "A" else regime_colors[list(dict.fromkeys(groups)).index(r.regime)]
        if v == "C":
            p.line(x(0), y+2, x(r.tau_es72_mean), y+2, p.gray, .5, alpha=.6)
        p.interval(x(r.tau_es72_min), x(r.tau_es72_mean), x(r.tau_es72_max), y, color,
                   "D" if v == "C" else "o", 4.2)
        p.text(180, y, f"#1→#{r.nll_winner_rank72}", 8.2, align="center")
        for j, model in enumerate(d.models):
            val = d.matrix.loc[sid, model]
            cx = x0+(j+.5)*step
            if pd.isna(val):
                p.text(cx, y, "—", 8.5, align="center", color=MUTED)
                continue
            shade = norm(val)
            p.rect(cx-step/2+.45, y-7.4, step-.9, 14.8, cmap(shade), z=.4)
            fg = WHITE if shade > .67 else INK
            winner = model == r.winner_es72
            if model == r.winner_nll:
                p.ax.add_patch(Ellipse((cx, y), 23.6, 13.8, facecolor="none",
                                       edgecolor=p.accent, linewidth=1.15, zorder=3))
            if winner:
                p.dot(cx-4.5, y, p.main, 6, "*")
            label = "0" if val == 0 else ("<0.1" if val < .1 else number(val, 1))
            p.text(cx+(3.5 if winner else 0), y, label, 8, color=fg, bold=winner, align="center")
    p.text(8, 267, "Kendall τ-b", 9.5)
    p.line(84, 267, 95, 267, p.accent, .8, (0, (1.5, 1.8)))
    p.text(99, 267, f"Median {number(med, 2)}", color=MUTED)
    p.dot(211, 265, p.main, 6.5, "*")
    p.text(218, 265, "72 h ES winner")
    p.dot(301, 265, p.accent, 7.3, open_=True, lw=1.15)
    p.text(309, 265, "One-step NLL winner")
    lose = d.s["one_step_paradox"]["all8"]["72"]
    lost, total = lose["runs"]
    p.text(8, 280, f"{lost}/{total} ({lose['runs_pct']:.1f}%) runs lose 72 h ES.", bold=True)
    p.text(206, 280, "WX0 / WX1 are F3 arms. F5b is TrajDiff.", color=MUTED)
    p.text(8, 293, f"Mean and min–max across {len(d.seeds)} seeds.", color=MUTED)
    p.text(206, 293, "Dash indicates unavailable rollout scores.", color=MUTED)
    return p


def fig2(d, v):
    p = Page(98, v)
    p.header(8, "a", "Endpoint and radial regret")
    p.header(240, "b", "RadialSafe ablation")
    p.text(8, 31, "72 h regret relative to each metric’s oracle", color=MUTED)
    p.text(240, 31, "F6 (RadialSafe_v2) − F5a at 72 h", color=MUTED)
    p.dot(11, 48, p.main, 4.2)
    p.text(17, 48, "F5a")
    p.dot(45, 48, p.accent, 4, "D")
    p.text(52, 48, "F6")
    p.text(74, 48, "Open ES    Filled radial W1")
    p.interval(241, 247, 253, 48, p.main, "D", 4.4)
    p.text(258, 48, "Mean ± SD")
    p.dot(325, 48, p.main, 2.9, open_=True, lw=.75)
    p.text(332, 48, "Individual seed")
    rows = np.linspace(68, 190, len(d.sites))
    p.regime_bands(rows, d.sites.regime, pad=7.8)
    xl = p.ruled_axis(91, 225, 202, -2, 102, [0, 25, 50, 75, 100], grid_top=59)
    xr = p.ruled_axis(250, 437, 202, -170, 340, [-150, 0, 150, 300], grid_top=59)
    p.zero(xr(0), 59, 201)
    for (sid, site), y in zip(d.sites.iterrows(), rows):
        p.text(8, y, site.label, 8.5, bold=sid == d.fence)
        for model, color, marker, dy in [(d.f5, p.main, "o", -3.1), (d.f6, p.accent, "D", 3.1)]:
            short = model.split("_")[0]
            es = xl(d.matrix.loc[sid, model])
            w1 = xl(d.radial.loc[sid, short+"_w1_regret_pct"])
            p.line(es, y+dy, w1, y+dy, color, 2.6 if v == "B" else .9,
                   alpha=.38 if v == "B" else .8)
            if v == "C":
                p.line(xl(0), y+dy, min(es, w1), y+dy, p.gray, .5, ls=":")
            p.dot(w1, y+dy, color, 4.4, marker)
            p.dot(es, y+dy, color, 3.3 if es == w1 else 4.4, marker, open_=True)
            if es == w1:
                p.dot(es, y+dy, color, 1.25, marker, z=5, lw=.5)
        pair = d.pairs.loc[(sid, d.f6, "es72_m")]
        m, sd = pair.delta_mean, pair.delta_sample_sd
        tone = p.accent if sid == d.fence else p.main
        p.interval(xr(m-sd), xr(m), xr(m+sd), y-2.2, tone, "D", 4.5)
        for value in pair[d.seed_cols]:
            p.dot(xr(value), y+3.5, tone, 2.9, open_=True, lw=.75)
        if sid == d.fence:
            signs = (pair[d.seed_cols] < 0).sum()
            p.text(347, y, f"{number(m,2)} m · {signs}/{len(d.seeds)} negative", 8, color=tone)
    p.text(152, 227, "Excess regret (%)", 9.7, align="center")
    p.text(343, 227, "Paired ΔES (m)", 9.7, align="center")
    w = d.s["W1_72_regret"]["all8"]
    g = d.radial.loc[d.sites.index[d.sites.label == "Gorongosa"][0]]
    p.text(8, 245, f"Mean W1 regret: {w['fixed_F5a_pct']:.2f}% (F5a), {w['fixed_F6_pct']:.2f}% (F6).")
    p.text(240, 245, f"Gorongosa W1: {g.F5a_w1_regret_pct:.1f}% → {g.F6_w1_regret_pct:.1f}%.")
    p.text(8, 260, f"F5a: {d.matrix[d.f5].mean():.2f}% at 72 h ES, {d.routing['compromise_mean_pct']:.2f}% joint.")
    health = d.s["radial_conservation"]
    mant, exp = f"{health['maximum_ring_error']:.2e}".split("e")
    zeros, total = health["exact_zero_saturation_runs"], d.s["scope"]["full_runs"]
    p.text(240, 260, f"Max mass err {mant}e{number(int(exp))}; 0% sat. in {zeros}/{total} runs", 8)
    return p


def fig3(d, v):
    p = Page(88, v)
    p.header(8, "a", "Discrimination under transfer")
    p.header(250, "b", "False alarms at Q90")
    p.text(8, 32, "Namibia human–elephant conflict", color=MUTED)
    p.text(250, 32, "Spatial / temporal rate at right", color=MUTED)
    for at, color, label, filled in [(8, p.main, "ROC-AUC", True), (92, p.blue, "PR-AUC", False)]:
        if v == "B":
            at += 37
        p.line(at+1, 50, at+16, 50, color, 1, "-" if filled else (0, (2, 1.5)))
        p.dot(at+8, 50, color, 4.5, open_=not filled)
        p.text(at+21, 50, label)
    p.dot(254, 50, p.accent, 4.6, "o")
    p.text(262, 50, "Temporal")
    p.dot(315, 50, p.accent, 4.4, "D")
    p.text(323, 50, "Spatial")
    p.text(440, 50, "Ratio", 8.5, align="right", bold=True)
    labels = {"GLM_Static_Habitat": "GLM Static", "GLM_Habitat_Plus_Climate": "GLM+Climate",
              "MLP_Habitat_Plus_Climate": "MLP+Climate", "HGB_Habitat_Plus_Climate": "HGB+Climate"}
    data = d.hec.set_index(["model", "split"])
    rows = np.linspace(77, 161, len(labels))
    if v == "C":
        for y in rows[::2]:
            p.rect(7, y-11, 437, 22, BAND)
    if v == "B":
        # A common vertical AUC scale lets each classifier occupy a separate
        # pair of x positions. Columns run from temporal to spatial holdout.
        auc_y = linear(173, 65, 0, 1)
        p.line(28, 65, 28, 173, INK)
        p.line(28, 173, 231, 173, INK)
        for tick in [0, .25, .5, .75, 1]:
            ytick = auc_y(tick)
            p.line(25, ytick, 28, ytick, INK)
            p.text(21, ytick, f"{tick:g}", 8.5, align="right")
            if tick > 0:
                p.line(29, ytick, 231, ytick, GRID, .45, z=.6)
    else:
        xl = p.ruled_axis(80, 232, 178, 0, 1, [0, .25, .50, .75, 1],
                          fmt=lambda val: f"{val:g}")
    xr = p.ruled_axis(252, 397, 178, 0, 100, [0, 25, 50, 75, 100], grid_top=65)
    for i, ((model, label), y) in enumerate(zip(labels.items(), rows)):
        future = data.loc[(model, "temporal_future_holdout")]
        spatial = data.loc[(model, "spatial_4block")]
        if v == "B":
            xc = 54 + i*50.5
            kind, detail = label.replace("+", " +").split()
            p.text(xc, 184, kind, 8.5, align="center")
            p.text(xc, 196, detail, 8.5, align="center")
            y += 4
            p.text(251, y-9.5, label, 8.5, clear_grid=True)
        else:
            p.text(8, y, label, 8.5)
        for field, dy, color, filled in [("auc_mean", -4, p.main, True), ("pr_auc_mean", 4, p.blue, False)]:
            if v == "B":
                start, end = xc-10, xc+10
                first_y, last_y = auc_y(future[field]), auc_y(spatial[field])
            else:
                start, end = xl(future[field]), xl(spatial[field])
                first_y = last_y = y+dy
            p.line(start, first_y, end, last_y, color, 1.1, "-" if filled else (0, (2, 1.5)))
            if v == "C":
                p.dot((start+end)/2, y+dy, color, 3.8, "<")
            p.dot(start, first_y, color, 4.8, "o", not filled)
            p.dot(end, last_y, color, 4.6, "D", not filled)
        first = xr(100*future.q90_false_alarm_rate)
        last = xr(100*spatial.q90_false_alarm_rate)
        if v == "B":
            p.line(first, y, last, y, p.accent, 3.7, alpha=.14)
        p.line(first, y, last, y, p.accent, 1.05)
        if v == "C":
            p.dot((first+last)/2, y, p.accent, 4.5, ">")
        p.dot(first, y, p.accent, 4.8)
        p.dot(last, y, p.accent, 4.6, "D")
        p.text(440, y, f"{spatial.spatial_over_temporal_q90:.2f}×", 8.5, align="right",
               bold=model.startswith("HGB"))
    if v == "B":
        p.text(8, 50, "AUC", 9.7)
    else:
        p.text(156, 205, "Area under the curve", 9.7, align="center")
    p.text(323, 205, "False-alarm rate (%)", 9.7, align="center")
    p.text(8, 224, f"{d.s['namibia']['n_occurrences']:,} recorded conflict events.", bold=True)
    p.text(8, 238, "Circles: temporal future holdout. Diamonds: spatial 4-block transfer.", color=MUTED)
    limits = d.hec.groupby("split").q90_false_alarm_rate.agg(["min", "max"])*100
    rng = lambda split: "–".join(f"{z:.1f}" for z in limits.loc[split])+"%"
    p.text(250, 224, f"{rng('temporal_future_holdout')} → {rng('spatial_4block')}", bold=True)
    return p


RU_MODELS = {
    "Equal_Weight_Mixture": "Equal-weight mix", "Horizon_Gated_EcoMoE": "Horizon gate",
    "E1_Static_iSSF": "E1  Static iSSF", "E2_Dynamic_Harmonic_iSSF": "E2  Diel iSSF",
    "E3_Continuous_Langevin_SDE": "E3  Langevin", "E4_Empirical_Ballistic_Memory": "E4  Ballistic",
    "State_And_Horizon_Gated_EcoMoE": "State + horizon",
}
STATE = "State_And_Horizon_Gated_EcoMoE"
EQUAL = "Equal_Weight_Mixture"


def swarm(p, values, x, y, tone, *, size=2.8, gap=3.3):
    """Pack tied or close scenario estimates across rows without changing x."""
    placed = []
    shifts = [0] + [sign*i*gap for i in range(1, len(values)+1) for sign in (-1, 1)]
    for value in sorted(values):
        at = x(value)
        dy = next(offset for offset in shifts if all(
            np.hypot(at-xx, offset-yy) >= gap-.001 for xx, yy in placed))
        placed.append((at, dy))
    center = (max(v for _, v in placed) + min(v for _, v in placed))/2
    for at, dy in placed:
        p.dot(at, y+dy-center, tone, size, open_=True, lw=.65)


def horizon_key(p, x, y, hours):
    for i, (h, color, mark) in enumerate(zip(hours, [p.main, p.accent], ["o", "D"])):
        at = x + i*43
        p.line(at, y, at+11, y, color, 1)
        p.dot(at+5.5, y, color, 4, mark, i == 1)
        p.text(at+15, y, f"{h} h")


def fig4(d, v):
    p = Page(96, v)
    p.header(8, "a", "Cross-scenario routing")
    p.header(225, "b", "Closed-loop pooling in Ruaha")
    p.text(8, 32, "Joint regret in NLL, ES24 and ES72", color=MUTED)
    p.text(225, 32, "State + horizon gate minus comparator", color=MUTED)
    p.dot(12, 50, p.gray, 3, open_=True)
    p.text(19, 50, "Scenario")
    p.dot(70, 50, p.main, 4.8, "D")
    p.text(77, 50, "Mean")
    p.text(208, 50, "Mean (%)", align="right", bold=True)
    forest = d.ruaha.query("estimate_type == 'paired_difference' and model == @STATE and h > 1")
    hours = sorted(forest.h.unique())
    horizon_key(p, 225, 50, hours)
    p.text(328, 50, "95% animal-bootstrap CI", color=MUTED)
    names = {"oracle": "Scenario oracle", "compromise": "Fixed F5a", "regret": "LOPO gate",
             "one_step": "One-step winner", "random_available": "Uniform random"}
    ys = np.linspace(74, 190, len(names))
    right_rows = np.linspace(74, 190, len(RU_MODELS)-1)
    if v == "C":
        for y in ys[::2]:
            p.rect(7, y-14, 205, 28, BAND)
        p.rect(222, 63, 222, right_rows[1]-right_rows[0]+22, BAND)
    xl = p.ruled_axis(84, 168, 207, -1, 28, [0, 10, 20], grid_top=60)
    xr = p.ruled_axis(301, 439, 207, -650, 400, [-600, -300, 0, 300], grid_top=60)
    p.zero(xr(0), 60, 205)
    for (key, label), y in zip(names.items(), ys):
        vals = d.policy[key].to_numpy()
        tone = p.accent if key == "regret" else p.main
        p.text(8, y, label, 8.5, bold=key == "regret")
        if v == "C":
            p.line(xl(0), y+11.5, xl(vals.mean()), y+11.5, tone, .8)
        swarm(p, vals, xl, y-3.5, p.gray, size=2.5, gap=3)
        p.dot(xl(vals.mean()), y+11.5, tone, 4.1, "D")
        p.text(207, y, number(vals.mean(), 2), 8.5, color=tone, bold=True, align="right")
    estimates = forest.set_index(["against", "h"])
    for (model, label), y in zip(RU_MODELS.items(), right_rows):
        p.text(225, y, label, 8.5, bold=model == EQUAL)
        for i, h in enumerate(hours):
            r = estimates.loc[(model, h)]
            p.interval(xr(r.lo), xr(r.delta), xr(r.hi), y+(-3.4, 3.4)[i],
                       (p.main, p.accent)[i], ("o", "D")[i], 4.2, i == 1)
    p.text(124, 232, "Joint regret (%)", 9.7, align="center")
    p.text(370, 232, "Paired ΔES (m)", 9.7, align="center")
    route = d.routing["lopo"]
    outcome = "/".join(f"{route[k+'_vs_compromise']}{l}" for k, l in
                      [("wins", "W"), ("ties", "T"), ("losses", "L")])
    p.text(8, 249, f"Zero-leakage LOPO vs F5a: {outcome}.", bold=True)
    p.text(8, 263, f"{len(d.sites)} evaluation scenarios across {d.s['scope']['regular_parks']} parks.", color=MUTED)
    r = estimates.iloc[0]
    p.text(225, 249, "Equal mixture: "+" / ".join(number(estimates.loc[(EQUAL,h)].delta,1)
           for h in hours)+" m.", bold=True)
    p.text(225, 263, f"{int(r.test_animals)} elephants · {int(r.test_origins)} origins × {int(r.draws)} draws.", color=MUTED)
    return p


def figs1(d):
    p = Page(92, "B")
    p.header(8, "a", "Fence hardening by seed")
    p.header(223, "b", "Weather ablation")
    p.text(8, 32, "Fence pre→post · zero-leakage rerun", color=MUTED)
    p.text(223, 32, "WX1 − WX0 · mean paired change by scenario", color=MUTED)
    for x, color, label, filled in [(10, p.gray, "Archived", False), (85, p.main, "Hardened", True)]:
        p.dot(x+2, 50, color, 4.6, open_=not filled)
        p.text(x+10, 50, label)
    xl = p.ruled_axis(58, 206, 202, -405, 110, [-400, -200, 0, 100], grid_top=67)
    p.zero(xl(0), 67, 200)
    fence = d.sensitivity.set_index(["field", "seed"])
    for field, label, top in [("es72_m", "Endpoint ES", 69), ("w1_disp72_m", "Radial W1", 139)]:
        p.text(8, top, label, bold=True)
        for index, seed in enumerate(d.seeds):
            y = top + 17 + 16*index
            p.text(8, y, seed, 8.5)
            r = fence.loc[(field, seed)]
            p.line(xl(r.archived), y, xl(r.hardened), y, p.main, 1)
            p.dot(xl(r.archived), y, p.gray, 4.5, open_=True)
            p.dot(xl(r.hardened), y, p.main, 4.5)
    p.text(126, 228, "F6 − F5a at 72 h (m)", 9.7, align="center")
    wx, = [model for model in d.models if model.endswith("WX1")]
    # The two coordinates share a scenario and seed set but retain their native units.
    x = p.ruled_axis(261, 437, 202, -.015, .07, [-.01, .01, .03, .05, .07],
                     grid_top=65, fmt=lambda t: number(t, 2))
    y = linear(202, 65, -135, 48)
    p.line(261, 65, 261, 202, INK)
    for t in [-100, -50, 0]:
        p.line(258, y(t), 261, y(t), INK)
        p.text(254, y(t), number(t), 8.5, align="right")
        p.line(261, y(t), 437, y(t), GRID, .45, z=.6)
    p.zero(x(0), 65, 202)
    p.line(261, y(0), 437, y(0), MUTED, .8, (0, (3, 2)), z=1)
    p.text(239, 51, "72 h ΔES (m)", 9.7)
    labels = {"Gorongosa": (263, 136), "South Africa": (263, 64),
              "Fence pre→post": (346, 86), "Alps": (405, 187),
              "California": (327, 152), "Serengeti": (265, 174),
              "Etosha": (332, 121), "Kruger": (304, 76)}
    for sid, r in d.sites.iterrows():
        xx = x(d.pairs.loc[(sid, wx, "nll_1step")].delta_mean)
        yy = y(d.pairs.loc[(sid, wx, "es72_m")].delta_mean)
        tx, ty = labels[r.label]
        anchor_x = np.clip(xx, tx+2, tx+len(r.label)*3.4)
        p.line(xx, yy, anchor_x, ty-(5 if ty>yy else -5), p.gray, .55)
        p.dot(xx, yy, p.main, 4.4)
        p.text(tx, ty, r.label, 8, clear_grid=True)
    p.text(348, 228, "One-step ΔNLL (nats)", 9.7, align="center")
    boundary_ok = all(b["zero_boundary_violations"] for b in d.s["fence_boundaries"].values())
    if not boundary_ok:
        raise ValueError("Fence boundary audit failed")
    n = d.s["dataset"]["regime_counts"]["transition"]
    p.text(8, 250, f"{n:,} transition fixes removed from the pre-fence group. Seed contrasts reflect the full rerun.", color=MUTED)
    return p


def figs2(d):
    p = Page(92, "B")
    p.header(8, "a", "Rank agreement by metric")
    p.header(221, "b", "Ruaha trajectory profiles")
    p.text(8, 32, "One-step NLL vs long-horizon scores", color=MUTED)
    p.text(221, 32, "Equal-animal endpoint energy scores", color=MUTED)
    p.dot(12, 51, p.gray, 3.5, open_=True)
    p.text(20, 51, "Scenario")
    p.interval(78, 85, 92, 51, p.main, "D", 4.2)
    p.text(98, 51, "Median and IQR")
    data = d.ruaha.query("estimate_type == 'marginal_score' and h > 1").set_index(["model", "h"])
    hours = sorted(data.index.unique("h"))
    horizon_key(p, 221, 51, hours)
    p.text(323, 51, "95% bootstrap CI", color=MUTED)
    metrics = {"tau_es24": "24 h ES", "tau_es72": "72 h ES", "tau_w1_24": "24 h W1", "tau_tv72": "72 h TV"}
    xl = p.ruled_axis(54, 205, 201, -.45, .8, [-.4, 0, .4, .8],
                      grid_top=65, fmt=lambda t: number(t,1) if t else "0")
    p.zero(xl(0), 65, 200)
    for (metric, label), y in zip(metrics.items(), np.linspace(78, 177, len(metrics))):
        p.text(8, y, label, 8.5)
        vals = d.diag[metric+"_mean"]
        swarm(p, vals, xl, y-3, p.gray, size=3.7, gap=4.2)
        q = d.s["kendall_tau"]["all8"][metric]
        p.interval(xl(q["q1"]), xl(q["median"]), xl(q["q3"]), y+7, p.main, "D", 4.8)
    xr = p.ruled_axis(302, 437, 201, 0, 11, [0, 3, 6, 9], grid_top=65)
    models = sorted(m for m in RU_MODELS if m.startswith("E") and m != EQUAL)
    models += [EQUAL, "Horizon_Gated_EcoMoE", STATE]
    ys = np.linspace(75, 186, len(models))
    p.line(221, (ys[3]+ys[4])/2, 438, (ys[3]+ys[4])/2, GRID, .45)
    for model, y in zip(models, ys):
        p.text(221, y, RU_MODELS[model], 8.5)
        for i, h in enumerate(hours):
            r = data.loc[(model, h)]
            p.interval(xr(r.lo/1000), xr(r["mean"]/1000), xr(r.hi/1000), y+(-3.1, 3.1)[i],
                       (p.main, p.accent)[i], ("o", "D")[i], 4, i == 1)
    p.text(131, 227, "Kendall τ-b", 9.7, align="center")
    p.text(367, 227, "Energy score (km)", 9.7, align="center")
    p.text(8, 249, f"Each dot averages {len(d.seeds)} seed-level correlations.", color=MUTED)
    p.text(221, 249, f"Shared bootstrap unit: held-out elephant (n = {int(data.iloc[0].test_animals)}).", 8, color=MUTED)
    return p


MAIN = [
    (fig1, "One-step selection and long-horizon movement forecasting"),
    (fig2, "Endpoint and radial displacement regret at 72 h"),
    (fig3, "Spatial transfer of human–elephant conflict predictions in Namibia"),
    (fig4, "Cross-scenario routing and closed-loop trajectory pooling"),
]
SUPPLEMENT = [
    (figs1, "FigS1_Fence_Hardening_and_Weather_Ablation"),
    (figs2, "FigS2_Horizon_Correlations_and_Ruaha_Profiles"),
]


def main():
    d = Results()
    for n, (render, title) in enumerate(MAIN, start=1):
        for variant in PALETTES:
            path = CANDIDATES / f"Fig{n}_variant_{variant}"
            render(d, variant).save(path, title)
            print(path.name, flush=True)
    for render, name in SUPPLEMENT:
        render(d).save(SI / name, name.replace("_", " "))
        print(name, flush=True)


if __name__ == "__main__":
    main()
