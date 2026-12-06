"""Compile the 21 archived holdouts and three hardened fence transfers on local CPU."""
from pathlib import Path
import importlib.util
from importlib.metadata import version
import json
import sys

sys.dont_write_bytecode = True  # The frozen analysis modules are read-only.
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
RERUN = HERE.parent / "fence_hardened_rerun"
BENCH = BASE / "09_multiscale_benchmark_execution"
RAW = BENCH / "raw_outputs"
FUNNEL = BASE / "10_interpretable_multimodal_moe_funnel"
SEEDS = [20261206, 20261207, 20261208]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


b = module("frozen_benchmark", BENCH / "analyze_and_compile_09.py")
f = module("frozen_router", FUNNEL / "funnel_f1_f2_feasibility.py")
FENCE = b.FENCE
OUTPUTS = [
    "table1_scenarios_and_onestep_paradox", "table2_radial_conservation_and_w1_regret",
    "table3_namibia_hec_spatial_collapse", "tableS1_full_leaderboard_8scenarios_9models",
    "tableS2_pairwise_ablations_radialsafe_and_weather", "tableS3_fence_hardening_sensitivity",
    "tableS4_f1_regret_matrix_7parks_8scenarios", "tableS5_f2a_lopo_routing_audit",
    "tableS6_f2b_ruaha_trajectory_mixture_audit", "tableS7_frozen_confirmatory_gates_audit"]


def strict_json(path):
    def invalid(x):
        raise ValueError(f"{path.name}: nonfinite {x}")
    return json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=invalid)


def rows(df):
    return df.astype(object).where(pd.notna(df), None).to_dict("records")


def short(model):
    return "F3_" + model.split("_")[-1] if model.startswith("F3") else model.split("_")[0]


def inputs(reg):
    runs, old, manifest = {}, {}, []
    assert set(reg["parks"]) == set(b.SITES) - {FENCE}
    for tag in b.SITES:
        for seed in SEEDS:
            old_path = RAW / f"full__{tag}__s{seed}.json"
            path = old_path
            if tag == FENCE:
                old[seed] = strict_json(old_path)
                path = RERUN / f"full__{tag}__hardened__s{seed}.json"
            d = strict_json(path)
            assert (d["tag"], d["run_seed"], d["mode"]) == (tag, seed, "full")
            assert d["park_id"] == tag.split("__")[0]
            expected_split = "fence_pre_to_post" if tag == FENCE else "animal_holdout"
            assert d["split_kind"] == expected_split
            meta = reg["parks"][d["park_id"]]
            assert d["source_doi"] == meta["source_doi"] and d["target_dt_h"] == meta["target_dt_h"]
            if tag == FENCE:
                a = d["boundary_audit"]
                assert d["device"] == "cpu" and a["zero_boundary_violations"] is True
                assert a["train_to_val_embargo_hours"] >= 72 and a["val_to_test_gap_days"] >= 117
                health = d["models"][b.IDS["F6"]]["residual_health"]
                assert health["max_ring_mass_err"] <= 1e-6
                assert set(d["models"]) == set(b.MODELS)
            runs[tag, seed] = d
            manifest.append(str(path.relative_to(BASE).as_posix()))
    return runs, old, manifest


def measure(runs):
    frame, animal, features = [], [], []
    for (tag, seed), d in runs.items():
        support = d["models"][b.IDS["F1"]]["per_animal"]
        assert sum(a["n"] for a in support.values()) == d["counts"]["test_rollout_origins"]
        f4 = d["models"][b.IDS["F4"]]["sde_params"]
        features.append([tag, seed, np.log(d["target_dt_h"]), np.log(d["counts"]["train_steps"]),
                         np.log(f4["beta"]), np.arcsinh(f4["c_grad"]), np.log(f4["sigma"]), np.log(f4["eps_m"])])
        for model, m in d["models"].items():
            row = dict(scenario=tag, seed=seed, model=model, **{k: m[k] for k in b.METRICS+["es72_normal_wx_m"]})
            row.update({"residual_health_"+k: v for k, v in m.get("residual_health", {}).items()})
            frame.append(row)
            assert {a: v["n"] for a, v in m["per_animal"].items()} == {a: v["n"] for a, v in support.items()}
            for key, animal_key in [(b.E24, "es24"), (b.E72, "es72"), (b.NLL, None)]:
                if m[key] is None:
                    continue
                scores = m["per_animal_nll"] if animal_key is None else {a:v[animal_key] for a,v in m["per_animal"].items()}
                np.testing.assert_allclose(np.mean(list(scores.values())), m[key], rtol=1e-12)
                animal.extend([tag, seed, a, short(model), key, v] for a, v in scores.items())
    frame = pd.DataFrame(frame)
    score = frame.rename(columns={"scenario":"park"}).melt(
        id_vars=["park","seed","model"], value_vars=f.METRICS, var_name="metric", value_name="score").dropna()
    score["model"] = score.model.map(short)
    return frame, score, pd.DataFrame(animal, columns=["park","seed","animal","model","metric","score"]), pd.DataFrame(features, columns=["park","seed",*f.FEATS])


def routing(score, animal, features):
    regular = sorted(set(score.park) - {FENCE})
    fits = f.lopo(score, features, regular)
    for park in regular:
        perturbed = score.copy()
        held = perturbed.park.str.split("__").str[0] == park
        perturbed.loc[held, "score"] = np.arange(held.sum()) + 1.
        replay = f.lopo(perturbed, features, regular)
        mask = fits.park.str.split("__").str[0] == park
        assert fits.loc[mask, "route"].equals(replay.loc[mask, "route"])
    pooled = {}
    folds, matrix = [], []
    for name, parks in [("regular7", regular), ("all8", sorted(score.park.unique()))]:
        subset = score[score.park.isin(parks)]
        out = f.audit(subset, animal[animal.park.isin(parks)])
        # Keep the decimal representation of the source floats through JSON/CSV export.
        scores = f.wide(subset, ["park","metric"])
        reg = f.regret(scores)
        bench = pd.DataFrame(out["scenarios"])
        z = fits[fits.park.isin(parks)].merge(bench, on=["park","metric"], validate="one_to_one")
        cols = ["regret","compromise","one_step","fixed_per_metric","random_available","fold_fixed_regret","fold_compromise_regret","oracle"]
        per = z.groupby("park")[cols].mean()
        assert all(p.split("__")[0] not in n and FENCE not in n for p,n in zip(z.park, z.neighbors))
        dif = per.regret - per.compromise
        out["lopo"] = dict(joint_mean_pct=z.regret.mean(), oracle_hits=int(z.oracle_hit.sum()), decisions=len(z),
                           wins_vs_compromise=int((dif < -1e-10).sum()), ties_vs_compromise=int((dif.abs()<=1e-10).sum()),
                           losses_vs_compromise=int((dif>1e-10).sum()), by_park=rows(per.reset_index()),
                           by_metric=rows(z.groupby("metric")[cols].mean().reset_index()), folds=rows(z))
        out["routing_minus_compromise_pct_points"] = z.regret.mean() - out["compromise_mean_pct"]
        if name == "regular7":
            out["F1_gate"] = "PASS" if out["compromise_mean_pct"] >= 5 or max(out["pareto_both_3pct_counts"].values()) < 4 else "FAIL"
            out["F2A_gate"] = "PASS" if z.regret.mean() < out["compromise_mean_pct"] else "FAIL"
        out["regret_cells"] = rows(reg.reset_index())
        out["score_cells"] = rows(scores.reset_index())
        out["fixed_mean_regret"] = rows(reg.groupby("metric").mean().reset_index())
        for (p, m), values in reg.iterrows():
            matrix.append(dict(population=name, aggregation="scenario", scenario=p, metric=m, scenarios_covered=1,
                               F5b_scenarios_scored=int(pd.notna(values.F5b)), oracle_model=values.idxmin(),
                               best_complete_fixed_model=out["best_by_metric"][m],
                               oracle_score=scores.loc[(p,m)].min(), **values.to_dict()))
        for m, values in reg.groupby("metric").mean().iterrows():
            per_metric = reg.xs(m, level="metric")
            matrix.append(dict(population=name, aggregation="equal-scenario mean", scenario="All in population",
                               metric=m, scenarios_covered=len(parks), F5b_scenarios_scored=int(per_metric.F5b.count()),
                               best_complete_fixed_model=out["best_by_metric"][m],
                               oracle_score=scores.xs(m,level="metric").min(axis=1).mean(), **values.to_dict()))
        for rec in rows(z):
            folds.append(dict(population=name, **rec))
        pooled[name] = out
    extras = dict(route_features_by_seed=rows(features),
                  within_seed_regret=rows(f.regret(f.wide(score, ["park","seed","metric"])).reset_index()),
                  static_feature_sensitivity=rows(f.lopo(score,features,regular,static_only=True)),
                  seed_specific_lopo=[dict(seed=seed, **r) for seed in SEEDS
                                      for r in rows(f.lopo(score[score.seed==seed],features[features.seed==seed],regular))],
                  heldout_label_perturbation="All 24 routes unchanged across the seven held-geography perturbations.")
    return pooled, pd.DataFrame(matrix), pd.DataFrame(folds), extras


def sensitivity(runs, old):
    output = []
    def walk(value, prefix=""):
        if isinstance(value, dict):
            for k, v in value.items():
                yield from walk(v, (prefix+"." if prefix else "") + k)
        elif isinstance(value, list):
            for k, v in enumerate(value):
                yield from walk(v, f"{prefix}[{k}]")
        else:
            yield prefix, value
    for seed in SEEDS:
        new = runs[FENCE,seed]
        sources = {"run": ({k:v for k,v in old[seed].items() if k != "models"},
                           {k:v for k,v in new.items() if k != "models"})}
        sources.update({m:(old[seed]["models"][m], new["models"][m]) for m in new["models"]})
        for arm, (legacy, hard) in sources.items():
            x, y = dict(walk(legacy)), dict(walk(hard))
            for k in sorted(x.keys() | y.keys()):
                v, w = x.get(k), y.get(k)
                def numeric(z):
                    return type(z) in (int, float)
                output.append(dict(seed=seed, arm=arm, field=k, archived=v if numeric(v) else None,
                                   hardened=w if numeric(w) else None, delta=w-v if numeric(v) and numeric(w) else None,
                                   archived_label=str(v) if v is not None and not numeric(v) else None,
                                   hardened_label=str(w) if w is not None and not numeric(w) else None))
        legacy_cutoff = pd.Timestamp(old[seed]["models"][b.IDS["F5b"]]["train_info"]["ts_max_utc"])
        for field, before, after in [
                ("validation_split_utc", legacy_cutoff + pd.Timedelta(hours=72), new["boundary_audit"]["validation_split_utc"]),
                ("train_cutoff_utc", legacy_cutoff, new["boundary_audit"]["train_cutoff_utc"]),
                ("transition_fixes", "Classified pre-fence", "Excluded"),
                ("weather_model_request", "Archive default", "ERA5"),
                ("compute", old[seed]["device"], new["device"])]:
            output.append(dict(seed=seed, arm="split_and_inputs", field=field,
                               archived_label=str(before), hardened_label=str(after)))
        for metric in b.METRICS:
            vals = [d["models"][b.IDS["F6"]][metric] - d["models"][b.IDS["F5a"]][metric] for d in (old[seed],new)]
            output.append(dict(seed=seed, arm="F6_minus_F5a", field=metric, archived=vals[0],
                               hardened=vals[1], delta=vals[1]-vals[0]))
    per_seed = pd.DataFrame(output).assign(aggregation="seed")
    headline = per_seed[per_seed.field.isin([*b.METRICS,"es72_normal_wx_m"])]
    grouped = headline.groupby(["arm","field"])[["archived","hardened","delta"]]
    return pd.concat([per_seed,grouped.mean().reset_index().assign(aggregation="three-seed mean"),
                      grouped.std().reset_index().assign(aggregation="three-seed sample SD")],ignore_index=True)


def radial_table(runs, pooled):
    result = []
    for name, audit in pooled.items():
        scores = pd.DataFrame(audit["scenarios"])
        regret = pd.DataFrame(audit["regret_cells"]).set_index(["park","metric"])
        for item in rows(scores[scores.metric==b.W72]):
            p = item["park"]
            h = [runs[p,s]["models"][b.IDS["F6"]]["residual_health"] for s in SEEDS]
            vals = regret.loc[(p,b.W72)]
            result.append(dict(population=name, scenario=p, w1_oracle_model=item["oracle_model"], w1_oracle_m=item["oracle_score"],
                               one_step_model=item["one_step_model"], one_step_w1_regret_pct=item["one_step"],
                               best_fixed_w1_model=audit["best_by_metric"][b.W72], best_fixed_w1_regret_pct=item["fixed_per_metric"],
                               F5a_w1_regret_pct=vals.F5a, F6_w1_regret_pct=vals.F6,
                               F5a_w1_m=np.mean([runs[p,s]["models"][b.IDS["F5a"]][b.W72] for s in SEEDS]),
                               F6_w1_m=np.mean([runs[p,s]["models"][b.IDS["F6"]][b.W72] for s in SEEDS]),
                               max_ring_mass_err=max(v["max_ring_mass_err"] for v in h),
                               max_saturation_frac=max(v["saturation_frac"] for v in h),
                               zero_saturation_runs=sum(v["saturation_frac"]==0 for v in h)))
    return pd.DataFrame(result)

def paired_ablations(frame):
    pairs = []
    z = frame.set_index(["scenario","model","seed"]).sort_index()
    for tag in b.SITES:
        for left, right in [("F6","F5a"),("WX1","WX0")]:
            a, c = (z.loc[(tag,b.IDS[m])].reindex(SEEDS) for m in (left,right))
            for metric in [*b.METRICS,"es72_normal_wx_m"]:
                delta = a[metric] - c[metric]
                pairs.append(dict(scenario=tag, left=b.IDS[left], right=b.IDS[right], metric=metric,
                                  n=len(delta), left_mean=a[metric].mean(), right_mean=c[metric].mean(),
                                  delta_mean=delta.mean(), delta_sample_sd=delta.std(),
                                  **{f"delta_s{s}":delta.loc[s] for s in SEEDS}))
    return pd.DataFrame(pairs)


def gate_table(verdict):
    """English table headings and rules, alongside the original evidence wording."""
    common = [
        "Use equal animal weight within park and equal park weight on matched support.",
        "Lock family representatives and the one-step selection rule inside folds. Evaluate an independent confirmatory panel.",
        "Use the fixed comparator and absolute differences for zero denominators. Require observed labels for outcome gates."]
    coverage = "Include at least three independent parks and two taxa."
    rules = {
        "C": common + [coverage,
            "F6 minus every eligible comparator: one-step NLL <= -0.01 nats.",
            "F6 vs every eligible comparator: ES24 relative change <= -10%.",
            "F6 vs every eligible comparator: W1 displacement at 24 h relative change <= -10%.",
            "F6 vs every eligible comparator: ES72 relative change <= -10%.",
            "F6 minus every eligible comparator: UD TV <= -0.03.",
            "Meet all Pareto improvements in the same parks and replicate across taxa.",
            "Decrease true HEC Brier score by at least 0.02.", "Reduce true HEC false-alarm area by at least 15%.",
            "Avoid increasing true HEC missed-event area.", "Reduce fence-holdout RMST error by at least 6 h.",
            "Reduce drought-holdout corridor TV by at least 0.03.", "Simultaneous intervals exclude zero for every improvement.",
            "No significant harm on auxiliary metrics.", "24 h survival >= 0.99 and at least as high as comparators.",
            "72 h survival >= 0.99 and at least as high as comparators.", "Maximum absolute ring-mass error <= 1e-6.",
            "Full family support and comparable endpoints."],
        "B": common + [coverage, "At least three model families share a horizon in each park.",
            "One-step winner minus F1 NLL <= -0.01 nats.", "Kendall tau for NLL and ES72 <= -1/3.",
            "Negative Kendall tau for NLL vs W1 at 24 h or NLL vs TV at 72 h.",
            "One-step winner inflates ES24 by at least 10% vs F1.", "One-step winner inflates ES72 by at least 10% vs F1.",
            "One-step winner inflates W1 at 24 h by at least 15% vs F1.", "The same parks meet all reversal criteria.",
            "One-step winner increases true HEC false-alarm area by at least 15% vs F1.",
            "Equal-park paired simultaneous lower interval bound for deterioration is positive.",
            "Cross-park simultaneous upper interval bound for Kendall tau is negative.", "P3 fails."],
        "A": common + ["WX1 minus WX0 mean NLL <= -0.01 in at least two independent parks.",
            "Simultaneous upper interval bound for NLL change is negative in those parks.",
            *[f"Simultaneous upper bound for relative deterioration in {k} <= 5%." for k in
              ["ES24","ES72","W1 at 24 h","W1 at 72 h","UD TV"]],
            "WX1 24 h survival >= 0.99.", "WX1 72 h survival >= 0.99.", "Both P2 and P3 fail."]}
    records = []
    for path, v in verdict["paths"].items():
        for idx, (rule, evidence) in enumerate(zip(rules[path], v["conditions"], strict=True), 1):
            records.append(dict(path=path, gate=v["id"], condition_number=idx, condition=rule, status=evidence["status"],
                                observed_source=evidence["observed"], condition_source=evidence["condition"],
                                path_status=v["status"], formal_verdict=verdict["formal_verdict"]))
    return pd.DataFrame(records)


def write_tables(tables):
    for stem, table in zip(OUTPUTS, tables, strict=True):
        output = table.copy()
        for col in output.columns:
            if any(isinstance(v, (list,dict)) for v in output[col]):
                output[col] = output[col].map(lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v,(list,dict)) else v)
        path = HERE / (stem + ".csv")
        output.to_csv(path, index=False, encoding="utf-8-sig")
        saved = pd.read_csv(path, float_precision="round_trip")
        assert saved.shape == output.shape and list(saved.columns)==list(output.columns)
        for col in output.select_dtypes(include=np.number):
            np.testing.assert_allclose(saved[col],output[col],rtol=2e-15,atol=1e-15,equal_nan=True)


def report(master):
    lines = ["# South Africa fence rerun and canonical benchmark", "",
             "The canonical set contains 21 archived animal holdouts and three local CPU fence transfers. Paid compute was 0.00 CU.",
             "", "## Dataset and temporal boundaries", "",
             f"The dataset contains {master['dataset']['rows']:,} fixes from {master['dataset']['animals']} elephants. "
             "All four adversarial cases passed with zero accepted leaks and clean positive controls.",
             "", "| Sample pool | Earliest input fix (UTC) | Latest target fix (UTC) |",
             "|---|---|---|"]
    first, *rest = master["fence_boundaries"].values()
    assert all(a == first for a in rest)
    for k in ["train","trajdiff","val","test"]:
        lines.append(f"| {k} | {first[k+'_min_hist_ts_utc']} | {first[k+'_max_target_ts_utc']} |")
    lines += ["", f"The observed train-to-validation embargo was {first['train_to_val_embargo_hours']:.4f} hours. "
              f"The validation-to-test gap was {first['val_to_test_gap_days']:.4f} days.",
              "", "## Fence sensitivity", "",
              "All contrasts below are RadialSafe_v2 minus MoveFormer, in metres. Negative values favor RadialSafe_v2.",
              "", "| Seed | Archived ES72 | Hardened ES72 | Archived W1 at 72 h | Hardened W1 at 72 h |",
              "|---|---:|---:|---:|---:|"]
    comp = master["fence_sensitivity"]["F6_minus_F5a"]
    series = [comp[k][run] for k in [b.E72,b.W72] for run in ["archived","hardened"]]
    for seed in SEEDS:
        values = [obj["by_seed"][seed] for obj in series]
        lines.append("| "+str(seed)+" | "+" | ".join(f"{v:+.3f}" for v in values)+" |")
    lines.append("| Three-seed mean | "+" | ".join(f"{obj['mean']:+.3f}" for obj in series)+" |")
    hs = [d["models"][b.IDS["F6"]]["residual_health"] for d in master["per_run_details"] if d["tag"]==FENCE]
    lines += ["", f"Maximum fence ring-mass error was {max(h['max_ring_mass_err'] for h in hs):.6g}. "
              f"Maximum saturation was {100*max(h['saturation_frac'] for h in hs):.6f}%.",
              "", "The 09 binary label assigned 6,750 transition fixes to pre-fence. Excluding them moved the validation split "
              "from 19 August to 23 June 2023. The rebuild also specifies ERA5, uses CPU FP32 and sets a stable per-seed candidate generator. "
              "The archived parquet and weather response were unavailable for byte comparison.",
              "", "## Cross-scenario results", "",
              "| Population | NLL winner loses ES24 | NLL winner loses ES72 | F5a W1 regret | F6 W1 regret | Fixed compromise regret | LOPO regret |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for pop, label in [("regular7","7 parks"),("all8","8 scenarios")]:
        rates, w, router = master["one_step_paradox"][pop],master["W1_72_regret"][pop],master["F1_F2A"][pop]
        failures = ["{}/{} ({:.2f}%)".format(*rates[h]["runs"],rates[h]["runs_pct"]) for h in ["24","72"]]
        lines.append("| "+label+" | "+" | ".join([*failures,f"{w['fixed_F5a_pct']:.3f}%",f"{w['fixed_F6_pct']:.3f}%",
                     f"{router['compromise_mean_pct']:.3f}%",f"{router['lopo']['joint_mean_pct']:.3f}%"])+" |")
    lines += ["", "W1 regret uses each scenario's lowest available seed-mean 72 h displacement W1 as its reference."]
    for pop, label in [("regular7","Seven-park"),("all8","Eight-scenario")]:
        l = master["F1_F2A"][pop]["lopo"]
        lines.append(f"{label} routing versus the fixed compromise had {l['wins_vs_compromise']} wins, "
                     f"{l['ties_vs_compromise']} ties and {l['losses_vs_compromise']} losses.")
    lines += ["", "Namibia spatial-to-temporal Q90 false-alarm ratios", ""]
    for model, q in master["namibia_spatial_over_temporal_q90"].items():
        lines.append(f"- {model.replace('_', ' ')}, {q:.3f}x")
    lines += ["", "Ruaha state-and-horizon gate minus the equal-weight mixture, paired endpoint energy score", ""]
    for r in master["F2B_primary_versus_equal"]:
        lines.append(f"- At {r['h']} h, {r['delta']:+.2f} m (95% CI {r['lo']:+.2f} to {r['hi']:+.2f} m), {r['wins']}/8 animals improved.")
    lines += ["", f"The frozen benchmark verdict was **{master['frozen_gates']['formal_verdict']}**. "
              f"The MoE decision was **{master['funnel_verdict']}**."]
    return "\n".join(lines)+"\n"


def main():
    f.records = rows  # Retain float64 precision in nested summaries.
    reg = strict_json(RAW/"parks_registry.json")
    runs, old, manifest = inputs(reg)
    dataset = strict_json(RERUN/"dataset_audit.json")
    frame, score, animal, features = measure(runs)
    leader, ranks, run_ranks = b.summarize(runs, frame, SEEDS, reg)
    # Include the normal-weather score which the original wide leaderboard omitted.
    extra_wx = frame.groupby(["scenario","model"]).es72_normal_wx_m.agg(["count","mean","std"])
    leader = leader.merge(extra_wx.add_prefix("es72_normal_wx_m_"), on=["scenario","model"], how="left")
    leader["es72_normal_wx_m_count"] = leader.es72_normal_wx_m_count.fillna(0).astype(int)
    ranks["taxa"] = ranks.park.map(lambda p: "|".join(reg["parks"][p]["taxa"]))
    for k in ["date_min","date_max","crs"]:
        ranks[k] = ranks.park.map(lambda p: reg["parks"][p][k])
    rates, tau = {}, {}
    for name, df in [("regular7",ranks[ranks.split_kind=="animal_holdout"]),("all8",ranks)]:
        rates[name] = b.fractions(df)
        for h, v in rates[name].items():
            for key in ["runs","scenarios"]:
                n, den = v[key]
                v[key+"_pct"] = 100*n/den
        tau[name] = {}
        for metric in b.TAUS.values():
            q1, median, q3 = df[metric+"_mean"].quantile([.25,.5,.75])
            tau[name][metric] = dict(median=median, q1=q1, q3=q3, iqr=q3-q1)

    hec_raw = strict_json(RAW/"l4_namibia_hec_audit.json")
    hec = b.summarize_hec(hec_raw)
    spec = strict_json(BASE/"08_top_journal_benchmark_design/benchmark_matrix_spec.json")
    verdict = b.gates(leader,ranks,spec,runs,SEEDS,reg)
    gates = gate_table(verdict)

    pooled, matrix, folds, route_checks = routing(score,animal,features)
    funnel = strict_json(FUNNEL/"funnel_results_summary.json")
    ruaha = strict_json(FUNNEL/"f2_ruaha_scores.json")
    assert ruaha == funnel["F2B"]
    seven = pooled["regular7"]
    old_seven = funnel["F1_F2A"]["regular7"]
    assert seven["compromise"] == old_seven["compromise"]
    np.testing.assert_allclose(seven["compromise_mean_pct"], old_seven["compromise_mean_pct"], rtol=1e-13)
    assert np.isclose(seven["lopo"]["joint_mean_pct"],old_seven["lopo"]["joint_mean"])
    ru_scores = pd.DataFrame(ruaha["scores"])
    ru_pairs = pd.DataFrame(ruaha["paired"])
    scores = ru_scores.set_index(["h","model","metric"])["mean"]
    for rec in ru_pairs.itertuples():
        expected = scores.loc[rec.h,rec.model,rec.metric] - scores.loc[rec.h,rec.against,rec.metric]
        np.testing.assert_allclose(rec.delta, expected, atol=1e-10)
    ru_table = pd.concat([ru_scores.assign(estimate_type="marginal_score"),
                          ru_pairs.assign(estimate_type="paired_difference")], ignore_index=True)
    ru_table["test_animals"] = len(ruaha["test_animals"])
    ru_table["draws"] = ruaha["draws"]
    ru_table["test_origins"] = len(ruaha["test_origins"])
    primary = ru_pairs[(ru_pairs.model=="State_And_Horizon_Gated_EcoMoE") & ru_pairs.h.isin([24,72]) & (ru_pairs.metric=="ES_m")]
    comparisons = ["Equal_Weight_Mixture", *[m for m in ru_scores.model.unique() if m.startswith("E") and m[1].isdigit()]]
    required = primary[primary.against.isin(comparisons)]
    assert len(required)==10
    funnel_gates = dict(funnel["gates"], F1=seven["F1_gate"], F2A=seven["F2A_gate"],
                        F2B="PASS" if (required.hi < 0).all() else "FAIL")
    assert funnel_gates == funnel["gates"]

    radial = radial_table(runs,pooled)
    fixed_w1 = {}
    for pop, audit in pooled.items():
        w1 = next(r for r in audit["fixed_mean_regret"] if r["metric"]==b.W72)
        scope = radial[radial.population==pop]
        fixed_w1[pop] = dict(best_complete_model=audit["best_by_metric"][b.W72],
                             by_expert_pct={k:v for k,v in w1.items() if k!="metric"},
                             expert_scenario_coverage=next(r for r in audit["coverage"] if r["metric"]==b.W72),
                             one_step_selection_pct=scope.one_step_w1_regret_pct.mean(),
                             fixed_F5a_pct=scope.F5a_w1_regret_pct.mean(), fixed_F6_pct=scope.F6_w1_regret_pct.mean())
    ablation = paired_ablations(frame)
    sensitivity_table = sensitivity(runs, old)
    pair = sensitivity_table[(sensitivity_table.arm=="F6_minus_F5a") & (sensitivity_table.aggregation=="seed")]
    contrasts = {}
    for key, group in pair.groupby("field"):
        contrasts[key] = {col:dict(mean=group[col].mean(), sample_sd=group[col].std(), by_seed=dict(zip(group.seed.astype(int), group[col])))
                          for col in ["archived","hardened","delta"]}
    scenario_table = ranks[["scenario","park","label","regime","split_kind","taxa","registry_rows","registry_animals",
                           "target_dt_h","date_min","date_max","crs","n_seeds","winner_nll","winner_es24","winner_es72",
                           "nll_winner_rank72","runs_lost_24","runs_lost_72","tau_es24_mean","tau_es72_mean","source_doi"]]
    by_scope = []
    for pop, group in radial.groupby("population",sort=False):
        by_scope.append(dict(population=pop, aggregation="equal-scenario mean", scenario="All in population",
                             best_fixed_w1_model=fixed_w1[pop]["best_complete_model"],
                             scenarios_covered=len(group), max_ring_mass_err=group.max_ring_mass_err.max(),
                             max_saturation_frac=group.max_saturation_frac.max(),
                             zero_saturation_runs=int(group.zero_saturation_runs.sum()),
                             **{k:group[k].mean() for k in ["w1_oracle_m","one_step_w1_regret_pct","best_fixed_w1_regret_pct",
                                                            "F5a_w1_regret_pct","F6_w1_regret_pct","F5a_w1_m","F6_w1_m"]}))
    radial_summary = pd.concat([radial[radial.population=="all8"].assign(aggregation="scenario",scenarios_covered=1),
                                pd.DataFrame(by_scope)],ignore_index=True)
    radial_summary["full_runs"] = 3 * radial_summary.scenarios_covered
    tables = [scenario_table,radial_summary,hec,leader,ablation,sensitivity_table,matrix,folds,ru_table,gates]
    import unittest
    test_module = module("fence_hardened_tests", RERUN/"test_hardened_embargo.py")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(test_module.FenceAudit)
    cases = [case._testMethodName for case in suite]
    tested = unittest.TextTestRunner(verbosity=1).run(suite)
    assert tested.wasSuccessful() and tested.testsRun == 4
    master = dict(adversarial_tests=dict(passed=tested.testsRun, cases=cases, leaked_adversarial_samples=0),
        schema_version=1, scope=dict(regular_parks=7, scenarios=8, full_runs=24, seeds=SEEDS,
            original_regular_runs=21, hardened_transfer_runs=3, hardware="Three local CPU jobs", paid_CU=0.0),
        environment=dict(python=sys.version, packages={k:version(k) for k in
                         ["torch","numpy","pandas","scipy","pyproj","pyarrow"]}),
        dataset=dataset, registry=reg["parks"], run_inputs=manifest,
        methods=dict(fence="Pooled 80th percentile of pre-fence fixes, then 72 h embargo. First historical turn includes its preceding heading. Train audit combines one-step and fitted TrajDiff. Test audit combines one-step and rollout.",
            reconstruction="The historical binary regime included transition fixes in pre-fence. Explicit ERA5 is requested in the rebuild; 09 left the archive model unspecified. CPU FP32 replaces archived GPU training. Candidate RNG uses the run seed and a stable park checksum. Sensitivity describes the combined rerun.",
            cpu_patch_encoding="Each minibatch convolves each distinct integer grid cell once, then gathers embeddings for all candidates. This retains candidate multiplicity and may change FP32 gradient summation order.",
            regret="Average three seed scores per scenario, then compute 100*(score/oracle-1). Equal weight by scenario. F5b has partial coverage. F1 primary compromise averages native-step NLL, ES24 and ES72.",
            rankings="NLL winners use eight eligible arms. Rollout winners use all available arms. Kendall tau-b uses paired arms per run, then unweighted seed means and linear cross-scenario quartiles.",
            router="Two nearest regular training parks, standardized descriptors. Both ZA records are excluded whenever ZA is held out. The added transfer is an evaluation fold, not an eighth independent training geography.",
            precision="CSV blanks and JSON null represent unavailable scores, including TrajDiff one-step NLL. Paired contrasts are left minus right. SD uses n-1.",
            ruaha=ruaha["measurement"]),
        one_step_paradox=rates, kendall_tau=tau, scenario_rank_diagnostics=rows(ranks), rankings_by_seed=run_ranks,
        radial_conservation={k:verdict[k] for k in ["maximum_ring_error","max_saturation_frac","exact_zero_saturation_runs","nonzero_saturation"]},
        W1_72_regret=fixed_w1, namibia=hec_raw,
        namibia_spatial_over_temporal_q90=dict(zip(hec.model,hec.spatial_over_temporal_q90)),
        fence_boundaries={seed:runs[FENCE,seed]["boundary_audit"] for seed in SEEDS},
        fence_sensitivity=dict(F6_minus_F5a=contrasts, all_seed_fields=rows(sensitivity_table)),
        F1_F2A=pooled, routing_checks=route_checks, F2B_ruaha=ruaha,
        F2B_primary_versus_equal=rows(primary[primary.against=="Equal_Weight_Mixture"]),
        funnel_gates=funnel_gates, funnel_verdict=funnel["verdict"], frozen_gates=verdict,
        seed_model_scores=rows(frame), per_run_details=list(runs.values()),
        tables={stem:rows(df) for stem,df in zip(OUTPUTS,tables) if stem!=OUTPUTS[5]},
        table_dimensions={stem:list(df.shape) for stem,df in zip(OUTPUTS,tables)})
    assert len(leader)==72 and len(ranks)==8 and len(matrix)==85 and len(folds)==45
    assert len(gates)==50 and len(ru_table)==285 and len(hec)==8
    payload = json.dumps(master, indent=2, ensure_ascii=False, allow_nan=False, default=scalar)
    write_tables(tables)
    path = HERE/"canonical_master_summary.json"
    path.write_text(payload+"\n",encoding="utf-8")
    assert strict_json(path)["table_dimensions"] == master["table_dimensions"]
    summary = report(master)
    (RERUN/"workstream1_summary.md").write_text(summary,encoding="utf-8")
    print(summary)



def scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


if __name__=="__main__":
    main()
