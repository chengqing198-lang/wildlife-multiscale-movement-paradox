"""Self-contained adversarial tests for the strict temporal-embargo sample builder."""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src" / "multiscale_benchmark_engine_hardened.py"


def _load_sampler_symbols() -> dict:
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    ns: dict = {"np": np, "pd": pd}
    keep_assign = {"SEED", "HIST_LEN", "WX_COLS"}
    keep_funcs = {"wrap_angle", "_to_ts", "extract_sequences_and_steps", "build_samples", "audit_window"}
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if names & keep_assign:
                selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in keep_funcs:
            selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    exec(compile(mod, str(SRC), "exec"), ns)
    return ns


ENG = _load_sampler_symbols()
PRE = "pre_fence_removal"
CUT = pd.Timestamp("2023-08-16T17:12:00Z")
I = 18


def _make_record(times: pd.DatetimeIndex, flip: int | None = None):
    n = len(times)
    df = pd.DataFrame(
        dict(
            animal_id="collar",
            x_m=np.arange(n) * 11.0,
            y_m=np.arange(n) * 2.0,
            timestamp_utc=times,
            solar_hour=12.0,
            regime_tag=PRE,
        )
    )
    if flip is not None:
        df.loc[flip, "regime_tag"] = "transition"
    for col in ENG["WX_COLS"]:
        df[col] = 0.0
    return ENG["extract_sequences_and_steps"](df, 1.0)


def _candidates(records, i: int = I, **kwargs):
    samples = ENG["build_samples"](records, 1.0, regime_filter=PRE, **kwargs)
    return [s for s in samples if s["orig_idx"] == i]


class TestHardenedTemporalEmbargo(unittest.TestCase):
    def test_A_elapsed_72h_overshoot_rejected(self) -> None:
        times = pd.date_range(end=CUT, periods=I + 73, freq="48min").union(
            pd.date_range(CUT + pd.Timedelta("48min"), periods=31, freq="48min")
        )
        r = _make_record(times)
        self.assertEqual(times[I + 90] - CUT, pd.Timedelta("14h24min"))
        self.assertEqual(len(_candidates(r, ts_max=CUT, require_horizon_h=72)), 0)
        self.assertEqual(len(_candidates(r, ts_max=times[I + 90], require_horizon_h=72)), 1)

    def test_B_interior_regime_flip_rejected(self) -> None:
        times = pd.date_range(CUT, periods=I + 100, freq="h")
        self.assertEqual(len(_candidates(_make_record(times, I + 36), require_horizon_h=72)), 0)
        self.assertEqual(len(_candidates(_make_record(times), require_horizon_h=72)), 1)

    def test_C_trajdiff_24h_fallback_overshoot_rejected(self) -> None:
        t0 = CUT - pd.Timedelta("49h")
        hrs = np.r_[np.arange(-I, 47), np.arange(72, 80)]
        r = _make_record(t0 + pd.to_timedelta(hrs, unit="h"))
        self.assertEqual(len(_candidates(r, require_horizon_h=24, ts_max=CUT)), 0)
        (clean,) = _candidates(r, require_horizon_h=24, ts_max=t0 + pd.Timedelta("72h"))
        ENG["audit_window"]([clean], r, PRE, upper=t0 + pd.Timedelta("72h"), check_coords=True)

    def test_D_telemetry_gap_validation_history_rejected(self) -> None:
        split = CUT + pd.Timedelta("72h")
        last_train = pd.Timestamp("2023-08-14T15:12:00Z")
        times = pd.date_range(end=last_train, periods=27, freq="h").append(
            pd.date_range(split - pd.Timedelta("1h"), periods=31, freq="h")
        )
        r = _make_record(times)
        self.assertEqual(len(_candidates(r, i=28, ts_min=split)), 0)
        self.assertEqual(len(_candidates(r, i=42, ts_min=split)), 1)
        self.assertEqual(len(_candidates(_make_record(times, 35), i=42)), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
