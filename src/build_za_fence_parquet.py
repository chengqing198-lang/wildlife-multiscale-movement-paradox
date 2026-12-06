"""Rebuild the registered ZA telemetry from the public CSV and hourly ERA5."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from pyproj import CRS, Transformer

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw_download"
REGISTRY = ROOT.parents[1] / "09_multiscale_benchmark_execution/raw_outputs/parks_registry.json"
PARK = "ZA_FENCE_ELEPHANT"
CSV = "Tracking Data 2025-07-14.csv"
URL = "https://zenodo.org/api/records/19712316/files/Tracking%20Data%202025-07-14.csv/content"
WEATHER = "https://archive-api.open-meteo.com/v1/archive"
WX = {"temperature_2m": "wx_temp_c", "relative_humidity_2m": "wx_rh_pct",
      "precipitation": "wx_precip_1h_mm", "wind_speed_10m": "wx_wind_kmh"}
PARAMS = dict(latitude=-33.61655, longitude=26.54752, start_date="2022-08-04", end_date="2025-07-14",
              hourly=",".join(WX), timezone="UTC", models="era5")


def obtain(name, url, **kwargs):
    path = RAW / name
    if not path.exists():
        r = requests.get(url, timeout=(15, 120), **kwargs)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def main():
    RAW.mkdir(exist_ok=True)
    meta = json.loads(REGISTRY.read_text(encoding="utf-8"))["parks"][PARK]
    raw = obtain(CSV, URL)
    checksum = hashlib.md5(raw.read_bytes()).hexdigest()
    assert checksum == "35e79497e478b2037a19e2910235c567"
    data = pd.read_csv(raw, usecols=["fixtime (GMT+2:0)", "collar_id", "lon", "lat"],
                       dtype={"collar_id": str}).rename(columns={"collar_id": "animal_id"})
    data["timestamp_utc"] = (pd.to_datetime(data.pop("fixtime (GMT+2:0)"), format="%m/%d/%y %H:%M")
                             .dt.tz_localize("Africa/Johannesburg").dt.tz_convert("UTC"))
    assert data.notna().all().all()
    lon, lat = data[["lon", "lat"]].median()
    assert (lon, lat) == (meta["med_lon"], meta["med_lat"])
    crs = CRS.from_epsg(32700 + int((lon + 180) // 6 + 1))
    assert lat < 0 and crs == CRS.from_user_input(meta["crs"]) == CRS.from_epsg(32735)
    tr = Transformer.from_crs(4326, crs, always_xy=True)
    np.testing.assert_allclose(tr.transform(lon, lat), (458027.46583855234, 6280267.1162516195),
                               rtol=0, atol=1e-5)

    data = data.sort_values(["animal_id", "timestamp_utc"], kind="stable")
    data = data.drop_duplicates(["animal_id", "timestamp_utc"])
    data["slot"] = ((data.timestamp_utc - pd.Timestamp("1970-01-01", tz="UTC"))
                    .dt.total_seconds().astype("int64") // 3600)
    data = data.drop_duplicates(["animal_id", "slot"], keep="first").copy()
    data["x_m"], data["y_m"] = tr.transform(data.lon.to_numpy(), data.lat.to_numpy())
    group = data.groupby("animal_id")
    elapsed = group.timestamp_utc.diff().dt.total_seconds() / 3600
    speed = np.hypot(group.x_m.diff(), group.y_m.diff()) / np.maximum(elapsed, 1e-3)
    teleports = (elapsed > 0) & (speed > 15000)
    data = data.loc[~teleports].reset_index(drop=True)
    data["park_id"] = PARK
    data["continent"] = "Africa"
    data["taxon"] = "Loxodonta_africana"
    t = data.timestamp_utc
    data["solar_hour"] = (t.dt.hour + t.dt.minute / 60 + lon / 15) % 24
    data["regime_tag"] = np.select(
        [t <= pd.Timestamp("2023-10-26T23:59:59Z"), t >= pd.Timestamp("2024-02-21T00:00:00Z")],
        ["pre_fence_removal", "post_fence_removal"], default="transition")

    weather_file = obtain("era5_hourly_utc.json", WEATHER, params=PARAMS)
    source = json.loads(weather_file.read_bytes())
    assert source["utc_offset_seconds"] == 0 and source["hourly_units"]["wind_speed_10m"] == "km/h"
    weather = pd.DataFrame(source["hourly"]).rename(columns=WX)
    weather.index = pd.to_datetime(weather.pop("time"), utc=True)
    assert weather.index.equals(pd.date_range("2022-08-04", "2025-07-14 23:00", freq="h", tz="UTC"))
    assert np.isfinite(weather.to_numpy()).all()
    warm_params = dict(PARAMS, start_date="2022-08-02", end_date="2022-08-03")
    warm_file = obtain("era5_warmup_utc.json", WEATHER, params=warm_params)
    warm = pd.DataFrame(json.loads(warm_file.read_bytes())["hourly"]).rename(columns=WX)
    warm.index = pd.to_datetime(warm.pop("time"), utc=True)
    assert warm.index.equals(pd.date_range("2022-08-02", periods=48, freq="h", tz="UTC"))
    assert np.isfinite(warm.to_numpy()).all()
    weather = pd.concat([warm, weather])
    # At each origin use the latest completed hourly timestamp and earlier weather only.
    weather["wx_precip_24h_lag_mm"] = weather.wx_precip_1h_mm.rolling(24, min_periods=1).sum()
    weather["wx_temp_24h_anom_c"] = weather.wx_temp_c - weather.wx_temp_c.rolling(24 * 14, min_periods=24).mean()
    data["wx_hour_utc"] = t.dt.floor("h")
    data = data.join(weather, on="wx_hour_utc", validate="many_to_one")
    data = data[["animal_id", "slot", "park_id", "continent", "taxon", "timestamp_utc", "lon", "lat",
                 "x_m", "y_m", "regime_tag", "wx_hour_utc", *weather.columns, "solar_hour"]]
    assert data.notna().all().all()
    assert len(data) == meta["rows"] and data.animal_id.nunique() == meta["animals"]
    assert str(t.min()) == meta["date_min"] and str(t.max()) == meta["date_max"]
    dest = ROOT / (PARK + ".parquet")
    data.to_parquet(dest, index=False)
    pd.testing.assert_frame_equal(data, pd.read_parquet(dest))
    pre = t[data.regime_tag == "pre_fence_removal"].sort_values()
    split = pre.iloc[int(0.8 * len(pre))]
    historical_pre = t[data.regime_tag != "post_fence_removal"].sort_values()
    historical_split = historical_pre.iloc[int(0.8 * len(historical_pre))]
    assert historical_split == pd.Timestamp("2023-08-19T17:12Z")
    audit = dict(rows=len(data), animals=data.animal_id.nunique(), taxa=data.taxon.unique().tolist(),
                 crs=crs.to_string(), slot_sec=3600, date_min=str(t.min()), date_max=str(t.max()),
                 regime_counts=data.regime_tag.value_counts().to_dict(), validation_split_utc=str(split),
                 train_cutoff_utc=str(split - pd.Timedelta(hours=72)), raw_md5=checksum, telemetry_url=URL,
                 telemetry_license="CC-BY-4.0", weather_url=WEATHER, weather_query=PARAMS,
                 weather_hours=len(weather)-len(warm), warmup_hours=len(warm), warmup_query=warm_params,
                 warmup_sha256=hashlib.sha256(warm_file.read_bytes()).hexdigest(),
                 dropped_teleports=int(teleports.sum()), historical_validation_split_utc=str(historical_split), weather_sha256=hashlib.sha256(weather_file.read_bytes()).hexdigest(),
                 columns=list(data), animal_counts=data.animal_id.value_counts().to_dict(),
                 reconstruction="Recovered 01 source and slot fix from local project execution records. Original metadata, GPS, slots, speed filter, solar-hour and weather transformations used. Explicit ERA5 product per request (09 left API model unspecified). Three regimes replace the historical binary split. The original parquet was unavailable for byte comparison.")
    # Reissue 09's archived request to quantify the product difference. This
    # response is a comparison input only. All model covariates come from ERA5.
    ref_query = dict(PARAMS, latitude=round(lat, 4), longitude=round(lon, 4),
                     start_date="2022-08-02", end_date="2025-07-17")
    del ref_query["models"]
    ref_path = obtain("09_archive_default_comparison.json", WEATHER, params=ref_query)
    ref = json.loads(ref_path.read_bytes())
    ref_df = pd.DataFrame(ref["hourly"]).rename(columns=WX)
    ref_df.index = pd.to_datetime(ref_df.pop("time"), utc=True)
    obs_wx = weather.iloc[len(warm):]
    diff = obs_wx[list(WX.values())] - ref_df.loc[obs_wx.index, list(WX.values())]
    audit["historical_weather_query_replay"] = dict(
        query=ref_query, source_grid_lat_lon=[ref["latitude"], ref["longitude"]],
        era5_grid_lat_lon=[source["latitude"], source["longitude"]],
        sha256=hashlib.sha256(ref_path.read_bytes()).hexdigest(),
        hours_compared=len(diff), differing_hours=diff.ne(0).sum().to_dict(),
        max_absolute_difference=diff.abs().max().to_dict(),
        interpretation="Contemporary replay of the original API parameters. The archived hourly response was unavailable.")
    audit["historical_builder_source"] = dict(
        name="01_build_unified_multiscale_datasets.py",
        recovered_script_sha256_before_slot_and_timezone_fixes="b0113e6222185092173dfe2ff85756ed0c969ffa2ce3d5d3b4499ec4f4229ae3",
        final_slot_convention="Integer elapsed UTC seconds since 1970-01-01 divided by 3600 using floor division.")
    (ROOT / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit))

if __name__ == "__main__":
    main()
