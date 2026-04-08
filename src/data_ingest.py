from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import requests
import xarray as xr

from src.common import ensure_dir, load_yaml

USGS_DAILY_URL = "https://waterservices.usgs.gov/nwis/dv/"
CDEC_CSV_URL = "https://cdec.water.ca.gov/dynamicapp/req/CSVDataServlet"
GRIDMET_URLS = {
    "pr": "http://thredds.northwestknowledge.net:8080/thredds/dodsC/agg_met_pr_1979_CurrentYear_CONUS.nc",
    "tmmn": "http://thredds.northwestknowledge.net:8080/thredds/dodsC/agg_met_tmmn_1979_CurrentYear_CONUS.nc",
    "tmmx": "http://thredds.northwestknowledge.net:8080/thredds/dodsC/agg_met_tmmx_1979_CurrentYear_CONUS.nc",
}


def load_gauge_station_map(config_path: str | Path) -> pd.DataFrame:
    payload = load_yaml(config_path)
    return pd.DataFrame(payload["gauges"])


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "sierra-flow-demo/0.1"})
    return session


def fetch_usgs_daily_streamflow(
    gauge_id: str,
    start_date: str,
    end_date: str,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    params = {
        "format": "json",
        "sites": gauge_id,
        "startDT": start_date,
        "endDT": end_date,
        "parameterCd": "00060",
        "siteStatus": "all",
    }
    active = session or _session()
    response = active.get(USGS_DAILY_URL, params=params, timeout=60)
    response.raise_for_status()
    payload = response.json()

    series = payload["value"]["timeSeries"]
    if not series:
        return pd.DataFrame(columns=["date", "gauge_id", "streamflow_cfs"])

    values = series[0]["values"][0]["value"]
    frame = pd.DataFrame(values)
    frame["date"] = pd.to_datetime(frame["dateTime"]).dt.tz_localize(None).dt.normalize()
    frame["streamflow_cfs"] = pd.to_numeric(frame["value"], errors="coerce")
    frame["gauge_id"] = gauge_id
    return frame[["date", "gauge_id", "streamflow_cfs"]]


def fetch_cdec_daily_swe(
    station_id: str,
    start_date: str,
    end_date: str,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    params = {
        "Stations": station_id,
        "SensorNums": 3,
        "dur_code": "D",
        "Start": start_date,
        "End": end_date,
    }
    active = session or _session()
    response = active.get(CDEC_CSV_URL, params=params, timeout=60)
    response.raise_for_status()

    frame = pd.read_csv(StringIO(response.text))
    if frame.empty:
        return pd.DataFrame(columns=["date", "station_id", "swe_in"])

    frame["date"] = pd.to_datetime(frame["DATE TIME"], format="%Y%m%d %H%M", errors="coerce").dt.normalize()
    frame["swe_in"] = pd.to_numeric(frame["VALUE"].replace("---", pd.NA), errors="coerce")
    frame["station_id"] = station_id
    return frame[["date", "station_id", "swe_in"]]


def fetch_gridmet_point_timeseries(
    location_id: str,
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    datasets = {}
    try:
        for key, url in GRIDMET_URLS.items():
            datasets[key] = xr.open_dataset(url)

        pr = (
            datasets["pr"]["precipitation_amount"]
            .sel(lon=lon, lat=lat, method="nearest")
            .sel(day=slice(start_date, end_date))
            .to_dataframe()
            .reset_index()[["day", "precipitation_amount"]]
        )
        tmmn = (
            datasets["tmmn"]["daily_minimum_temperature"]
            .sel(lon=lon, lat=lat, method="nearest")
            .sel(day=slice(start_date, end_date))
            .to_dataframe()
            .reset_index()[["day", "daily_minimum_temperature"]]
        )
        tmmx = (
            datasets["tmmx"]["daily_maximum_temperature"]
            .sel(lon=lon, lat=lat, method="nearest")
            .sel(day=slice(start_date, end_date))
            .to_dataframe()
            .reset_index()[["day", "daily_maximum_temperature"]]
        )
    finally:
        for dataset in datasets.values():
            dataset.close()

    frame = pr.merge(tmmn, on="day", how="inner").merge(tmmx, on="day", how="inner")
    frame["date"] = pd.to_datetime(frame["day"]).dt.normalize()
    frame["location_id"] = location_id
    frame["precip_mm"] = pd.to_numeric(frame["precipitation_amount"], errors="coerce")
    frame["tmin_c"] = pd.to_numeric(frame["daily_minimum_temperature"], errors="coerce") - 273.15
    frame["tmax_c"] = pd.to_numeric(frame["daily_maximum_temperature"], errors="coerce") - 273.15
    frame["tmean_c"] = (frame["tmin_c"] + frame["tmax_c"]) / 2.0
    return frame[["date", "location_id", "precip_mm", "tmin_c", "tmax_c", "tmean_c"]]


def _write_csv(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def download_all_data(settings: dict) -> dict[str, Path]:
    paths = settings["paths"]
    raw_dir = ensure_dir(paths["raw_dir"])
    gauge_map = load_gauge_station_map(paths["gauge_station_map"])
    start_date = settings["study_period"]["start_date"]
    end_date = settings["study_period"]["end_date"]
    force_refresh = settings["runtime"].get("force_refresh", False)

    streamflow_path = raw_dir / "daily_streamflow.csv"
    swe_path = raw_dir / "daily_swe.csv"
    met_path = raw_dir / "daily_gridmet.csv"

    session = _session()

    if force_refresh or not streamflow_path.exists():
        print("Downloading daily USGS streamflow...")
        streamflow_frames = [
            fetch_usgs_daily_streamflow(row.gauge_id, start_date, end_date, session=session)
            for row in gauge_map.itertuples(index=False)
        ]
        _write_csv(pd.concat(streamflow_frames, ignore_index=True), streamflow_path)
        print(f"Saved streamflow to {streamflow_path}")
    else:
        print(f"Using cached streamflow: {streamflow_path}")

    if force_refresh or not swe_path.exists():
        print("Downloading daily CDEC SWE...")
        station_ids = sorted(
            {
                station_id
                for station_id in gauge_map["primary_snow_station_id"].dropna().tolist()
                + gauge_map["secondary_snow_station_id"].dropna().tolist()
            }
        )
        swe_frames = [
            fetch_cdec_daily_swe(station_id, start_date, end_date, session=session) for station_id in station_ids
        ]
        _write_csv(pd.concat(swe_frames, ignore_index=True), swe_path)
        print(f"Saved SWE to {swe_path}")
    else:
        print(f"Using cached SWE: {swe_path}")

    if force_refresh or not met_path.exists():
        print("Downloading daily gridMET point meteorology...")
        met_frames = [
            fetch_gridmet_point_timeseries(
                location_id=row.gauge_id,
                lat=row.gauge_lat,
                lon=row.gauge_lon,
                start_date=start_date,
                end_date=end_date,
            )
            for row in gauge_map.itertuples(index=False)
        ]
        _write_csv(pd.concat(met_frames, ignore_index=True), met_path)
        print(f"Saved meteorology to {met_path}")
    else:
        print(f"Using cached meteorology: {met_path}")

    return {"daily_streamflow": streamflow_path, "daily_swe": swe_path, "daily_gridmet": met_path}
