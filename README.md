# Sierra Flow demo

Minimal local prototype for weekly Sierra Nevada snowpack-to-runoff prediction at three California gauges.

## What this does

- downloads daily USGS streamflow for 3 hand-selected Sierra gauges
- downloads daily SWE from CDEC for 3 paired snow stations
- samples daily gridMET precipitation and temperature at gauge coordinates
- aggregates everything to weekly resolution
- builds lagged forecasting features
- compares a pooled gradient-boosting model against literature-style short-horizon baselines
- writes reproducible tables and a few figures under `outputs/`

## Project layout

```text
configs/
data/
demo/
outputs/
src/
```

Key files:

- `configs/gauge_station_map.yaml`: manual gauge/snow-station mapping
- `configs/default.yaml`: study window, lags, horizons, and split dates
- `demo/run_demo.py`: end-to-end entrypoint
- `demo/gauge_selection_summary.md`: short selection rationale
- `demo/project_report.md`: short report-style summary

## Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Run

```bash
python demo/run_demo.py --config configs/default.yaml
```

Or:

```bash
make demo
```

## Data sources

- USGS NWIS daily discharge via `https://waterservices.usgs.gov/nwis/dv/`
- California CDEC daily SWE via `https://cdec.water.ca.gov/dynamicapp/req/CSVDataServlet`
- gridMET daily precipitation and temperature via the Northwest Knowledge Network THREDDS OPeNDAP catalog

## Gauge selection

This v1 intentionally hardcodes a small, interpretable set of pairings rather than automating basin delineation.

- `11264500`: Merced River at Happy Isles Bridge near Yosemite -> `DAN` (Dana Meadows)
- `11439500`: South Fork American River near Kyburz -> `CAP` (Caples Lake), backup `BKL` (Blue Lakes)
- `11189500`: South Fork Kern River near Onyx -> `CSV` (Casa Vieja Meadows)

See `demo/gauge_selection_summary.md` for candidate notes and caveats.

## Modeling choices

- Weekly frequency: `W-SUN`
- Default lag window: 8 weeks
- Default forecast horizon: 2 weeks ahead
- Optional second horizon: 4 weeks ahead
- Time split: train / validation / test by date, never shuffled

Baselines in the standard time-split evaluation:

1. Climatology by gauge and week-of-year
2. Persistence baseline using the most recent observed weekly flow
3. SWE-only linear regression using current weekly SWE
4. Flow-only autoregressive linear regression using recent streamflow lags
5. Antecedent-conditions linear regression using recent SWE, streamflow, precipitation, temperature, and week-of-year

Main model:

- pooled `GradientBoostingRegressor` on lagged SWE, precipitation, temperature, streamflow, and SWE-summary features

Additional robustness check:

- leave-one-gauge-out evaluation, where the model trains on two gauges and predicts the held-out third gauge

## Important assumptions and caveats

- The gauge/station pairings are plausible and explicit, not hydrologically exact.
- gridMET is sampled at gauge points rather than basin-averaged.
- The simple SWE-only baseline is intentionally weak and is retained as a low bar rather than as the primary literature benchmark.
- Upstream regulation and diversions may affect some gauges, especially the South Fork American setup.
- The prototype study window is restricted to water years 2005-2022 for simplicity.

## Intermediate data products

The pipeline writes cached CSVs so repeat runs do not re-download unless `runtime.force_refresh: true` is set in config.

- `data/raw/daily_streamflow.csv`
- `data/raw/daily_swe.csv`
- `data/raw/daily_gridmet.csv`
- `data/processed/weekly_streamflow.csv`
- `data/processed/weekly_swe.csv`
- `data/processed/weekly_meteorology.csv`
- `data/processed/weekly_gauge_swe.csv`
- `data/processed/modeling_dataset.csv`
- `outputs/tables/metrics_overall_logo_h2.csv`
- `outputs/tables/metrics_by_gauge_logo_h2.csv`
- `outputs/tables/logo_split_summary_h2.csv`

Additional figures:

- `outputs/figures/metric_comparison_core_h2.png`
- `outputs/figures/relative_rmse_core_h2.png`
- `outputs/figures/logo_timeseries_h2_<gauge>.png`
- `outputs/figures/metric_comparison_logo_core_h2.png`
- `outputs/figures/relative_rmse_logo_core_h2.png`

## Next sensible extensions

- replace point-sampled gridMET with basin-averaged meteorology
- add a high-flow subset evaluation
- compare warm years versus normal years
- add a second model such as random forest or a small LSTM
