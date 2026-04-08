# Sierra Flow results report

## Research question

Can a simple weekly temporal model using recent SWE, temperature, precipitation, and recent flow history outperform simpler short-horizon runoff forecasting baselines at a small set of Sierra Nevada gauges?

## Study setup

- Gauges: 3 California Sierra gauges manually paired with nearby CDEC snow stations.
- Resolution: weekly, using weeks ending Sunday.
- Forecast target: weekly streamflow at `t+2` weeks.
- Inputs: recent SWE, weekly precipitation, weekly mean temperature, and recent streamflow lags.
- Main model: pooled gradient boosting regressor with gauge indicators.
- Baselines:
  - climatology
  - persistence
  - SWE-only linear regression
  - flow-only autoregressive linear regression
  - antecedent-conditions linear regression using recent SWE, flow, precipitation, and temperature

## Dataset

The prototype combines three public data sources:

- USGS NWIS daily streamflow for runoff targets
- California CDEC daily snow water equivalent (SWE) for snowpack inputs
- gridMET daily precipitation and temperature for meteorological inputs

The configured study window is `2004-10-01` through `2022-09-30`, which corresponds roughly to water years `2005` through `2022`.

For the standard time-split experiment, the weekly modeling dataset is divided as follows:

- training: roughly water years `2005-2015`
- validation: roughly water years `2016-2018`
- test: roughly water years `2019-2022`

The raw data are first downloaded at daily resolution and saved under `data/raw/`. They are then aggregated to weekly resolution and saved under `data/processed/`.

The final modeling dataset is a pooled weekly table across all three gauges. Each row is one gauge-week, and the table contains:

- weekly streamflow
- weekly gauge-level SWE summaries derived from the paired snow stations
- weekly precipitation
- weekly mean temperature
- lagged versions of those variables over the recent history window
- water-year and week-of-year seasonal indicators
- the forecast target, defined as streamflow `2` weeks ahead by default

This means the project is not training directly on raw daily series. Instead, it trains on a tabular forecasting dataset constructed from weekly aggregates and lagged hydrometeorological features.

## Evaluation design

Two evaluation settings were used.

1. Standard time-split evaluation
   Training uses earlier years, validation uses middle years, and test uses later years for all three gauges.

2. Leave-one-gauge-out evaluation
   The model trains on two gauges and predicts the held-out third gauge. This tests whether learned relationships transfer across basins rather than only across time within the same basin.

Each leave-one-gauge-out split used `1,876` training rows and `938` held-out test rows.

## What one training example looks like

Each row in the modeling dataset represents one gauge-week.

For example, suppose the row date is the week ending `2012-04-08` for gauge `11264500`. That single training example contains:

- the gauge ID
- the week-of-year
- recent weekly SWE values for the previous lag window
- recent weekly precipitation values for the previous lag window
- recent weekly mean temperature values for the previous lag window
- recent weekly streamflow values for the previous lag window
- a running-maximum SWE summary within the water year

The target for that row is not the flow on `2012-04-08` itself. Instead, for the 2-week-ahead experiment, the target is the streamflow at the same gauge on the week ending `2012-04-22`.

So the model is trained on a weekly tabular forecasting dataset, not directly on daily time series. Daily USGS, CDEC, and gridMET inputs are first aggregated to weekly values, and then lagged features are created from those weekly series.

## Main results: time-split test

Overall test performance from `outputs/tables/metrics_overall_h2.csv`:

| Model | RMSE | MAE | R² |
| --- | ---: | ---: | ---: |
| Climatology | 330.69 | 179.15 | 0.393 |
| Persistence | 271.26 | 113.32 | 0.592 |
| SWE-only linear | 369.32 | 214.42 | 0.243 |
| Flow AR linear | 257.69 | 121.13 | 0.631 |
| Antecedent linear | 228.59 | 106.45 | 0.710 |
| Gradient boosting | 196.27 | 84.88 | 0.786 |

Interpretation:

- The pooled gradient boosting model achieved the best overall test performance.
- Relative to the strongest linear baseline, gradient boosting improved RMSE by about `14.1%` over the antecedent linear model.
- Relative to the simpler short-horizon baselines, the improvement was larger: about `23.8%` over the flow autoregressive model and `27.6%` over persistence.
- The SWE-only model was clearly the weakest practical baseline for this short-horizon task.

## Per-gauge results: time-split test

From `outputs/tables/metrics_by_gauge_h2.csv`:

- `11189500`: antecedent linear was slightly better than gradient boosting (`99.0` vs `106.6` RMSE).
- `11264500`: gradient boosting was best (`251.5` RMSE vs `296.2` for antecedent linear).
- `11439500`: gradient boosting was best (`202.4` RMSE vs `243.3` for antecedent linear).

Interpretation:

- The nonlinear model won overall and on 2 of 3 gauges.
- The antecedent linear model remained highly competitive, especially on the South Fork Kern gauge.
- This suggests the gains from nonlinear modeling are real, but not uniform across basins.

## Cross-gauge generalization: leave-one-gauge-out

Overall leave-one-gauge-out performance from `outputs/tables/metrics_overall_logo_h2.csv`:

| Model | RMSE | MAE | R² |
| --- | ---: | ---: | ---: |
| Climatology | 522.48 | 326.91 | -0.060 |
| Persistence | 316.29 | 137.69 | 0.612 |
| SWE-only linear | 419.59 | 245.40 | 0.317 |
| Flow AR linear | 300.88 | 146.97 | 0.649 |
| Antecedent linear | 269.63 | 130.25 | 0.718 |
| Gradient boosting | 276.10 | 127.78 | 0.704 |

Interpretation:

- In the stricter cross-gauge setting, antecedent linear slightly outperformed gradient boosting overall.
- The difference was modest, but the ranking reversal matters.
- This suggests that part of the pooled time-split advantage of gradient boosting comes from learning gauge-specific nonlinear structure that does not transfer perfectly to a new basin.

Per-gauge leave-one-gauge-out results from `outputs/tables/metrics_by_gauge_logo_h2.csv`:

- `11189500`: antecedent linear beat gradient boosting (`110.1` vs `117.7` RMSE).
- `11264500`: gradient boosting was slightly better (`309.3` vs `315.8` RMSE).
- `11439500`: antecedent linear beat gradient boosting (`326.0` vs `345.2` RMSE).

Interpretation:

- Under cross-gauge transfer, antecedent linear won on 2 of 3 gauges.
- Gradient boosting remained competitive, but its advantage was not robust across held-out basins.

## Overall conclusion

The prototype supports two main conclusions.

1. Multimodal antecedent information matters.
   Models that use recent SWE, flow, precipitation, and temperature clearly outperform climatology, persistence, and SWE-only baselines.

2. Nonlinear boosting helps most in the within-gauge time-split setting.
   Gradient boosting was best overall when historical data from each gauge were available in training, but a simpler antecedent linear model generalized slightly better in leave-one-gauge-out evaluation.

This means the strongest defensible claim is not that a simple tree model decisively outperforms all existing hydrologic benchmarks. Rather, the v1 prototype shows that:

- recent multimodal hydrometeorological history improves short-horizon runoff prediction relative to simple baselines
- nonlinear models can add skill within known gauges
- simpler linear antecedent models may generalize more robustly across basins when only a few gauges are available

## Figures

### Figure 1: Core model comparison on the standard time-split test set

File: `outputs/figures/metric_comparison_core_h2.png`

![Core model comparison](../outputs/figures/metric_comparison_core_h2.png)

RMSE comparison for the core 2-week-ahead forecasting models on the standard time-split test set. The pooled gradient boosting model achieved the lowest RMSE, outperforming persistence, a flow-only autoregressive linear model, and an antecedent-conditions linear regression.

### Figure 2: Relative RMSE in leave-one-gauge-out evaluation

File: `outputs/figures/relative_rmse_logo_core_h2.png`

![Relative RMSE in leave-one-gauge-out evaluation](../outputs/figures/relative_rmse_logo_core_h2.png)

Relative RMSE of the core models in leave-one-gauge-out evaluation, normalized by the antecedent linear baseline. Values below 1 indicate improvement over the antecedent linear model. In this stricter cross-gauge setting, gradient boosting remained competitive but did not outperform the antecedent linear baseline overall, suggesting that some of its advantage in the standard time-split evaluation is gauge-specific.

### Figure 3: Example test-set timeseries forecast

File: `outputs/figures/test_timeseries_h2_11264500.png`

![Example test-set timeseries forecast](../outputs/figures/test_timeseries_h2_11264500.png)

Observed and predicted 2-week-ahead weekly streamflow for gauge `11264500` on the test period. The figure provides a qualitative example of forecast behavior, showing how well the model captures the timing and magnitude of weekly runoff fluctuations relative to simpler baselines.

## Limitations

- Only 3 gauges were used, so cross-basin conclusions are preliminary.
- Gauge-to-snow-station matching is manual and approximate.
- gridMET is sampled at gauge coordinates instead of basin-averaged.
- The pooled model includes gauge identity, which likely helps within-gauge forecasting.
- Leave-one-gauge-out is a stronger test than the original split, but it is still not a true ungauged-basin experiment because recent observed flow at the held-out gauge is available at prediction time.

## TLDR takeaway

> In a three-gauge Sierra Nevada prototype, a pooled weekly gradient boosting model achieved the best 2-week-ahead runoff forecasts in a standard time-split evaluation, but a simpler antecedent-conditions linear regression generalized slightly better in leave-one-gauge-out testing. The results suggest that recent SWE, streamflow, precipitation, and temperature contain substantial predictive value, while also showing that some of the nonlinear model's gain is gauge-specific rather than fully transferable across basins.
