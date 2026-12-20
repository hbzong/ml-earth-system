# WeatherBench 2: A benchmark for the next generation of data-driven global weather models


## One-sentence summary

WeatherBench 2 gives researchers a common framework for comparing global forecasts out to 14 days and shows how the choice of lead time, metric, and verification data can change which model appears most skillful.

## Problem and motivation

The original WeatherBench used relatively coarse grids and a limited set of scores. As machine learning models began competing with operational numerical weather prediction systems, researchers needed a fair way to compare forecasts made at different resolutions and initialized from different atmospheric analyses. A central challenge is that smoothing a forecast can reduce average error while weakening the storms and fronts that users care about.

## Method

The authors use conservative remapping to bring forecasts and reference fields onto a common 1.5° grid. They weight errors by grid-cell area and use a climatological mask to account for pressure levels that lie below ground over high terrain.

For most deterministic forecasts, the main measure of accuracy is root mean square error (RMSE). For 24-hour precipitation, the authors use SEEPS, a score that distinguishes between dry conditions, light rain and heavy rain, taking local climatology into account.

For ensembles, the continuous ranked probability score (CRPS) measures how well the forecast distribution agrees with the verifying value. The spread–skill ratio addresses a related question. Across many forecasts, does the spread among ensemble members reflect the size of the errors in the ensemble mean?

## Data and training

WB2 standardizes how forecasts are evaluated. The models differ in how they were trained. GraphCast, for instance, was trained on ERA5 reanalysis from 1979 through 2019. Its operational variant was subsequently fine-tuned on initial conditions from ECMWF’s IFS.

The evaluation covers forecasts initialized at 00 and 12 UTC throughout 2020, so the last few forecasts extend into 2021. The baselines include climatology, persistence, ERA5 forecasts, the high-resolution deterministic IFS forecast and the IFS ensemble (ENS).

The choice of reference matters, particularly at short lead times. Verifying IFS forecasts against ERA5 would assign them an error before the forecast had even begun. The authors therefore verify IFS forecasts against operational analyses and ERA5-initialized forecasts against ERA5. For precipitation, they use ERA5 throughout.

## Results and evaluation

The comparison I found most revealing was between GraphCast and the IFS ensemble mean. For temperature at 850 hPa, GraphCast still had a slight edge on day 5. By day 7, the ensemble mean had pulled ahead, even though GraphCast continued to outperform HRES.

*Global RMSE for temperature at 850 hPa, in kelvin (Figure 1). Bold values indicate the lowest error among the three forecasts.*

| Forecast | Day 3 | Day 5 | Day 7 | Day 10 |
| --- | ---: | ---: | ---: | ---: |
| IFS HRES | 1.15 | 1.79 | 2.59 | 3.59 |
| GraphCast | **0.93** | **1.53** | 2.29 | 3.30 |
| IFS ENS mean | 1.09 | 1.59 | **2.14** | **2.77** |

Across variables, the leading deterministic data-driven models generally retained their advantage over the ensemble mean for three to six days. For probabilistic forecasts of upper-air variables, NeuralGCM ENS and IFS ENS had similar CRPS values. By the end of the second week, both were approaching the skill of probabilistic climatology, although some variables still showed a modest advantage (Figure 6).

The rainfall results bring the opening example into focus. HRES ranked first on SEEPS, but the ranking reversed when the authors used RMSE, which favored smoother forecasts such as the ensemble mean.

Hurricane Laura illustrates a different problem. GraphCast and Pangu-Weather captured the broad track of the hurricane but underestimated its intensity. NeuralGCM performed about as well as HRES on this occasion (Figure S10).

## Strengths

The figure I'd come back to is Figure 10. In three of the four fields shown, the AI models lose much of their small-scale variability between six hours and day 3. The behavior of 500 hPa geopotential is strikingly different. Here, the AI models tend to show more small-scale energy than ERA5, particularly at longer lead times. A blanket description of these forecasts as "too smooth" would miss that distinction.

## Limitations / open questions

A single year is a thin basis for judging performance on rare events. I’d want to know how often the discrepancy between track and intensity seen in Hurricane Laura recurs across several hurricane seasons.

