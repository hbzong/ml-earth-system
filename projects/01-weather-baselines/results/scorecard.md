# Phase 1 scorecard — ERA5 5.625°, test year 2018

Generated 2026-12-29 at commit `6e252b7`.

Latitude-weighted RMSE and ACC (WeatherBench 2 definitions); ACC anomalies are
relative to the 1979–2015 day-of-year × hour-of-day climatology.

## z500

**RMSE**

| model | day 1 | day 3 | day 5 | day 7 | day 10 |
|---|---:|---:|---:|---:|---:|
| persistence | 570 | 905 | 996 | 1040 | 1076 |
| climatology | 801 | 801 | 801 | 802 | 802 |

**ACC**

| model | day 1 | day 3 | day 5 | day 7 | day 10 |
|---|---:|---:|---:|---:|---:|
| persistence | 0.742 | 0.357 | 0.226 | 0.163 | 0.111 |
| climatology | n/a | n/a | n/a | n/a | n/a |

## t850

**RMSE**

| model | day 1 | day 3 | day 5 | day 7 | day 10 |
|---|---:|---:|---:|---:|---:|
| persistence | 2.70 | 3.90 | 4.16 | 4.31 | 4.43 |
| climatology | 3.26 | 3.26 | 3.25 | 3.25 | 3.25 |

**ACC**

| model | day 1 | day 3 | day 5 | day 7 | day 10 |
|---|---:|---:|---:|---:|---:|
| persistence | 0.651 | 0.276 | 0.183 | 0.131 | 0.093 |
| climatology | n/a | n/a | n/a | n/a | n/a |

## t2m

**RMSE**

| model | day 1 | day 3 | day 5 | day 7 | day 10 |
|---|---:|---:|---:|---:|---:|
| persistence | 1.74 | 2.60 | 2.87 | 3.05 | 3.22 |
| climatology | 2.43 | 2.43 | 2.42 | 2.42 | 2.42 |

**ACC**

| model | day 1 | day 3 | day 5 | day 7 | day 10 |
|---|---:|---:|---:|---:|---:|
| persistence | 0.737 | 0.422 | 0.312 | 0.242 | 0.186 |
| climatology | n/a | n/a | n/a | n/a | n/a |

Initialisations per model — persistence: 730, climatology: 730.

`n/a`: ACC is undefined for a forecast with zero anomaly everywhere (the climatology baseline).
