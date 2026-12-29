# ml-earth-system

ML for weather, climate and ocean: reproducing AI forecast models and building emulators on
unstructured ocean meshes.

A personal learning and portfolio repo that follows a 12-week plan:

| Phase | Weeks | Focus |
|-------|-------|-------|
| 1 (current) | 1–4 | Deterministic AI weather models on coarse ERA5: baselines → UNet → mini-GraphCast GNN with rollout training |
| 2 | 5–8 | Probabilistic models (diffusion ensembles), CRPS, extremes, multi-GPU training |
| 3 | 9–12 | Graph-partition-tree ocean emulator on public NOAA STOFS data |

## Layout

```
src/earthml/          reusable library (data, metrics, models, training, viz)
projects/01-weather-baselines/   Phase 1 experiments: configs, train.py, evaluate.py, results
notes/                paper notes (see notes/README.md)
tests/                unit tests on small synthetic fields
```

## Data

WeatherBench 2 ERA5 at 5.625° (64×32), 6-hourly, read anonymously from the public GCS zarr
store. Phase 1 variables: Z500, T850, T2m. Splits: train 1979–2015, val 2016–2017, test 2018.
Set `EARTHML_DATA_DIR` to choose a local cache directory (default `./data/`).

## Quick start

```bash
pip install -e ".[dev]"
pytest -q
python projects/01-weather-baselines/evaluate.py --config projects/01-weather-baselines/configs/baselines.yaml
python projects/01-weather-baselines/train.py --config projects/01-weather-baselines/configs/unet.yaml
```

Results go to `projects/01-weather-baselines/results/scorecard.md`.
