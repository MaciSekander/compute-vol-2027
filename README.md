# Compute Volatility 2027

A quantitative research notebook on GPU rental price volatility, forward pricing and the supply-demand balance for 2027. The analysis uses a fixed data snapshot dated December 22, 2026 and covers NVIDIA H100, H200, B200 and B300 GPUs.

## Read the research

- [GPU Rent Volatility 2027 — Jupyter notebook](gpu_rent_volatility_2027.ipynb)
- [Model implementation](cvol.py)
- [Input datasets](data/)
- [Charts](figures/) and [model outputs](out/)

## Research methodology

- Estimate historical annualized volatility across multiple return horizons, including moving-block bootstrap intervals.
- Infer monthly and quarterly volatility from observed market price ranges under a lognormal approximation.
- Analyze forward curves, token demand, caching and inference efficiency, and energized capacity.
- Simulate GPU rental outcomes using uncertainty over demand, capacity, price elasticity, delays and hardware-generation discounts.
- Compare modeled rent ranges with market-implied ranges and workload-specific inference benchmarks.

## Reproduce locally

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab gpu_rent_volatility_2027.ipynb
```

Run all notebook cells from the repository root to reproduce the analysis from the included data snapshot. To rebuild the notebook source, run `python build_nb.py` before executing it.

## Repository structure

| Path | Contents |
| --- | --- |
| `gpu_rent_volatility_2027.ipynb` | Research narrative, analysis code, tables and figures |
| `cvol.py` | Quantitative model and estimation utilities |
| `build_nb.py` | Notebook generator |
| `data/` | Input data and benchmark exports |
| `out/` | Serialized research results |
| `figures/` | Exported charts |
| `docs/index.html` | Browser-readable notebook export |

## Interpretation and limitations

The forecasts are conditional on modeled assumptions, and hardware-specific price views are inputs, not independently discovered predictions. Historical volatility depends on the index and measurement horizon. Implied estimates rely on potentially thin markets and distributional approximations. This is a research snapshot, not a live market feed or trading recommendation. See the notebook for source attributions, methodology and qualifications.
