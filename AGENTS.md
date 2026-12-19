# F1 Telemetry Analyser — Agent Rules (`AGENTS.md`)

## 1. Project Overview

A Python-based Formula 1 telemetry data engineering and analysis project.
Goals: load session/lap telemetry data, clean and store it locally, compute key performance metrics (lap deltas, speed traces, braking/throttle profiles, sector times), and generate clear visualizations.

## 2. Tech Stack & Environment

- **Language:** Python 3.x (pure Python)
- **Core Libraries:** `pandas`, `numpy`, `matplotlib` (and `fastf1` if pulling live/historical F1 telemetry)
- **Storage:** Local `.csv` / `.json` cache inside `data/` (never commit large raw cache files to Git)
- **Code Style:** PEP 8, clear variable names, type hints on functions, short docstrings

## 3. Folder Structure

Keep all files organized as follows:

```text
F1 telemetry analyser/
├── AGENTS.md           # Shared rules for all AI extensions
├── requirements.txt    # Python dependencies
├── .gitignore          # Ignore venv/, __pycache__/, data/raw/, cache/
├── data/               # Local telemetry datasets and cache
├── src/
│   ├── loader.py       # Data loading & caching functions
│   ├── processor.py    # Cleaning, alignment, and delta calculations
│   └── visualizer.py   # Matplotlib plots (speed, throttle, brake, lap delta)
├── main.py             # Entry point to run the analyser
└── tests/              # Quick unit tests / verification scripts
```
