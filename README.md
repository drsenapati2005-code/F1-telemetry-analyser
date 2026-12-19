# F1 Telemetry Analyser

A Python-based Formula 1 telemetry data engineering and analysis project. Loads two drivers' fastest laps from local CSV cache, FastF1, or an offline synthetic CSV fallback, cleans and aligns the telemetry on a shared distance grid, computes lap/sector deltas, and renders comparison charts to `data/`.

## Architecture

```text
F1 telemetry analyser/
├── AGENTS.md           # Project coding rules and layout conventions
├── requirements.txt    # Python dependencies (pandas, numpy, matplotlib, streamlit, fastf1)
├── main.py             # CLI entry point and reporting pipeline
├── app.py              # Interactive Streamlit dashboard
├── .github/workflows/
│   └── tests.yml       # CI workflow running unittest on push/PR to main
├── src/
│   ├── loader.py       # Cache, FastF1 session loader, and offline CSV fallback
│   ├── processor.py    # Cleaning, distance resampling, delta, & braking-zone analysis
│   └── visualizer.py   # Headless Matplotlib chart generation into data/
├── data/               # Local telemetry CSV cache, sample CSV, and output PNGs
└── tests/              # Unit and end-to-end verification tests
```

### Data Flow

1. **Load (`src/loader.py`)**: Checks `data/raw/<year>_<event>_<session>/` CSV + JSON sidecars first; otherwise loads a FastF1 session once for both drivers (`FP1`–`FP3`, `Q`, `SQ`, `SS`, `S`, `R` supported), or falls back cleanly to deterministic offline sample telemetry while ensuring `data/sample_telemetry.csv` exists.
2. **Process (`src/processor.py`)**: Cleans channels (`distance`, `speed`, `throttle`, `brake`, `rpm`, `gear`, `drs`, and optional `X`/`Y`), calculates pre-resampling peak speeds, aligns both laps to a shared distance grid, and integrates cumulative time deltas (`dt = ds / v`).
3. **Visualize (`src/visualizer.py`)**: Renders PNG charts to `data/` (or `--output-dir`) using Matplotlib's `Agg` backend.

## Setup

Use a standard Windows CPython interpreter (such as the configured `venv\Scripts\python.exe` backed by CPython 3.14 `[MSC v.1944]`—avoid MSYS2 `mingw` Python, which lacks prebuilt `numpy`/`pandas` wheels on PyPI):

```powershell
# Install dependencies into the project virtual environment
venv\Scripts\python.exe -m pip install -r requirements.txt
```

## CLI Usage

Run with default settings (`2024 Silverstone Q`, `VER` vs `HAM`):

```powershell
venv\Scripts\python.exe main.py
```

Force offline sample-CSV fallback without touching FastF1:

```powershell
venv\Scripts\python.exe main.py --offline
```

Compare custom drivers, sessions, or Grands Prix:

```powershell
venv\Scripts\python.exe main.py --year 2024 --gp Monaco --session Q --d1 VER --d2 LEC
venv\Scripts\python.exe main.py --year 2024 --gp Austria --session SQ --d1 NOR --d2 PIA --offline
venv\Scripts\python.exe main.py --year 2024 --gp Silverstone --session FP1 --d1 VER --d2 HAM --no-cache --offline
```

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--year` | `2024` | F1 championship season |
| `--gp` (`--event`) | `Silverstone` | Grand Prix / event name |
| `--session` | `Q` | Session code (`Q`, `R`, `FP1`–`FP3`, `SQ`, `SS`, `S`, or long names) |
| `--d1` (`--driver-a`) | `VER` | First driver code |
| `--d2` (`--driver-b`) | `HAM` | Second driver code |
| `--samples` | `600` | Aligned distance grid samples |
| `--no-cache` | `False` | Bypass local `data/raw/` CSV cache |
| `--offline` | `False` | Skip FastF1 and use offline sample telemetry |
| `--output-dir` | `data/` | Output directory for generated PNG charts |

## Running Tests

```powershell
venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Interactive Dashboard (Streamlit)

Launch the Streamlit dashboard to explore KPI summaries, braking-zone & apex comparisons, and tabbed telemetry charts interactively:

```powershell
venv\Scripts\python.exe -m streamlit run app.py
```

Sidebar controls include Season Year, Grand Prix, Session, Driver 1, Driver 2, Distance Samples, Local Cache toggle, and **Offline Demo Mode**.

## Generated Charts

Running `main.py` writes the following charts inside `data/` (note: `track_dominance.png` is generated whenever `X` and `Y` circuit coordinates are present in the loaded telemetry):

- [Speed Trace](data/speed_trace.png)
- [Throttle & Brake](data/throttle_brake.png)
- [Cumulative Lap Delta](data/lap_delta.png)
- [Sector Comparison](data/sector_times.png)
- [Speed & Gear Trace (`nGear`)](data/gear_trace.png)
- Track Dominance Map (`data/track_dominance.png`, generated when `X` and `Y` columns are present)

### Chart Previews

![Speed Trace](data/speed_trace.png)

![Throttle and Brake](data/throttle_brake.png)

![Cumulative Lap Delta](data/lap_delta.png)

![Sector Comparison](data/sector_times.png)

![Speed and Gear Trace](data/gear_trace.png)
