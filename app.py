"""Interactive Streamlit dashboard for the F1 Telemetry Analyser."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.loader import DATA_DIR, load_driver_pair
from src.processor import (
    ComparisonResult,
    analyze_braking_zones,
    compare_drivers,
    format_lap_time,
)
from src.visualizer import plot_all

CHART_TITLES = {
    "speed": "Speed Trace",
    "throttle_brake": "Throttle & Brake",
    "lap_delta": "Lap Delta",
    "sectors": "Sector Times",
    "gear": "Gear Trace",
    "track_dominance": "Track Dominance",
}

SESSION_OPTIONS = ["Q", "R", "FP1", "FP2", "FP3", "SQ", "SS", "S"]


@st.cache_data(show_spinner="Loading telemetry and rendering charts...")
def run_dashboard_analysis(
    year: int,
    gp: str,
    session: str,
    d1: str,
    d2: str,
    samples: int,
    use_cache: bool,
    offline: bool,
) -> tuple[ComparisonResult, dict[str, str], str, str]:
    """Load telemetry, compute comparison metrics, and render chart PNGs."""
    lap_a, lap_b = load_driver_pair(
        year=year,
        event=gp,
        session=session,
        driver_a=d1,
        driver_b=d2,
        use_cache=use_cache,
        offline=offline,
    )
    result = compare_drivers(lap_a, lap_b, samples=samples)
    charts = plot_all(result, DATA_DIR)
    chart_paths = {key: str(path) for key, path in charts.items()}
    source_a = str(lap_a.meta.get("source", "unknown"))
    source_b = str(lap_b.meta.get("source", "unknown"))
    return result, chart_paths, source_a, source_b


def format_braking_table(result: ComparisonResult, zones: pd.DataFrame) -> pd.DataFrame:
    """Format braking-zone comparison metrics for dashboard display."""
    if zones.empty:
        return zones

    return pd.DataFrame(
        {
            "Zone": [f"Z{int(z)}" for z in zones["zone"]],
            "Apex (m)": zones["apex_distance_m"].round(1),
            f"{result.driver_a} Brake Start (m)": zones["brake_start_a"].round(1),
            f"{result.driver_b} Brake Start (m)": zones["brake_start_b"].round(1),
            "Brake Delta (m)": zones["brake_start_delta_m"].round(1),
            f"{result.driver_a} Min Speed (km/h)": zones["min_speed_a"].round(1),
            f"{result.driver_b} Min Speed (km/h)": zones["min_speed_b"].round(1),
            "Min Speed Delta (km/h)": zones["min_speed_delta"].round(1),
        }
    )


def render_dashboard() -> None:
    """Render sidebar controls, KPI cards, tabbed charts, and braking analysis."""
    st.set_page_config(page_title="F1 Telemetry Analyser", layout="wide")
    st.title("F1 Telemetry Analyser")

    with st.sidebar:
        st.header("Session Controls")
        year = int(
            st.number_input("Season Year", min_value=2018, max_value=2030, value=2024, step=1)
        )
        gp = st.text_input("Grand Prix", value="Silverstone").strip()
        session = st.selectbox("Session", options=SESSION_OPTIONS, index=0)
        d1 = st.text_input("Driver 1", value="VER").strip().upper()
        d2 = st.text_input("Driver 2", value="HAM").strip().upper()
        samples = int(
            st.slider("Aligned Distance Samples", min_value=200, max_value=1200, value=600, step=50)
        )
        offline = st.checkbox(
            "Offline Demo Mode",
            value=False,
            help="Force offline synthetic sample telemetry instead of querying FastF1.",
        )
        use_cache = st.checkbox("Use Local Cache", value=True)

    if not gp or not d1 or not d2:
        st.warning("Please enter a Grand Prix and both driver codes in the sidebar.")
        return

    try:
        result, chart_paths, source_a, source_b = run_dashboard_analysis(
            year=year,
            gp=gp,
            session=session,
            d1=d1,
            d2=d2,
            samples=samples,
            use_cache=use_cache,
            offline=offline,
        )
    except Exception as exc:
        st.error(f"Failed to load telemetry comparison: {exc}")
        return

    st.caption(
        f"{year} {gp} ({session}) · {result.driver_a} vs {result.driver_b} · "
        f"Track length: {result.distance[-1] / 1000.0:.3f} km · "
        f"Data source: {source_a} / {source_b}"
    )

    gap = result.time_difference()
    if abs(gap) < 1e-9:
        gap_value = "0.000s"
        gap_delta = "Dead heat"
    else:
        faster = result.driver_a if gap < 0 else result.driver_b
        gap_value = f"{abs(gap):.3f}s"
        gap_delta = f"{faster} faster"

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric(f"{result.driver_a} Fastest Lap", format_lap_time(result.lap_time_a))
    col2.metric(f"{result.driver_b} Fastest Lap", format_lap_time(result.lap_time_b))
    col3.metric("Lap Time Gap", gap_value, gap_delta)
    col4.metric(
        "Max Speed (km/h)",
        f"{result.summary['max_speed_a']:.1f} vs {result.summary['max_speed_b']:.1f}",
    )
    col5.metric(
        "Full Throttle (%)",
        f"{result.summary['full_throttle_a']:.1f}% vs {result.summary['full_throttle_b']:.1f}%",
    )

    tab_keys = list(chart_paths.keys())
    tabs = st.tabs([CHART_TITLES.get(key, key) for key in tab_keys])
    for tab, key in zip(tabs, tab_keys):
        with tab:
            img_path = Path(chart_paths[key])
            if img_path.exists():
                st.image(str(img_path), width="stretch")

    st.subheader("Braking Zones & Apex Analysis")
    zones = (
        result.braking_zones
        if not result.braking_zones.empty
        else analyze_braking_zones(result)
    )
    if zones.empty:
        st.info("No major braking zones detected for the selected telemetry.")
    else:
        st.dataframe(format_braking_table(result, zones), width="stretch", hide_index=True)


if __name__ == "__main__":
    render_dashboard()
