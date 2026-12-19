"""Cleaning, alignment and delta calculations for F1 telemetry comparisons."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.loader import (
    REQUIRED_COLUMNS,
    TELEMETRY_COLUMNS,
    TelemetryData,
    coerce_numeric_channel,
)

logger = logging.getLogger(__name__)


def clean_telemetry(
    telemetry: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Return a sorted, gap-free, in-range copy of a telemetry frame.

    Steps: keep known channels, drop rows without distance or speed, sort by
    distance, drop duplicate distance samples, interpolate remaining gaps and
    clip each channel to its physically valid range.
    """
    cols = columns or TELEMETRY_COLUMNS
    alias_map = {"nGear": "gear", "x": "X", "y": "Y"}
    source = telemetry.rename(
        columns={
            src: dst
            for src, dst in alias_map.items()
            if src in telemetry.columns and dst not in telemetry.columns
        }
    )

    missing = [c for c in REQUIRED_COLUMNS if c not in source.columns]
    if missing:
        raise ValueError(f"Telemetry is missing required columns: {missing}")

    present = [c for c in cols if c in source.columns]
    cleaned = source[present].copy()

    for column in present:
        cleaned[column] = coerce_numeric_channel(cleaned[column])

    cleaned = cleaned.dropna(subset=["distance", "speed"])
    cleaned = cleaned.sort_values("distance")
    cleaned = cleaned.drop_duplicates(subset="distance", keep="first")

    # Fill small gaps channel by channel; brake is a 0/1 flag in FastF1 data.
    cleaned = cleaned.interpolate(method="linear", limit_direction="both")
    cleaned = cleaned.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)

    cleaned["distance"] = cleaned["distance"].clip(lower=0.0)
    cleaned["speed"] = cleaned["speed"].clip(lower=0.0, upper=400.0)
    cleaned["throttle"] = cleaned["throttle"].clip(lower=0.0, upper=100.0)
    cleaned["brake"] = cleaned["brake"].clip(lower=0.0, upper=1.0)
    if "gear" in cleaned.columns:
        cleaned["gear"] = cleaned["gear"].clip(lower=0.0, upper=8.0).round()
    if "rpm" in cleaned.columns:
        cleaned["rpm"] = cleaned["rpm"].clip(lower=0.0, upper=15000.0)

    if len(cleaned) < 2:
        raise ValueError("Telemetry needs at least two valid samples after cleaning")

    return cleaned


def resample_telemetry(
    telemetry: pd.DataFrame,
    grid: np.ndarray,
) -> pd.DataFrame:
    """Interpolate every channel onto a shared distance grid."""
    result = pd.DataFrame({"distance": grid})
    for column in telemetry.columns:
        if column == "distance":
            continue
        result[column] = np.interp(
            grid,
            telemetry["distance"].to_numpy(),
            telemetry[column].to_numpy(),
        )
    return result


def align_pair(
    first: pd.DataFrame,
    second: pd.DataFrame,
    samples: int = 600,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Align two laps onto a common distance grid up to the shorter lap length."""
    if samples < 2:
        raise ValueError("samples must be at least 2 to align telemetry")
    common_length = float(min(first["distance"].max(), second["distance"].max()))
    if common_length <= 0:
        raise ValueError("Lap distance must be positive to align telemetry")
    grid = np.linspace(0.0, common_length, samples)
    return resample_telemetry(first, grid), resample_telemetry(second, grid), grid


def _cumulative_time(telemetry: pd.DataFrame) -> np.ndarray:
    """Integrate dt = ds / v over the lap to get elapsed time at each sample."""
    distance = telemetry["distance"].to_numpy(dtype=float)
    if len(distance) < 2:
        raise ValueError("Telemetry needs at least two samples to integrate time")
    speed_ms = np.maximum(telemetry["speed"].to_numpy(dtype=float) / 3.6, 1.0)
    ds = np.diff(distance)
    inv_v = 1.0 / speed_ms
    dt = 0.5 * (inv_v[:-1] + inv_v[1:]) * ds
    return np.concatenate(([0.0], np.cumsum(dt)))


def compute_time_delta(
    first: pd.DataFrame,
    second: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cumulative elapsed times and the running delta (first - second).

    Negative delta means the first lap is ahead (quicker) at that distance.
    """
    time_a = _cumulative_time(first)
    time_b = _cumulative_time(second)
    return time_a, time_a - time_b


def sector_comparison(
    driver_a: TelemetryData,
    driver_b: TelemetryData,
) -> pd.DataFrame:
    """Build a per-sector comparison table for two drivers."""
    rows = []
    for sector in ("sector1", "sector2", "sector3"):
        time_a = float(driver_a.sectors.get(sector, np.nan))
        time_b = float(driver_b.sectors.get(sector, np.nan))
        rows.append(
            {
                "sector": sector,
                driver_a.driver: time_a,
                driver_b.driver: time_b,
                "delta": time_a - time_b,
            }
        )
    return pd.DataFrame(rows)


@dataclass
class ComparisonResult:
    """Everything needed to report and plot a two-driver comparison."""

    driver_a: str
    driver_b: str
    distance: np.ndarray
    lap_a: pd.DataFrame
    lap_b: pd.DataFrame
    time_a: np.ndarray
    time_b: np.ndarray
    delta: np.ndarray
    lap_time_a: float
    lap_time_b: float
    sectors: pd.DataFrame = field(default_factory=pd.DataFrame)
    summary: dict[str, float] = field(default_factory=dict)
    braking_zones: pd.DataFrame = field(default_factory=pd.DataFrame)

    def time_difference(self) -> float:
        """Final lap-time gap in seconds (positive means the first is slower)."""
        return self.lap_time_a - self.lap_time_b


BRAKING_ZONE_COLUMNS = [
    "zone",
    "brake_start_a",
    "brake_start_b",
    "brake_start_delta_m",
    "apex_distance_m",
    "min_speed_a",
    "min_speed_b",
    "min_speed_delta",
    "speed_drop_a",
    "speed_drop_b",
]


def _extract_braking_events(
    lap: pd.DataFrame,
    brake_threshold: float,
    min_speed_drop: float,
    merge_gap_m: float = 40.0,
    apex_lookahead_m: float = 100.0,
    entry_lookback_m: float = 40.0,
) -> list[dict[str, float]]:
    """Identify braking intervals with significant speed loss on one lap."""
    distance = lap["distance"].to_numpy(dtype=float)
    speed = lap["speed"].to_numpy(dtype=float)
    brake = lap["brake"].to_numpy(dtype=float)
    if len(distance) < 3:
        return []

    active = brake >= brake_threshold
    raw_spans: list[tuple[int, int]] = []
    start: int | None = None
    for idx, flag in enumerate(active):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            raw_spans.append((start, idx - 1))
            start = None
    if start is not None:
        raw_spans.append((start, len(distance) - 1))

    if not raw_spans:
        return []

    merged_spans: list[tuple[int, int]] = [raw_spans[0]]
    for s_idx, e_idx in raw_spans[1:]:
        prev_s, prev_e = merged_spans[-1]
        if distance[s_idx] - distance[prev_e] <= merge_gap_m:
            merged_spans[-1] = (prev_s, e_idx)
        else:
            merged_spans.append((s_idx, e_idx))

    events: list[dict[str, float]] = []
    for span_idx, (s_idx, e_idx) in enumerate(merged_spans):
        entry_mask = (distance >= distance[s_idx] - entry_lookback_m) & (
            distance <= distance[s_idx]
        )
        entry_speed = float(np.max(speed[entry_mask])) if entry_mask.any() else float(speed[s_idx])

        next_start_dist = (
            distance[merged_spans[span_idx + 1][0]]
            if span_idx + 1 < len(merged_spans)
            else float("inf")
        )
        apex_limit = min(distance[e_idx] + apex_lookahead_m, next_start_dist)
        apex_mask = (distance >= distance[s_idx]) & (distance <= apex_limit)
        apex_indices = np.flatnonzero(apex_mask)
        if len(apex_indices) == 0:
            continue

        rel_min = int(np.argmin(speed[apex_indices]))
        apex_idx = int(apex_indices[rel_min])
        min_speed = float(speed[apex_idx])
        speed_drop = entry_speed - min_speed
        if speed_drop < min_speed_drop:
            continue

        events.append(
            {
                "brake_start": float(distance[s_idx]),
                "apex_distance": float(distance[apex_idx]),
                "min_speed": min_speed,
                "speed_drop": float(speed_drop),
                "entry_speed": entry_speed,
            }
        )
    return events


def analyze_braking_zones(
    result: ComparisonResult,
    brake_threshold: float = 0.20,
    min_speed_drop: float = 30.0,
    match_tolerance_m: float = 150.0,
) -> pd.DataFrame:
    """Detect major braking zones and compare apex speed and braking points."""
    events_a = _extract_braking_events(result.lap_a, brake_threshold, min_speed_drop)
    events_b = _extract_braking_events(result.lap_b, brake_threshold, min_speed_drop)
    if not events_a:
        return pd.DataFrame(columns=BRAKING_ZONE_COLUMNS)

    dist_b = result.lap_b["distance"].to_numpy(dtype=float)
    speed_b = result.lap_b["speed"].to_numpy(dtype=float)
    used_b: set[int] = set()
    rows: list[dict[str, float | int]] = []

    for ev_a in events_a:
        best_idx: int | None = None
        best_gap = float("inf")
        for idx_b, ev_b in enumerate(events_b):
            if idx_b in used_b:
                continue
            gap = abs(ev_a["apex_distance"] - ev_b["apex_distance"])
            if gap <= match_tolerance_m and gap < best_gap:
                best_gap = gap
                best_idx = idx_b

        if best_idx is not None:
            used_b.add(best_idx)
            ev_b = events_b[best_idx]
            brake_start_b = ev_b["brake_start"]
            min_speed_b = ev_b["min_speed"]
            speed_drop_b = ev_b["speed_drop"]
        else:
            win_mask = (dist_b >= ev_a["brake_start"] - 40.0) & (
                dist_b <= ev_a["apex_distance"] + 100.0
            )
            if not win_mask.any():
                continue
            brake_start_b = float("nan")
            min_speed_b = float(np.min(speed_b[win_mask]))
            speed_drop_b = float(np.max(speed_b[win_mask]) - min_speed_b)

        rows.append(
            {
                "zone": len(rows) + 1,
                "brake_start_a": ev_a["brake_start"],
                "brake_start_b": brake_start_b,
                "brake_start_delta_m": ev_a["brake_start"] - brake_start_b,
                "apex_distance_m": ev_a["apex_distance"],
                "min_speed_a": ev_a["min_speed"],
                "min_speed_b": min_speed_b,
                "min_speed_delta": ev_a["min_speed"] - min_speed_b,
                "speed_drop_a": ev_a["speed_drop"],
                "speed_drop_b": speed_drop_b,
            }
        )

    return pd.DataFrame(rows, columns=BRAKING_ZONE_COLUMNS)


def compare_drivers(
    driver_a: TelemetryData,
    driver_b: TelemetryData,
    samples: int = 600,
) -> ComparisonResult:
    """Clean, align and compare two drivers' fastest laps."""
    cleaned_a = clean_telemetry(driver_a.telemetry)
    cleaned_b = clean_telemetry(driver_b.telemetry)
    max_speed_a = float(cleaned_a["speed"].max())
    max_speed_b = float(cleaned_b["speed"].max())
    lap_a, lap_b, grid = align_pair(cleaned_a, cleaned_b, samples=samples)

    time_a = _cumulative_time(lap_a)
    time_b = _cumulative_time(lap_b)
    delta = time_a - time_b

    sectors = sector_comparison(driver_a, driver_b)
    summary = {
        "lap_time_a": driver_a.lap_time,
        "lap_time_b": driver_b.lap_time,
        "gap_seconds": driver_a.lap_time - driver_b.lap_time,
        "samples": float(len(grid)),
        "max_speed_a": max_speed_a,
        "max_speed_b": max_speed_b,
        "full_throttle_a": float((lap_a["throttle"] >= 99.0).mean() * 100.0),
        "full_throttle_b": float((lap_b["throttle"] >= 99.0).mean() * 100.0),
    }

    logger.info(
        "%s vs %s: %.3fs gap over %d samples",
        driver_a.driver,
        driver_b.driver,
        summary["gap_seconds"],
        len(grid),
    )

    result = ComparisonResult(
        driver_a=driver_a.driver,
        driver_b=driver_b.driver,
        distance=grid,
        lap_a=lap_a,
        lap_b=lap_b,
        time_a=time_a,
        time_b=time_b,
        delta=delta,
        lap_time_a=driver_a.lap_time,
        lap_time_b=driver_b.lap_time,
        sectors=sectors,
        summary=summary,
    )
    result.braking_zones = analyze_braking_zones(result)
    return result


def format_lap_time(seconds: float) -> str:
    """Format seconds as an F1-style m:ss.mmm string."""
    if seconds is None or not np.isfinite(seconds):
        return "n/a"
    minutes, remainder = divmod(float(seconds), 60.0)
    return f"{int(minutes)}:{remainder:06.3f}"