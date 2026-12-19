"""Load F1 telemetry with local caching and an offline sample fallback.

Order of preference: local CSV cache, then FastF1 download, then a
deterministic synthetic lap. The resolved lap is always written back to
``data/raw/`` so later runs are fast and work without a network.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
FASTF1_CACHE_DIR = PROJECT_ROOT / "cache"

TELEMETRY_COLUMNS = ["distance", "speed", "throttle", "brake", "rpm", "gear", "drs", "X", "Y"]
REQUIRED_COLUMNS = ["distance", "speed", "throttle", "brake"]

_SESSION_MAP = {
    "race": "R",
    "qualifying": "Q",
    "sprint": "S",
    "sprint_qualifying": "SQ",
    "sprint qualifying": "SQ",
    "sprint_shootout": "SS",
    "sprint shootout": "SS",
    "practice_1": "FP1",
    "practice 1": "FP1",
    "practice_2": "FP2",
    "practice 2": "FP2",
    "practice_3": "FP3",
    "practice 3": "FP3",
}


@dataclass
class TelemetryData:
    """One driver's fastest-lap telemetry plus lap and session metadata."""

    driver: str
    telemetry: pd.DataFrame
    lap_time: float
    sectors: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.lap_time = float(self.lap_time)

    def __repr__(self) -> str:
        return (
            f"TelemetryData(driver={self.driver!r}, "
            f"samples={len(self.telemetry)}, lap_time={self.lap_time:.3f}s)"
        )


def cache_path(year: int, event: str, session: str, driver: str) -> Path:
    """Return the CSV cache path for one driver's fastest lap."""
    safe_event = "".join(c if c.isalnum() else "_" for c in event).strip("_")
    safe_driver = "".join(c if c.isalnum() else "_" for c in driver).strip("_")
    folder = RAW_DIR / f"{year}_{safe_event}_{session}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{safe_driver}_fastest_lap.csv"


def save_cache(data: TelemetryData, path: Path) -> None:
    """Persist telemetry samples to CSV and lap metadata to a JSON sidecar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data.telemetry.to_csv(path, index=False)
    payload = {
        "driver": data.driver,
        "lap_time": data.lap_time,
        "sectors": data.sectors,
        "meta": data.meta,
    }
    path.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.debug("Cached telemetry -> %s", path)


def coerce_numeric_channel(series: pd.Series) -> pd.Series:
    """Convert numeric, boolean, or boolean-string series to float64."""
    if series.dtype == bool or pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    if pd.api.types.is_string_dtype(series) or series.dtype == object:
        normalized = series.replace(
            {"True": 1.0, "true": 1.0, "False": 0.0, "false": 0.0, True: 1.0, False: 0.0}
        )
        return pd.to_numeric(normalized, errors="coerce").astype(float)
    return pd.to_numeric(series, errors="coerce").astype(float)


def _has_usable_telemetry(telemetry: pd.DataFrame) -> bool:
    """Return True when required columns exist and at least two usable samples remain."""
    if any(col not in telemetry.columns for col in REQUIRED_COLUMNS):
        return False
    dist = pd.to_numeric(telemetry["distance"], errors="coerce")
    spd = pd.to_numeric(telemetry["speed"], errors="coerce")
    valid = telemetry.loc[dist.notna() & spd.notna()]
    if len(valid) < 2 or dist.loc[valid.index].nunique() < 2:
        return False
    return all(coerce_numeric_channel(valid[col]).notna().any() for col in ("throttle", "brake"))


def load_cache(path: Path) -> Optional[TelemetryData]:
    """Read a cached lap back, or return None when the cache is unusable."""
    meta_path = path.with_suffix(".json")
    if not path.exists() or not meta_path.exists():
        return None
    try:
        telemetry = pd.read_csv(path)
        if not _has_usable_telemetry(telemetry):
            logger.warning("Ignoring invalid or incomplete cache %s", path)
            return None
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        meta = payload.get("meta", {})
        driver = payload.get("driver") or meta.get("driver", "UNKNOWN")
        return TelemetryData(
            driver=driver,
            telemetry=telemetry,
            lap_time=payload["lap_time"],
            sectors=payload.get("sectors", {}),
            meta=meta,
        )
    except Exception as exc:
        logger.warning("Ignoring unusable cache %s (%s)", path, exc)
        return None


def _to_seconds(value: Any) -> float:
    """Convert a Timedelta-like value to seconds, returning NaN when missing."""
    if value is None:
        return float("nan")
    try:
        if pd.isna(value):
            return float("nan")
    except (TypeError, ValueError):
        pass
    try:
        return float(pd.Timedelta(value).total_seconds())
    except (TypeError, ValueError):
        try:
            return float(value)
        except (TypeError, ValueError):
            return float("nan")


def _integrate_lap_time(distance: np.ndarray, speed_kmh: np.ndarray) -> float:
    """Estimate lap time in seconds via trapezoidal integration of ds / v."""
    if len(distance) < 2:
        return 0.0
    speed_ms = np.maximum(np.asarray(speed_kmh, dtype=float) / 3.6, 1.0)
    inv_v = 1.0 / speed_ms
    dt = 0.5 * (inv_v[:-1] + inv_v[1:]) * np.diff(np.asarray(distance, dtype=float))
    return float(np.nansum(dt))


def load_csv(
    path: Path,
    driver: str = "SAMPLE",
    lap_time: Optional[float] = None,
    sectors: Optional[dict[str, float]] = None,
    meta: Optional[dict[str, Any]] = None,
) -> TelemetryData:
    """Load telemetry samples from a standalone CSV file into TelemetryData."""
    telemetry = pd.read_csv(path)
    if "distance" not in telemetry.columns or "speed" not in telemetry.columns:
        raise ValueError(f"Telemetry CSV {path} must contain 'distance' and 'speed' columns")

    distance_num = pd.to_numeric(telemetry["distance"], errors="coerce")
    speed_num = pd.to_numeric(telemetry["speed"], errors="coerce")
    valid_mask = distance_num.notna() & speed_num.notna()
    needs_normalize = (
        not bool(valid_mask.all())
        or not bool(distance_num.is_monotonic_increasing)
        or not pd.api.types.is_numeric_dtype(telemetry["distance"])
        or not pd.api.types.is_numeric_dtype(telemetry["speed"])
    )
    if needs_normalize:
        telemetry = telemetry.loc[valid_mask].copy()
        telemetry["distance"] = distance_num.loc[valid_mask].astype(float)
        telemetry["speed"] = speed_num.loc[valid_mask].astype(float)
        if not bool(telemetry["distance"].is_monotonic_increasing):
            telemetry = telemetry.sort_values("distance", kind="mergesort")
        telemetry = telemetry.reset_index(drop=True)

    resolved_time = (
        float(lap_time)
        if lap_time is not None
        else _integrate_lap_time(telemetry["distance"].to_numpy(), telemetry["speed"].to_numpy())
    )
    resolved_sectors = sectors or {
        "sector1": resolved_time * 0.31,
        "sector2": resolved_time * 0.34,
        "sector3": resolved_time * 0.35,
    }
    resolved_meta = {"driver": driver, "source": "csv", "path": str(path)}
    if meta:
        resolved_meta.update(meta)

    return TelemetryData(
        driver=driver,
        telemetry=telemetry,
        lap_time=resolved_time,
        sectors=resolved_sectors,
        meta=resolved_meta,
    )


def _normalize_session(session: str) -> str:
    """Map long session names to FastF1 codes while preserving short identifiers."""
    cleaned = session.strip()
    return _SESSION_MAP.get(cleaned.lower(), cleaned.upper())


def _load_fastf1_session(year: int, event: str, session: str) -> Any | None:
    """Fetch and load a FastF1 session once, returning None on any failure."""
    try:
        import fastf1
    except ImportError:
        logger.info("fastf1 not installed - using sample telemetry")
        return None

    try:
        FASTF1_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        if hasattr(fastf1.Cache, "configure"):
            fastf1.Cache.configure(cache_dir=str(FASTF1_CACHE_DIR))
        else:
            fastf1.Cache.enable_cache(str(FASTF1_CACHE_DIR))

        if hasattr(fastf1, "set_log_level"):
            fastf1.set_log_level("ERROR")

        session_code = _normalize_session(session)
        f1_session = fastf1.get_session(year, event, session_code)
        f1_session.load()
        laps = f1_session.laps
        if laps is None or laps.empty:
            logger.warning("FastF1 returned no laps for %s %s %s", year, event, session)
            return None
        return f1_session
    except Exception as exc:
        logger.warning("FastF1 session load failed (%s %s %s): %s", year, event, session, exc)
        return None


def _extract_driver_from_session(
    f1_session: Any,
    year: int,
    event: str,
    session: str,
    driver: str,
) -> Optional[TelemetryData]:
    """Extract one driver's fastest-lap telemetry from an already loaded session."""
    try:
        laps = f1_session.laps
        if hasattr(laps, "pick_drivers"):
            driver_laps = laps.pick_drivers(driver)
        else:
            driver_laps = laps.pick_driver(driver)

        if driver_laps.empty:
            logger.warning("No laps for %s in %s %s", driver, year, event)
            return None

        fastest = driver_laps.pick_fastest()
        if fastest is None or pd.isna(fastest["LapTime"]):
            logger.warning("No timed lap for %s", driver)
            return None

        try:
            car_data = fastest.get_telemetry()
        except Exception:
            car_data = fastest.get_car_data().add_distance()
        if car_data.empty:
            logger.warning("No car telemetry for %s", driver)
            return None

        payload: dict[str, pd.Series] = {
            "distance": car_data["Distance"].astype(float),
            "speed": car_data["Speed"].astype(float),
            "throttle": car_data["Throttle"].astype(float),
            "brake": car_data["Brake"].astype(float).clip(0.0, 1.0),
            "rpm": car_data["RPM"].astype(float),
            "gear": car_data["nGear"].astype(float),
            "drs": car_data["DRS"].astype(float),
        }
        if "X" in car_data.columns and "Y" in car_data.columns:
            payload["X"] = car_data["X"].astype(float)
            payload["Y"] = car_data["Y"].astype(float)
        telemetry = pd.DataFrame(payload).reset_index(drop=True)

        sectors = {
            "sector1": _to_seconds(fastest.get("Sector1Time")),
            "sector2": _to_seconds(fastest.get("Sector2Time")),
            "sector3": _to_seconds(fastest.get("Sector3Time")),
        }
        meta = {
            "year": int(year),
            "event": event,
            "session": session,
            "driver": driver,
            "source": "fastf1",
            "lap_number": int(fastest["LapNumber"]),
            "compound": str(fastest.get("Compound", "UNKNOWN")),
        }
        return TelemetryData(
            driver=driver,
            telemetry=telemetry,
            lap_time=_to_seconds(fastest["LapTime"]),
            sectors=sectors,
            meta=meta,
        )
    except Exception as exc:
        logger.warning("FastF1 extract failed (%s %s %s): %s", year, event, driver, exc)
        return None


def _load_with_fastf1(
    year: int,
    event: str,
    session: str,
    driver: str,
) -> Optional[TelemetryData]:
    """Download a session with FastF1 and extract one driver's fastest lap."""
    f1_session = _load_fastf1_session(year, event, session)
    if f1_session is None:
        return None
    return _extract_driver_from_session(f1_session, year, event, session, driver)


def _sample_profile(distance: np.ndarray, seed: int, pace: float) -> pd.DataFrame:
    """Build a deterministic, plausible single-lap telemetry trace."""
    rng = np.random.default_rng(seed)
    total = float(distance[-1])
    top_speed = 320.0

    corners = [
        (0.06, 0.85),
        (0.17, 0.65),
        (0.27, 1.00),
        (0.38, 0.50),
        (0.47, 0.90),
        (0.56, 0.55),
        (0.66, 1.00),
        (0.77, 0.70),
        (0.87, 0.85),
        (0.95, 0.60),
    ]

    speed = np.full(distance.shape, top_speed, dtype=float)
    throttle = np.full(distance.shape, 100.0, dtype=float)
    brake = np.zeros(distance.shape, dtype=float)

    for fraction, intensity in corners:
        apex = fraction * total
        brake_start = apex - 0.030 * total
        exit_end = apex + 0.060 * total
        v_min = top_speed * (1.0 - 0.78 * intensity)

        braking = (distance >= brake_start) & (distance < apex)
        exiting = (distance >= apex) & (distance < exit_end)

        if braking.any():
            span = (distance[braking] - brake_start) / max(apex - brake_start, 1e-6)
            span = np.clip(span, 0.0, 1.0)
            speed[braking] = top_speed - (top_speed - v_min) * span
            brake[braking] = np.clip(intensity * span * 1.1, 0.0, 1.0)
            throttle[braking] = np.clip(100.0 - span * 140.0, 0.0, 100.0)

        if exiting.any():
            span = (distance[exiting] - apex) / max(exit_end - apex, 1e-6)
            span = np.clip(span, 0.0, 1.0)
            speed[exiting] = v_min + (top_speed - v_min) * (span ** 1.6)
            throttle[exiting] = np.clip(span * 120.0, 0.0, 100.0)
            brake[exiting] = 0.0

    speed = np.clip(speed * pace + rng.normal(0.0, 0.6, speed.shape), 60.0, 350.0)
    throttle = np.clip(throttle + rng.normal(0.0, 1.0, throttle.shape), 0.0, 100.0)
    brake = np.clip(brake + rng.normal(0.0, 0.02, brake.shape), 0.0, 1.0)

    gear = np.clip(np.floor(speed / 48.0) + 1.0, 1.0, 8.0)
    rpm = np.clip(5200.0 + (speed % 48.0) / 48.0 * 7000.0, 4200.0, 12500.0)

    return pd.DataFrame(
        {
            "distance": distance,
            "speed": speed,
            "throttle": throttle,
            "brake": brake,
            "rpm": rpm,
            "gear": gear,
            "drs": (throttle > 95.0).astype(float),
        }
    )


def generate_sample(
    year: int,
    event: str,
    session: str,
    driver: str,
    lap_length_m: float = 5412.0,
    samples: int = 480,
) -> TelemetryData:
    """Create a synthetic fastest lap used when no real data is available."""
    seed = 1000 + sum(ord(ch) for ch in driver) + year
    pace = 0.97 + (seed % 7) / 100.0
    distance = np.linspace(0.0, lap_length_m, samples)
    telemetry = _sample_profile(distance, seed, pace)
    lap_time = _integrate_lap_time(distance, telemetry["speed"].to_numpy())

    sectors = {
        "sector1": lap_time * 0.31,
        "sector2": lap_time * 0.34,
        "sector3": lap_time * 0.35,
    }
    meta = {
        "year": int(year),
        "event": event,
        "session": session,
        "driver": driver,
        "source": "sample",
        "lap_number": 1,
        "compound": "SOFT",
    }
    return TelemetryData(
        driver=driver,
        telemetry=telemetry,
        lap_time=lap_time,
        sectors=sectors,
        meta=meta,
    )


def generate_sample_csv(
    path: Optional[Path] = None,
    driver: str = "VER",
    year: int = 2024,
    event: str = "Sample Grand Prix",
    session: str = "qualifying",
) -> Path:
    """Write a synthetic telemetry CSV to disk and return its path."""
    target = path or (DATA_DIR / "sample_telemetry.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    generate_sample(year, event, session, driver).telemetry.to_csv(target, index=False)
    logger.info("Sample telemetry CSV written to %s", target)
    return target


def _offline_fallback(
    year: int,
    event: str,
    session: str,
    driver: str,
) -> TelemetryData:
    """Produce offline sample telemetry and ensure a sample CSV exists in data/."""
    sample_csv = DATA_DIR / "sample_telemetry.csv"
    if not sample_csv.exists():
        generate_sample_csv(sample_csv, driver=driver, year=year, event=event, session=session)
    logger.info("Using offline sample telemetry for %s", driver)
    return generate_sample(year, event, session, driver)


def load_fastest_lap(
    year: int,
    event: str,
    session: str,
    driver: str,
    use_cache: bool = True,
    offline: bool = False,
) -> TelemetryData:
    """Load one driver's fastest lap: cache, then FastF1, then sample data."""
    path: Optional[Path] = None
    if use_cache:
        path = cache_path(year, event, session, driver)
        cached = load_cache(path)
        if cached is not None:
            logger.info("Cache hit for %s (%s %s)", driver, year, event)
            return cached

    data = None if offline else _load_with_fastf1(year, event, session, driver)
    if data is None:
        data = _offline_fallback(year, event, session, driver)

    if use_cache and path is not None:
        save_cache(data, path)

    return data


def load_driver_pair(
    year: int,
    event: str,
    session: str,
    driver_a: str,
    driver_b: str,
    use_cache: bool = True,
    offline: bool = False,
) -> tuple[TelemetryData, TelemetryData]:
    """Return the fastest laps of two drivers, loading FastF1 at most once."""
    drivers = (driver_a, driver_b)
    paths = (
        {drv: cache_path(year, event, session, drv) for drv in drivers}
        if use_cache
        else {}
    )
    resolved: dict[str, Optional[TelemetryData]] = {drv: None for drv in drivers}

    if use_cache:
        for drv in drivers:
            cached = load_cache(paths[drv])
            if cached is not None:
                logger.info("Cache hit for %s (%s %s)", drv, year, event)
                resolved[drv] = cached

    missing = [drv for drv in drivers if resolved[drv] is None]
    if missing and not offline:
        f1_session = _load_fastf1_session(year, event, session)
        if f1_session is not None:
            for drv in missing:
                resolved[drv] = _extract_driver_from_session(
                    f1_session, year, event, session, drv
                )

    for drv in dict.fromkeys(drivers):
        if resolved[drv] is None:
            resolved[drv] = _offline_fallback(year, event, session, drv)
        if use_cache and drv in missing and resolved[drv] is not None:
            save_cache(resolved[drv], paths[drv])

    first = resolved[driver_a]
    second = resolved[driver_b]
    assert first is not None and second is not None
    return first, second
