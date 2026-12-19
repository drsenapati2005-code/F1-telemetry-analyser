"""Matplotlib charts for two-driver F1 telemetry comparisons.

All figures are written into ``data/`` as PNG files using a headless backend,
so the code works on a server or inside CI without a display.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from src.loader import DATA_DIR
from src.processor import ComparisonResult, format_lap_time

logger = logging.getLogger(__name__)

COLOR_A = "#1b6ca8"
COLOR_B = "#d1495b"
COLOR_DELTA_POS = "#c9302c"
COLOR_DELTA_NEG = "#2e8b57"
STYLE = {
    "figure.dpi": 110,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
}


def _apply_style() -> None:
    plt.rcParams.update(STYLE)


def _subtitle(result: ComparisonResult) -> str:
    return (
        f"{result.driver_a} {format_lap_time(result.lap_time_a)} vs "
        f"{result.driver_b} {format_lap_time(result.lap_time_b)}"
    )


def _track_distance_km(result: ComparisonResult) -> np.ndarray:
    return result.distance / 1000.0


def plot_speed_trace(
    result: ComparisonResult,
    output_path: Path | None = None,
) -> Path:
    """Plot both speed traces against track distance."""
    _apply_style()
    target = output_path or (DATA_DIR / "speed_trace.png")
    target.parent.mkdir(parents=True, exist_ok=True)

    distance_km = _track_distance_km(result)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(distance_km, result.lap_a["speed"], color=COLOR_A, lw=1.6, label=result.driver_a)
    ax.plot(distance_km, result.lap_b["speed"], color=COLOR_B, lw=1.4, alpha=0.9, label=result.driver_b)
    ax.fill_between(
        distance_km,
        result.lap_a["speed"],
        result.lap_b["speed"],
        where=result.lap_a["speed"].to_numpy() >= result.lap_b["speed"].to_numpy(),
        color=COLOR_A,
        alpha=0.12,
        linewidth=0,
    )
    ax.fill_between(
        distance_km,
        result.lap_a["speed"],
        result.lap_b["speed"],
        where=result.lap_a["speed"].to_numpy() < result.lap_b["speed"].to_numpy(),
        color=COLOR_B,
        alpha=0.12,
        linewidth=0,
    )
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Speed (km/h)")
    ax.set_title(f"Speed trace - {_subtitle(result)}")
    ax.legend(loc="lower right", ncols=2)
    fig.tight_layout()
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved speed chart -> %s", target)
    return target


def plot_throttle_brake(
    result: ComparisonResult,
    output_path: Path | None = None,
) -> Path:
    """Plot throttle and brake usage for both drivers on stacked axes."""
    _apply_style()
    target = output_path or (DATA_DIR / "throttle_brake.png")
    target.parent.mkdir(parents=True, exist_ok=True)

    distance_km = _track_distance_km(result)
    fig, (ax_throttle, ax_brake) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    ax_throttle.plot(distance_km, result.lap_a["throttle"], color=COLOR_A, lw=1.3, label=result.driver_a)
    ax_throttle.plot(distance_km, result.lap_b["throttle"], color=COLOR_B, lw=1.3, alpha=0.9, label=result.driver_b)
    ax_throttle.set_ylabel("Throttle (%)")
    ax_throttle.set_ylim(-5, 105)
    ax_throttle.legend(loc="lower right", ncols=2)
    ax_throttle.set_title(f"Throttle and brake - {_subtitle(result)}")

    ax_brake.plot(distance_km, result.lap_a["brake"] * 100.0, color=COLOR_A, lw=1.3, label=result.driver_a)
    ax_brake.plot(distance_km, result.lap_b["brake"] * 100.0, color=COLOR_B, lw=1.3, alpha=0.9, label=result.driver_b)
    ax_brake.set_ylabel("Brake (%)")
    ax_brake.set_xlabel("Distance (km)")
    ax_brake.set_ylim(-5, 105)
    ax_brake.legend(loc="upper right", ncols=2)

    fig.tight_layout()
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved throttle/brake chart -> %s", target)
    return target


def plot_lap_delta(
    result: ComparisonResult,
    output_path: Path | None = None,
) -> Path:
    """Plot the running time delta between the two laps."""
    _apply_style()
    target = output_path or (DATA_DIR / "lap_delta.png")
    target.parent.mkdir(parents=True, exist_ok=True)

    distance_km = _track_distance_km(result)
    delta = result.delta
    label = f"{result.driver_a} - {result.driver_b}"

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(distance_km, delta, color="#333333", lw=1.7, label=label)
    ax.fill_between(distance_km, delta, 0.0, where=delta <= 0.0, color=COLOR_DELTA_NEG, alpha=0.18, linewidth=0)
    ax.fill_between(distance_km, delta, 0.0, where=delta > 0.0, color=COLOR_DELTA_POS, alpha=0.18, linewidth=0)
    ax.axhline(0.0, color="#666666", lw=0.8, ls="--")

    final_delta = float(delta[-1])
    if np.isfinite(final_delta):
        ax.annotate(
            f"{final_delta:+.3f}s",
            xy=(distance_km[-1], final_delta),
            xytext=(-70, 18 if final_delta <= 0 else -24),
            textcoords="offset points",
            fontsize=10,
            color=COLOR_DELTA_POS if final_delta > 0 else COLOR_DELTA_NEG,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9),
        )

    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Cumulative delta (s)")
    ax.set_title(
        f"Cumulative lap delta - {_subtitle(result)}  "
        f"(negative = {result.driver_a} ahead)"
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved lap delta chart -> %s", target)
    return target


def plot_sector_times(
    result: ComparisonResult,
    output_path: Path | None = None,
) -> Path:
    """Plot a grouped bar chart of sector times with delta labels."""
    _apply_style()
    target = output_path or (DATA_DIR / "sector_times.png")
    target.parent.mkdir(parents=True, exist_ok=True)

    sectors = result.sectors
    labels = [s.replace("sector", "S") for s in sectors["sector"]]
    positions = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(9, 5))
    bars_a = ax.bar(
        positions - width / 2,
        sectors[result.driver_a],
        width,
        color=COLOR_A,
        label=result.driver_a,
    )
    bars_b = ax.bar(
        positions + width / 2,
        sectors[result.driver_b],
        width,
        color=COLOR_B,
        label=result.driver_b,
    )

    for bars, values in ((bars_a, sectors[result.driver_a]), (bars_b, sectors[result.driver_b])):
        for bar, value in zip(bars, values):
            if np.isfinite(value):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value,
                    f"{value:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    for position, delta in zip(positions, sectors["delta"]):
        if np.isfinite(delta):
            top_bar = np.nanmax(
                [sectors[result.driver_a].iloc[position], sectors[result.driver_b].iloc[position]]
            )
            if np.isfinite(top_bar):
                ax.annotate(
                    f"{delta:+.3f}s",
                    xy=(position, top_bar),
                    xytext=(0, 13),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                    color=COLOR_DELTA_POS if delta > 0 else COLOR_DELTA_NEG,
                )

    valid_values = pd.concat(
        [sectors[result.driver_a], sectors[result.driver_b]],
        ignore_index=True,
    ).dropna()
    if not valid_values.empty:
        lower = float(valid_values.min())
        upper = float(valid_values.max())
        ax.set_ylim(max(0.0, lower * 0.85), max(upper * 1.12, 1.0))
    else:
        ax.set_ylim(0.0, 1.0)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Sector time (s)")
    ax.set_title(f"Sector comparison - {result.driver_a} vs {result.driver_b}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved sector chart -> %s", target)
    return target


def _gear_column(frame: pd.DataFrame) -> str | None:
    """Return the gear column name present in a telemetry frame, if any."""
    for name in ("gear", "nGear"):
        if name in frame.columns and frame[name].notna().any():
            return name
    return None


def _xy_columns(frame: pd.DataFrame) -> tuple[str, str] | None:
    """Return the X/Y track coordinate column names if >= 2 finite pairs exist."""
    for x_col, y_col in (("X", "Y"), ("x", "y")):
        if x_col in frame.columns and y_col in frame.columns:
            valid = np.isfinite(frame[x_col].to_numpy(dtype=float)) & np.isfinite(
                frame[y_col].to_numpy(dtype=float)
            )
            if int(valid.sum()) >= 2:
                return x_col, y_col
    return None


def plot_gear_trace(
    result: ComparisonResult,
    output_path: Path | None = None,
) -> Path:
    """Plot nGear vs track distance aligned above/below speed on shared x-axis."""
    col_a = _gear_column(result.lap_a)
    col_b = _gear_column(result.lap_b)
    if col_a is None or col_b is None:
        raise ValueError("Both laps require a 'gear' or 'nGear' column for gear_trace")

    _apply_style()
    target = output_path or (DATA_DIR / "gear_trace.png")
    target.parent.mkdir(parents=True, exist_ok=True)

    distance_km = _track_distance_km(result)
    fig, (ax_speed, ax_gear) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    ax_speed.plot(distance_km, result.lap_a["speed"], color=COLOR_A, lw=1.5, label=result.driver_a)
    ax_speed.plot(
        distance_km,
        result.lap_b["speed"],
        color=COLOR_B,
        lw=1.3,
        alpha=0.9,
        label=result.driver_b,
    )
    ax_speed.set_ylabel("Speed (km/h)")
    ax_speed.set_title(f"Speed and gear trace - {_subtitle(result)}")
    ax_speed.legend(loc="lower right", ncols=2)

    gear_a = np.round(result.lap_a[col_a].to_numpy(dtype=float))
    gear_b = np.round(result.lap_b[col_b].to_numpy(dtype=float))
    ax_gear.plot(
        distance_km,
        gear_a,
        color=COLOR_A,
        lw=1.5,
        drawstyle="steps-post",
        label=result.driver_a,
    )
    ax_gear.plot(
        distance_km,
        gear_b,
        color=COLOR_B,
        lw=1.3,
        alpha=0.88,
        drawstyle="steps-post",
        label=result.driver_b,
    )
    ax_gear.set_ylabel("Gear (nGear)")
    ax_gear.set_xlabel("Distance (km)")
    ax_gear.set_yticks(range(1, 9))
    ax_gear.set_ylim(0.5, 8.5)
    ax_gear.legend(loc="lower right", ncols=2)

    fig.tight_layout()
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved gear trace chart -> %s", target)
    return target


def plot_track_dominance(
    result: ComparisonResult,
    output_path: Path | None = None,
) -> Path:
    """Plot circuit X/Y map colored by which driver is faster on each segment."""
    coords = _xy_columns(result.lap_a)
    coord_frame = result.lap_a
    if coords is None:
        coords = _xy_columns(result.lap_b)
        coord_frame = result.lap_b
    if coords is None:
        raise ValueError("Track dominance plot requires X and Y coordinate columns")

    x_col, y_col = coords
    x_raw = coord_frame[x_col].to_numpy(dtype=float)
    y_raw = coord_frame[y_col].to_numpy(dtype=float)
    valid = np.isfinite(x_raw) & np.isfinite(y_raw)
    x = x_raw[valid]
    y = y_raw[valid]

    if len(result.time_a) == len(x_raw) and len(result.time_b) == len(x_raw):
        dt_a = np.diff(result.time_a[valid])
        dt_b = np.diff(result.time_b[valid])
        a_faster = dt_a <= dt_b
    else:
        seg_speed_a = 0.5 * (
            result.lap_a["speed"].to_numpy(dtype=float)[valid][:-1]
            + result.lap_a["speed"].to_numpy(dtype=float)[valid][1:]
        )
        seg_speed_b = 0.5 * (
            result.lap_b["speed"].to_numpy(dtype=float)[valid][:-1]
            + result.lap_b["speed"].to_numpy(dtype=float)[valid][1:]
        )
        a_faster = seg_speed_a >= seg_speed_b

    _apply_style()
    target = output_path or (DATA_DIR / "track_dominance.png")
    target.parent.mkdir(parents=True, exist_ok=True)

    points = np.column_stack([x, y]).reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    seg_colors = [COLOR_A if flag else COLOR_B for flag in a_faster]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(x, y, color="#e2e5ea", lw=7.0, solid_capstyle="round", zorder=1)
    collection = LineCollection(
        segments,
        colors=seg_colors,
        linewidths=4.0,
        capstyle="round",
        zorder=2,
    )
    ax.add_collection(collection)
    ax.scatter([x[0]], [y[0]], color="#111111", s=60, zorder=3, marker="s")

    pct_a = float(np.mean(a_faster) * 100.0)
    pct_b = 100.0 - pct_a
    handles = [
        Line2D([0], [0], color=COLOR_A, lw=4.0, label=f"{result.driver_a} ({pct_a:.1f}%)"),
        Line2D([0], [0], color=COLOR_B, lw=4.0, label=f"{result.driver_b} ({pct_b:.1f}%)"),
        Line2D(
            [0],
            [0],
            color="#111111",
            marker="s",
            linestyle="None",
            markersize=6,
            label="Start / Finish",
        ),
    ]

    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    ax.autoscale_view()
    ax.set_title(f"Track dominance - {_subtitle(result)}")
    ax.legend(handles=handles, loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved track dominance chart -> %s", target)
    return target


def plot_all(result: ComparisonResult, output_dir: Path | None = None) -> dict[str, Path]:
    """Render every comparison chart and return the written file paths."""
    folder = output_dir or DATA_DIR
    charts = {
        "speed": plot_speed_trace(result, folder / "speed_trace.png"),
        "throttle_brake": plot_throttle_brake(result, folder / "throttle_brake.png"),
        "lap_delta": plot_lap_delta(result, folder / "lap_delta.png"),
        "sectors": plot_sector_times(result, folder / "sector_times.png"),
    }
    if _gear_column(result.lap_a) is not None and _gear_column(result.lap_b) is not None:
        charts["gear"] = plot_gear_trace(result, folder / "gear_trace.png")
    if _xy_columns(result.lap_a) is not None or _xy_columns(result.lap_b) is not None:
        charts["track_dominance"] = plot_track_dominance(result, folder / "track_dominance.png")
    return charts