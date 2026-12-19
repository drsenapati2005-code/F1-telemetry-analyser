"""Entry point for the F1 Telemetry Analyser.

Runs the full MVP pipeline end-to-end:

    python main.py

Optional overrides:

    python main.py --year 2024 --gp "Monaco" --session Q \
        --d1 VER --d2 LEC --samples 700
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.loader import DATA_DIR, load_driver_pair
from src.processor import (
    ComparisonResult,
    analyze_braking_zones,
    compare_drivers,
    format_lap_time,
)
from src.visualizer import plot_all


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Build the command line interface for the analyser."""
    parser = argparse.ArgumentParser(
        description="F1 Telemetry Analyser - compare two drivers' fastest laps.",
    )
    parser.add_argument("--year", type=int, default=2024, help="F1 season (default: 2024)")
    parser.add_argument(
        "--gp",
        "--event",
        dest="gp",
        type=str,
        default="Silverstone",
        help="Grand Prix / event name passed to FastF1 (default: Silverstone)",
    )
    parser.add_argument(
        "--session",
        type=str,
        default="Q",
        help="Session code: Q (qualifying), R (race), FP1, SQ, etc. (default: Q)",
    )
    parser.add_argument(
        "--d1",
        "--driver-a",
        dest="d1",
        type=str,
        default="VER",
        help="First driver code (default: VER)",
    )
    parser.add_argument(
        "--d2",
        "--driver-b",
        dest="d2",
        type=str,
        default="HAM",
        help="Second driver code (default: HAM)",
    )
    parser.add_argument("--samples", type=int, default=600, help="Aligned distance samples (default: 600)")
    parser.add_argument("--no-cache", action="store_true", help="Ignore the local telemetry cache")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip FastF1 downloads and use the offline sample telemetry fallback",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_DIR,
        help="Folder for the generated charts (default: data/)",
    )
    return parser.parse_args(argv)


def _configure_logging() -> None:
    """Send informative log lines to stdout for a clean CLI experience."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)-7s %(message)s",
        stream=sys.stdout,
        force=True,
    )


def print_report(result: ComparisonResult) -> None:
    """Print a readable comparison report to stdout."""
    print()
    print("=" * 66)
    print(f"  F1 TELEMETRY COMPARISON - {result.driver_a} vs {result.driver_b}")
    print("=" * 66)
    print(f"  Fastest lap {result.driver_a:<4} : {format_lap_time(result.lap_time_a)}")
    print(f"  Fastest lap {result.driver_b:<4} : {format_lap_time(result.lap_time_b)}")
    gap = result.time_difference()
    if abs(gap) < 1e-9:
        print("  Lap time gap   : 0.000s (dead heat)")
    else:
        faster = result.driver_a if gap < 0 else result.driver_b
        print(f"  Lap time gap   : {abs(gap):.3f}s (faster: {faster})")
    print("-" * 66)
    print(f"  {'Sector':<8}{result.driver_a:>12}{result.driver_b:>12}{'Delta':>12}")
    for _, row in result.sectors.iterrows():
        sector = str(row["sector"]).replace("sector", "S")
        print(
            f"  {sector:<8}"
            f"{row[result.driver_a]:>12.3f}"
            f"{row[result.driver_b]:>12.3f}"
            f"{row['delta']:>+12.3f}"
        )
    print("-" * 66)
    print(f"  Track distance      : {result.distance[-1] / 1000.0:.3f} km")
    print(f"  Max speed {result.driver_a:<4}      : {result.summary['max_speed_a']:.1f} km/h")
    print(f"  Max speed {result.driver_b:<4}      : {result.summary['max_speed_b']:.1f} km/h")
    print(f"  Full throttle {result.driver_a:<4}   : {result.summary['full_throttle_a']:.1f} % of lap")
    print(f"  Full throttle {result.driver_b:<4}   : {result.summary['full_throttle_b']:.1f} % of lap")

    zones = (
        result.braking_zones
        if not result.braking_zones.empty
        else analyze_braking_zones(result)
    )
    print("-" * 66)
    print("  BRAKING ZONES & APEX SPEEDS")
    if zones.empty:
        print("  No major braking zones detected.")
    else:
        print(
            f"  {'Zone':<6}"
            f"{result.driver_a + ' Brk(m)':>11}"
            f"{result.driver_b + ' Brk(m)':>11}"
            f"{'Brk d(m)':>10}"
            f"{result.driver_a + ' Min':>9}"
            f"{result.driver_b + ' Min':>9}"
            f"{'Min d':>8}"
        )
        for _, row in zones.iterrows():
            brk_b = f"{row['brake_start_b']:.0f}" if row["brake_start_b"] == row["brake_start_b"] else "n/a"
            brk_d = (
                f"{row['brake_start_delta_m']:+.0f}"
                if row["brake_start_delta_m"] == row["brake_start_delta_m"]
                else "n/a"
            )
            print(
                f"  Z{int(row['zone']):<5}"
                f"{row['brake_start_a']:>11.0f}"
                f"{brk_b:>11}"
                f"{brk_d:>10}"
                f"{row['min_speed_a']:>9.1f}"
                f"{row['min_speed_b']:>9.1f}"
                f"{row['min_speed_delta']:>+8.1f}"
            )
    print("=" * 66)
    print()


def run_pipeline(args: argparse.Namespace) -> dict[str, Path]:
    """Execute the full pipeline and return the chart file paths."""
    logger = logging.getLogger("main")

    logger.info(
        "Loading %s %s %s telemetry for %s and %s",
        args.year,
        args.gp,
        args.session,
        args.d1,
        args.d2,
    )
    lap_a, lap_b = load_driver_pair(
        year=args.year,
        event=args.gp,
        session=args.session,
        driver_a=args.d1,
        driver_b=args.d2,
        use_cache=not args.no_cache,
        offline=args.offline,
    )
    logger.info("Data source: %s / %s", lap_a.meta.get("source"), lap_b.meta.get("source"))

    result = compare_drivers(lap_a, lap_b, samples=args.samples)
    print_report(result)

    charts = plot_all(result, args.output_dir)
    logger.info("Charts written:")
    for name, path in charts.items():
        logger.info("  %-15s %s", name, path)

    return charts


def main(argv: list[str] | None = None) -> int:
    """CLI wrapper returning a process exit code."""
    _configure_logging()
    args = parse_args(argv)
    try:
        run_pipeline(args)
    except Exception as exc:
        logging.getLogger("main").error("Pipeline failed: %s", exc, exc_info=True)
        return 1
    logging.getLogger("main").info("Pipeline finished successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())