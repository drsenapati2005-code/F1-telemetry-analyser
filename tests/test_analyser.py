"""Unit and end-to-end tests for the F1 Telemetry Analyser."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import app as dashboard_app
import main as cli_main
from src import loader
from src.processor import (
    BRAKING_ZONE_COLUMNS,
    align_pair,
    analyze_braking_zones,
    clean_telemetry,
    compare_drivers,
    compute_time_delta,
    format_lap_time,
)
from src.visualizer import (
    plot_all,
    plot_gear_trace,
    plot_sector_times,
    plot_track_dominance,
)


class LoaderTests(unittest.TestCase):
    """Tests for data loading, caching, and offline CSV fallback."""

    def test_generate_sample_csv_and_load_csv_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "sample_telemetry.csv"
            written = loader.generate_sample_csv(path=csv_path, driver="VER")
            self.assertEqual(written, csv_path)
            self.assertTrue(csv_path.exists())

            loaded = loader.load_csv(csv_path, driver="VER")
            self.assertEqual(loaded.driver, "VER")
            self.assertEqual(loaded.meta["source"], "csv")
            self.assertGreater(loaded.lap_time, 60.0)
            self.assertEqual(len(loaded.telemetry), 480)

    def test_save_and_load_cache_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cache_file = Path(tmp_dir) / "VER_fastest_lap.csv"
            sample = loader.generate_sample(2024, "Silverstone", "Q", "VER")
            loader.save_cache(sample, cache_file)

            restored = loader.load_cache(cache_file)
            self.assertIsNotNone(restored)
            assert restored is not None
            self.assertEqual(restored.driver, "VER")
            self.assertAlmostEqual(restored.lap_time, sample.lap_time, places=6)
            self.assertEqual(len(restored.telemetry), len(sample.telemetry))

            cache_file.with_suffix(".json").write_text("{not-json", encoding="utf-8")
            self.assertIsNone(loader.load_cache(cache_file))

    def test_save_and_load_cache_driver_sidecar_and_legacy_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cache_file = Path(tmp_dir) / "LEC_fastest_lap.csv"
            sample = loader.generate_sample(2024, "Monaco", "Q", "LEC")
            sample.meta = {"source": "sample"}  # intentionally omit meta["driver"]
            loader.save_cache(sample, cache_file)

            sidecar = json.loads(cache_file.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(sidecar["driver"], "LEC")

            restored = loader.load_cache(cache_file)
            self.assertIsNotNone(restored)
            assert restored is not None
            self.assertEqual(restored.driver, "LEC")

            # Legacy sidecar without top-level "driver" falls back to meta["driver"].
            del sidecar["driver"]
            sidecar["meta"]["driver"] = "SAI"
            cache_file.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
            legacy = loader.load_cache(cache_file)
            self.assertIsNotNone(legacy)
            assert legacy is not None
            self.assertEqual(legacy.driver, "SAI")

    def test_load_cache_rejects_missing_columns_and_one_row_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cache_file = Path(tmp_dir) / "BAD_fastest_lap.csv"
            meta_payload = {"driver": "VER", "lap_time": 90.0, "sectors": {}, "meta": {}}
            cache_file.with_suffix(".json").write_text(json.dumps(meta_payload), encoding="utf-8")

            # One-row CSV is invalid.
            pd.DataFrame(
                {"distance": [0.0], "speed": [100.0], "throttle": [100.0], "brake": [0.0]}
            ).to_csv(cache_file, index=False)
            self.assertIsNone(loader.load_cache(cache_file))

            # Missing required column ("brake") is invalid.
            pd.DataFrame(
                {"distance": [0.0, 100.0], "speed": [100.0, 200.0], "throttle": [100.0, 100.0]}
            ).to_csv(cache_file, index=False)
            self.assertIsNone(loader.load_cache(cache_file))

    def test_load_csv_normalizes_unordered_rows_and_preserves_ordered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            unordered_path = Path(tmp_dir) / "unordered.csv"
            ordered_path = Path(tmp_dir) / "ordered.csv"
            ordered_df = pd.DataFrame(
                {
                    "distance": [0.0, 50.0, 100.0],
                    "speed": [36.0, 72.0, 36.0],
                    "throttle": [100.0, 100.0, 50.0],
                    "brake": [0.0, 0.0, 1.0],
                }
            )
            unordered_df = ordered_df.iloc[[2, 0, 1]].reset_index(drop=True)
            ordered_df.to_csv(ordered_path, index=False)
            unordered_df.to_csv(unordered_path, index=False)

            ordered_res = loader.load_csv(ordered_path, driver="VER")
            unordered_res = loader.load_csv(unordered_path, driver="VER")

            pd.testing.assert_frame_equal(ordered_res.telemetry, ordered_df)
            pd.testing.assert_frame_equal(unordered_res.telemetry, ordered_df)
            self.assertAlmostEqual(unordered_res.lap_time, ordered_res.lap_time, places=6)
            self.assertEqual(unordered_res.sectors, ordered_res.sectors)

    def test_no_cache_does_not_call_cache_path_or_create_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_data = Path(tmp_dir) / "data"
            tmp_raw = tmp_data / "raw"
            with (
                patch.object(loader, "DATA_DIR", tmp_data),
                patch.object(loader, "RAW_DIR", tmp_raw),
                patch.object(loader, "cache_path", wraps=loader.cache_path) as mock_cache_path,
            ):
                loader.load_fastest_lap(2024, "Silverstone", "Q", "VER", use_cache=False, offline=True)
                loader.load_driver_pair(2024, "Silverstone", "Q", "VER", "HAM", use_cache=False, offline=True)
                mock_cache_path.assert_not_called()
                self.assertFalse(tmp_raw.exists())

    def test_normalize_session_preserves_fastf1_codes(self) -> None:
        self.assertEqual(loader._normalize_session("FP1"), "FP1")
        self.assertEqual(loader._normalize_session("fp2"), "FP2")
        self.assertEqual(loader._normalize_session("SQ"), "SQ")
        self.assertEqual(loader._normalize_session("SS"), "SS")
        self.assertEqual(loader._normalize_session("sprint_qualifying"), "SQ")
        self.assertEqual(loader._normalize_session("race"), "R")
        self.assertEqual(loader._normalize_session("qualifying"), "Q")

    def test_load_driver_pair_falls_back_when_fastf1_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_data = Path(tmp_dir) / "data"
            tmp_raw = tmp_data / "raw"
            with (
                patch.object(loader, "DATA_DIR", tmp_data),
                patch.object(loader, "RAW_DIR", tmp_raw),
                patch.object(loader, "_load_fastf1_session", return_value=None) as mock_ff1,
            ):
                lap_a, lap_b = loader.load_driver_pair(
                    2024, "Silverstone", "Q", "VER", "HAM", use_cache=True, offline=False
                )
                mock_ff1.assert_called_once()
                self.assertEqual(lap_a.meta["source"], "sample")
                self.assertEqual(lap_b.meta["source"], "sample")
                self.assertNotAlmostEqual(lap_a.lap_time, lap_b.lap_time)
                self.assertTrue((tmp_data / "sample_telemetry.csv").exists())


class ProcessorTests(unittest.TestCase):
    """Tests for telemetry cleaning, alignment, and delta integration."""

    def test_clean_telemetry_normalizes_booleans_and_preserves_rows(self) -> None:
        raw = pd.DataFrame(
            {
                "distance": [200.0, 0.0, 100.0, 100.0, 300.0],
                "speed": [450.0, 100.0, np.nan, 180.0, -5.0],
                "throttle": [110.0, 80.0, 90.0, 95.0, -10.0],
                "brake": ["True", "False", "False", "True", "False"],
                "drs": [np.nan, np.nan, np.nan, np.nan, np.nan],
            }
        )
        cleaned = clean_telemetry(raw)
        self.assertEqual(len(cleaned), 4)
        self.assertTrue(cleaned["distance"].is_monotonic_increasing)
        self.assertLessEqual(cleaned["speed"].max(), 400.0)
        self.assertGreaterEqual(cleaned["speed"].min(), 0.0)
        self.assertLessEqual(cleaned["throttle"].max(), 100.0)
        self.assertGreaterEqual(cleaned["throttle"].min(), 0.0)
        self.assertEqual(cleaned["brake"].iloc[0], 0.0)
        self.assertEqual(cleaned["brake"].iloc[2], 1.0)

    def test_clean_telemetry_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            clean_telemetry(pd.DataFrame({"distance": [0.0, 10.0], "speed": [100.0, 110.0]}))
        with self.assertRaises(ValueError):
            clean_telemetry(
                pd.DataFrame(
                    {
                        "distance": [0.0],
                        "speed": [100.0],
                        "throttle": [100.0],
                        "brake": [0.0],
                    }
                )
            )

    def test_compute_time_delta_constant_speed_exact(self) -> None:
        lap_fast = pd.DataFrame(
            {
                "distance": [0.0, 50.0, 100.0],
                "speed": [72.0, 72.0, 72.0],
                "throttle": [100.0, 100.0, 100.0],
                "brake": [0.0, 0.0, 0.0],
            }
        )
        lap_slow = pd.DataFrame(
            {
                "distance": [0.0, 50.0, 100.0],
                "speed": [36.0, 36.0, 36.0],
                "throttle": [100.0, 100.0, 100.0],
                "brake": [0.0, 0.0, 0.0],
            }
        )
        time_fast, delta = compute_time_delta(lap_fast, lap_slow)
        np.testing.assert_allclose(time_fast, [0.0, 2.5, 5.0])
        np.testing.assert_allclose(delta, [0.0, -2.5, -5.0])

    def test_align_pair_and_compare_drivers(self) -> None:
        lap_a = loader.generate_sample(2024, "Silverstone", "Q", "VER", lap_length_m=5000.0, samples=300)
        lap_b = loader.generate_sample(2024, "Silverstone", "Q", "HAM", lap_length_m=5200.0, samples=420)
        aligned_a, aligned_b, grid = align_pair(
            clean_telemetry(lap_a.telemetry),
            clean_telemetry(lap_b.telemetry),
            samples=250,
        )
        self.assertEqual(len(grid), 250)
        self.assertAlmostEqual(float(grid[-1]), 5000.0)
        self.assertEqual(len(aligned_a), len(aligned_b))

        result = compare_drivers(lap_a, lap_b, samples=250)
        self.assertEqual(len(result.distance), 250)
        self.assertEqual(result.time_a[0], 0.0)
        self.assertEqual(result.delta[0], 0.0)
        self.assertEqual(format_lap_time(97.125), "1:37.125")
        self.assertEqual(format_lap_time(float("nan")), "n/a")

    def test_compare_drivers_computes_max_speed_before_resampling(self) -> None:
        # Sharp speed peak at 50 m lies between the 3-point grid samples [0, 50, 100]?
        # Put peak at 45 m and resample to 3 points [0, 50, 100]: interpolation misses 340 km/h!
        raw_a = pd.DataFrame(
            {
                "distance": [0.0, 45.0, 100.0],
                "speed": [200.0, 340.0, 200.0],
                "throttle": [100.0, 100.0, 100.0],
                "brake": [0.0, 0.0, 0.0],
            }
        )
        raw_b = pd.DataFrame(
            {
                "distance": [0.0, 55.0, 100.0],
                "speed": [200.0, 310.0, 200.0],
                "throttle": [100.0, 100.0, 100.0],
                "brake": [0.0, 0.0, 0.0],
            }
        )
        lap_a = loader.TelemetryData(driver="VER", telemetry=raw_a, lap_time=1.5)
        lap_b = loader.TelemetryData(driver="HAM", telemetry=raw_b, lap_time=1.6)

        result = compare_drivers(lap_a, lap_b, samples=3)
        self.assertEqual(result.summary["max_speed_a"], 340.0)
        self.assertEqual(result.summary["max_speed_b"], 310.0)
        self.assertLess(float(result.lap_a["speed"].max()), 340.0)
        self.assertEqual(len(result.lap_a), 3)

    def test_analyze_braking_zones_detects_zones_and_ignores_minor_dabs(self) -> None:
        dist = np.linspace(0.0, 1000.0, 101)  # 10 m step
        speed_a = np.full(101, 300.0)
        brake_a = np.zeros(101)
        # Minor dab around 100 m (speed drop 10 km/h < 30 km/h) -> ignored
        brake_a[10:12] = 0.8
        speed_a[10:13] = [295.0, 290.0, 295.0]
        # Major zone 1: A brakes at 320 m (idx 32), min speed 115 km/h at 400 m (idx 40)
        brake_a[32:40] = 1.0
        speed_a[32:41] = np.linspace(300.0, 115.0, 9)
        speed_a[41:50] = np.linspace(135.0, 300.0, 9)

        speed_b = np.full(101, 300.0)
        brake_b = np.zeros(101)
        # Major zone 1: B brakes at 300 m (idx 30), min speed 100 km/h at 400 m (idx 40)
        brake_b[30:40] = 1.0
        speed_b[30:41] = np.linspace(300.0, 100.0, 11)
        speed_b[41:50] = np.linspace(125.0, 300.0, 9)

        df_a = pd.DataFrame(
            {"distance": dist, "speed": speed_a, "throttle": np.full(101, 100.0), "brake": brake_a}
        )
        df_b = pd.DataFrame(
            {"distance": dist, "speed": speed_b, "throttle": np.full(101, 100.0), "brake": brake_b}
        )
        result = compare_drivers(
            loader.TelemetryData("VER", df_a, 15.0),
            loader.TelemetryData("HAM", df_b, 15.5),
            samples=101,
        )
        zones = analyze_braking_zones(result)
        self.assertEqual(list(zones.columns), BRAKING_ZONE_COLUMNS)
        self.assertEqual(len(zones), 1)
        self.assertAlmostEqual(float(zones.iloc[0]["brake_start_a"]), 320.0, places=1)
        self.assertAlmostEqual(float(zones.iloc[0]["brake_start_b"]), 300.0, places=1)
        self.assertAlmostEqual(float(zones.iloc[0]["brake_start_delta_m"]), 20.0, places=1)
        self.assertAlmostEqual(float(zones.iloc[0]["min_speed_a"]), 115.0, places=1)
        self.assertAlmostEqual(float(zones.iloc[0]["min_speed_b"]), 100.0, places=1)
        self.assertAlmostEqual(float(zones.iloc[0]["min_speed_delta"]), 15.0, places=1)

        # Sample telemetry produces 10 corners, and flat-out lap produces empty DataFrame.
        sample_res = compare_drivers(
            loader.generate_sample(2024, "Silverstone", "Q", "VER"),
            loader.generate_sample(2024, "Silverstone", "Q", "HAM"),
        )
        self.assertGreaterEqual(len(sample_res.braking_zones), 8)

        flat_df = pd.DataFrame(
            {
                "distance": [0.0, 100.0, 200.0],
                "speed": [300.0, 300.0, 300.0],
                "throttle": [100.0, 100.0, 100.0],
                "brake": [0.0, 0.0, 0.0],
            }
        )
        flat_res = compare_drivers(
            loader.TelemetryData("VER", flat_df, 2.4),
            loader.TelemetryData("HAM", flat_df, 2.4),
            samples=10,
        )
        self.assertTrue(flat_res.braking_zones.empty)
        self.assertEqual(list(flat_res.braking_zones.columns), BRAKING_ZONE_COLUMNS)


class VisualizerAndCliTests(unittest.TestCase):
    """Tests for Matplotlib rendering and CLI execution."""

    def test_plot_all_and_nan_sectors(self) -> None:
        lap_a = loader.generate_sample(2024, "Silverstone", "Q", "VER")
        lap_b = loader.generate_sample(2024, "Silverstone", "Q", "HAM")
        lap_a.sectors = {"sector1": float("nan"), "sector2": float("nan"), "sector3": float("nan")}
        lap_b.sectors = {"sector1": float("nan"), "sector2": float("nan"), "sector3": float("nan")}
        result = compare_drivers(lap_a, lap_b, samples=200)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            charts = plot_all(result, out_dir)
            self.assertEqual(
                set(charts.keys()),
                {"speed", "throttle_brake", "lap_delta", "sectors", "gear"},
            )
            for path in charts.values():
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 1000)

            nan_sector_chart = plot_sector_times(result, out_dir / "nan_sectors.png")
            self.assertTrue(nan_sector_chart.exists())

    def test_plot_gear_trace_and_missing_gear_validation(self) -> None:
        lap_a = loader.generate_sample(2024, "Silverstone", "Q", "VER")
        lap_b = loader.generate_sample(2024, "Silverstone", "Q", "HAM")
        result = compare_drivers(lap_a, lap_b, samples=150)

        with tempfile.TemporaryDirectory() as tmp_dir:
            chart = plot_gear_trace(result, Path(tmp_dir) / "gear_trace.png")
            self.assertTrue(chart.exists())
            self.assertGreater(chart.stat().st_size, 1000)

        result.lap_a = result.lap_a.drop(columns=["gear"])
        with self.assertRaises(ValueError):
            plot_gear_trace(result)

    def test_plot_track_dominance_when_xy_present_and_missing_xy(self) -> None:
        angles = np.linspace(0.0, 2.0 * np.pi, 100)
        x_coords = 500.0 * np.cos(angles)
        y_coords = 300.0 * np.sin(angles)
        distance = np.linspace(0.0, 3000.0, 100)

        df_a = pd.DataFrame(
            {
                "distance": distance,
                "speed": np.where(angles < np.pi, 260.0, 200.0),
                "throttle": np.full(100, 100.0),
                "brake": np.zeros(100),
                "nGear": np.full(100, 6.0),
                "X": x_coords,
                "Y": y_coords,
            }
        )
        df_b = pd.DataFrame(
            {
                "distance": distance,
                "speed": np.where(angles < np.pi, 220.0, 240.0),
                "throttle": np.full(100, 100.0),
                "brake": np.zeros(100),
                "nGear": np.full(100, 5.0),
                "X": x_coords,
                "Y": y_coords,
            }
        )
        lap_a = loader.TelemetryData(driver="VER", telemetry=df_a, lap_time=50.0)
        lap_b = loader.TelemetryData(driver="HAM", telemetry=df_b, lap_time=51.0)
        result = compare_drivers(lap_a, lap_b, samples=120)

        self.assertIn("X", result.lap_a.columns)
        self.assertIn("Y", result.lap_a.columns)
        self.assertIn("gear", result.lap_a.columns)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            charts = plot_all(result, out_dir)
            self.assertIn("track_dominance", charts)
            self.assertTrue(charts["track_dominance"].exists())
            self.assertGreater(charts["track_dominance"].stat().st_size, 1000)

            direct = plot_track_dominance(result, out_dir / "direct_dom.png")
            self.assertTrue(direct.exists())

        no_xy = compare_drivers(
            loader.generate_sample(2024, "Silverstone", "Q", "VER"),
            loader.generate_sample(2024, "Silverstone", "Q", "HAM"),
            samples=100,
        )
        with self.assertRaises(ValueError):
            plot_track_dominance(no_xy)

    def test_parse_args_defaults_and_phase2_flags(self) -> None:
        defaults = cli_main.parse_args([])
        self.assertEqual(defaults.year, 2024)
        self.assertEqual(defaults.gp, "Silverstone")
        self.assertEqual(defaults.session, "Q")
        self.assertEqual(defaults.d1, "VER")
        self.assertEqual(defaults.d2, "HAM")
        self.assertFalse(defaults.offline)

        custom = cli_main.parse_args(
            [
                "--year",
                "2023",
                "--gp",
                "Monaco",
                "--session",
                "SQ",
                "--d1",
                "LEC",
                "--d2",
                "SAI",
                "--offline",
            ]
        )
        self.assertEqual(custom.year, 2023)
        self.assertEqual(custom.gp, "Monaco")
        self.assertEqual(custom.session, "SQ")
        self.assertEqual(custom.d1, "LEC")
        self.assertEqual(custom.d2, "SAI")
        self.assertTrue(custom.offline)

    def test_main_cli_offline_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            out_dir = tmp_root / "out"
            with patch.object(loader, "DATA_DIR", tmp_root / "data"):
                exit_code = cli_main.main(
                    ["--offline", "--no-cache", "--samples", "300", "--output-dir", str(out_dir)]
                )
            self.assertEqual(exit_code, 0)
            for filename in (
                "speed_trace.png",
                "throttle_brake.png",
                "lap_delta.png",
                "sector_times.png",
                "gear_trace.png",
            ):
                chart = out_dir / filename
                self.assertTrue(chart.exists())
                self.assertGreater(chart.stat().st_size, 1000)

    def test_dashboard_table_formatting_and_app_smoke(self) -> None:
        from streamlit.testing.v1 import AppTest

        sample_res = compare_drivers(
            loader.generate_sample(2024, "Silverstone", "Q", "VER"),
            loader.generate_sample(2024, "Silverstone", "Q", "HAM"),
        )
        table = dashboard_app.format_braking_table(sample_res, sample_res.braking_zones)
        self.assertFalse(table.empty)
        self.assertIn("Zone", table.columns)
        self.assertIn("Min Speed Delta (km/h)", table.columns)

        app_path = Path(__file__).resolve().parent.parent / "app.py"
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_data = Path(tmp_dir) / "data"
            with (
                patch.object(loader, "DATA_DIR", tmp_data),
                patch.object(loader, "RAW_DIR", tmp_data / "raw"),
                patch.object(dashboard_app, "DATA_DIR", tmp_data),
                patch.object(loader, "_load_fastf1_session", return_value=None),
            ):
                at = AppTest.from_file(str(app_path))
                at.run(timeout=30)
                self.assertFalse(at.exception)
                at.sidebar.checkbox[0].check().run(timeout=30)
                self.assertFalse(at.exception)
                self.assertGreaterEqual(len(at.metric), 5)
                self.assertGreaterEqual(len(at.dataframe), 1)


if __name__ == "__main__":
    unittest.main()
