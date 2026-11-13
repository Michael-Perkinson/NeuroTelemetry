from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from src.controllers.photometry_controller import (
    load_photometry_data,
    run_photometry_pipeline,
)

DATA_ROOT = Path("data") / "Andys"
PHOTOMETRY_PATH = DATA_ROOT / "2025-07-16 VP3 MET DIESTRUS SALINE_Data OPTION 2 INC.csv"
TELEMETRY_PATH = DATA_ROOT / "2025-07-16 VP3 Saline TEMP and ACT ascii.csv"


@pytest.fixture(autouse=True)
def _ignore_windows_path_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep pytest's long temporary paths from triggering the MAX_PATH guard."""
    from src.core import output_paths

    monkeypatch.setattr(output_paths, "_windows_path_budget", lambda: None)


def _run_pipeline(
    output_path: Path, log_callback, generate_report: bool = False
) -> dict | None:
    photometry_df, telemetry_df = load_photometry_data(
        PHOTOMETRY_PATH,
        TELEMETRY_PATH,
    )

    return run_photometry_pipeline(
        telemetry_df=telemetry_df,
        photometry_df=photometry_df,
        photometry_start_time="16/07/2025 11:08:00 AM",
        injection_sec=2820,
        pre_min=30,
        post_min=360,
        bin_min=30,
        telemetry_path=output_path,
        log_callback=log_callback,
        generate_report=generate_report,
    )


def test_load_photometry_data_includes_import_error_in_user_message(
    tmp_path: Path,
) -> None:
    photometry_path = tmp_path / "photometry.csv"
    telemetry_path = tmp_path / "telemetry.csv"
    photometry_path.write_text("time,dFoF_465\n0,1\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="must contain a '# t_min' or 't_min'"):
        load_photometry_data(photometry_path, telemetry_path)


def test_photometry_pipeline_rejects_fractional_bin_size(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="positive finite integer"):
        run_photometry_pipeline(
            telemetry_df=pd.DataFrame(),
            photometry_df=pd.DataFrame(),
            photometry_start_time="16/07/2025 11:08:00 AM",
            injection_sec=0,
            pre_min=1,
            post_min=1,
            bin_min=1.5,
            telemetry_path=tmp_path / "telemetry.csv",
        )


def _config_status(analysis_folder: Path) -> dict:
    config_path = next(analysis_folder.glob("analysis_config_*.json"))
    return json.loads(config_path.read_text(encoding="utf-8"))


def test_photometry_pipeline_creates_only_full_trace_plot_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.controllers.photometry_controller as controller

    monkeypatch.setattr(
        controller,
        "process_telemetry_to_aligned_frame",
        lambda *args, **kwargs: {"Temp": pd.DataFrame(), "Activity": pd.DataFrame()},
    )
    monkeypatch.setattr(controller, "get_time_bounds", lambda _df: (0.0, 60.0))
    monkeypatch.setattr(controller, "compute_time_window", lambda *args: (0.0, 60.0))
    monkeypatch.setattr(controller, "filter_df_by_time", lambda df, *_: df)
    monkeypatch.setattr(controller, "trim_to_window", lambda df, *_: df)
    monkeypatch.setattr(
        controller,
        "analyse_photometry_peaks",
        lambda *_args, **_kwargs: (pd.DataFrame(), [], {}),
    )
    monkeypatch.setattr(controller, "prepare_raw_data", lambda *args: pd.DataFrame())
    monkeypatch.setattr(controller, "make_bin_edges", lambda *_args: [])
    monkeypatch.setattr(controller, "bin_signal", lambda *_args: pd.DataFrame())
    monkeypatch.setattr(controller, "bin_peaks", lambda *_args: pd.DataFrame())
    monkeypatch.setattr(
        controller,
        "combine_signal_bins",
        lambda *_args: pd.DataFrame(),
    )
    monkeypatch.setattr(
        controller, "export_full_time_range_plot", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        controller, "export_binned_data_to_excel", lambda **kwargs: None
    )

    result = run_photometry_pipeline(
        telemetry_df=pd.DataFrame(),
        photometry_df=pd.DataFrame({"TimeSinceReference": [0.0], "dFoF_465": [1.0]}),
        photometry_start_time="16/07/2025 11:08:00 AM",
        injection_sec=0,
        pre_min=1,
        post_min=1,
        bin_min=1,
        telemetry_path=tmp_path / "telemetry.csv",
    )

    assert result is not None
    plot_root = result["analysis_folder"].with_suffix("")
    assert (plot_root / "full_trace").is_dir()
    assert not (plot_root / "html").exists()
    assert not (plot_root / "svg").exists()


def test_photometry_report_failure_does_not_block_core_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.controllers.photometry_controller as controller

    monkeypatch.setattr(
        controller,
        "process_telemetry_to_aligned_frame",
        lambda *args, **kwargs: {"Temp": pd.DataFrame(), "Activity": pd.DataFrame()},
    )
    monkeypatch.setattr(controller, "get_time_bounds", lambda _df: (0.0, 60.0))
    monkeypatch.setattr(controller, "compute_time_window", lambda *args: (0.0, 60.0))
    monkeypatch.setattr(controller, "filter_df_by_time", lambda df, *_: df)
    monkeypatch.setattr(controller, "trim_to_window", lambda df, *_: df)
    monkeypatch.setattr(
        controller,
        "analyse_photometry_peaks",
        lambda *_args, **_kwargs: (pd.DataFrame(), [], {}),
    )
    monkeypatch.setattr(
        controller,
        "prepare_raw_data",
        lambda *args: pd.DataFrame({"TimeRel": [0.0], "dFoF_465": [1.0]}),
    )
    monkeypatch.setattr(
        controller,
        "build_report",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("report boom")),
    )
    monkeypatch.setattr(controller, "make_bin_edges", lambda *_args: [])
    monkeypatch.setattr(controller, "bin_signal", lambda *_args: pd.DataFrame())
    monkeypatch.setattr(controller, "bin_peaks", lambda *_args: pd.DataFrame())
    monkeypatch.setattr(
        controller,
        "combine_signal_bins",
        lambda *_args: pd.DataFrame(),
    )
    monkeypatch.setattr(
        controller, "export_full_time_range_plot", lambda *args, **kwargs: None
    )
    calls = []

    def fake_excel(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(controller, "export_binned_data_to_excel", fake_excel)

    result = run_photometry_pipeline(
        telemetry_df=pd.DataFrame(),
        photometry_df=pd.DataFrame({"TimeSinceReference": [0.0], "dFoF_465": [1.0]}),
        photometry_start_time="16/07/2025 11:08:00 AM",
        injection_sec=0,
        pre_min=1,
        post_min=1,
        bin_min=1,
        telemetry_path=tmp_path / "telemetry.csv",
        gap_min=0,
        generate_report=True,
    )

    assert result is not None
    assert result["report"] is None
    assert "report boom" in result["report_error"]
    assert calls


def test_report_gap_validation_does_not_abort_core_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.controllers.photometry_controller as controller

    calls: list[dict] = []

    def fake_steps(**kwargs):
        calls.append(kwargs)
        return {"report": None}

    monkeypatch.setattr(controller, "_run_photometry_steps", fake_steps)

    result = run_photometry_pipeline(
        telemetry_df=pd.DataFrame(),
        photometry_df=pd.DataFrame(),
        photometry_start_time="16/07/2025 11:08:00 AM",
        injection_sec=0,
        pre_min=1,
        post_min=1,
        bin_min=1,
        telemetry_path=tmp_path / "telemetry.csv",
        gap_min=2.5,
        generate_report=True,
    )

    assert result == {"report": None}
    assert calls and calls[0]["gap_min"] == 2.5
    assert calls[0]["generate_report"] is True


def test_photometry_manifest_records_no_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "src.controllers.photometry_controller.process_telemetry_to_aligned_frame",
        lambda *args, **kwargs: {},
    )
    monkeypatch.setattr(
        "src.controllers.photometry_controller.compute_time_window",
        lambda *args, **kwargs: (10.0, 11.0),
    )
    telemetry_path = tmp_path / "telemetry.csv"
    photometry = pd.DataFrame({"TimeSinceReference": [0.0], "dFoF_465": [1.0]})

    result = run_photometry_pipeline(
        telemetry_df=pd.DataFrame(),
        photometry_df=photometry,
        photometry_start_time="16/07/2025 11:08:00 AM",
        injection_sec=0,
        pre_min=1,
        post_min=1,
        bin_min=1,
        telemetry_path=telemetry_path,
    )

    assert result is None
    folder = tmp_path / "extracted_data" / "telemetry_PhotometryAnalysis"
    manifest = _config_status(folder)
    assert manifest["ConfigSchemaVersion"] == 2
    assert manifest["AnalysisStatus"] == "no_data"


def test_photometry_manifest_records_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args, **kwargs):
        raise ValueError("bad telemetry")

    monkeypatch.setattr(
        "src.controllers.photometry_controller.process_telemetry_to_aligned_frame",
        fail,
    )
    telemetry_path = tmp_path / "telemetry.csv"
    photometry = pd.DataFrame({"TimeSinceReference": [0.0], "dFoF_465": [1.0]})

    with pytest.raises(ValueError, match="bad telemetry"):
        run_photometry_pipeline(
            telemetry_df=pd.DataFrame(),
            photometry_df=photometry,
            photometry_start_time="16/07/2025 11:08:00 AM",
            injection_sec=0,
            pre_min=1,
            post_min=1,
            bin_min=1,
            telemetry_path=telemetry_path,
        )

    folder = tmp_path / "extracted_data" / "telemetry_PhotometryAnalysis"
    status = _config_status(folder)
    assert status["AnalysisStatus"] == "failed"
    assert status["ErrorMessage"] == "bad telemetry"


@pytest.mark.skipif(
    os.getenv("RUN_PIPELINE_SMOKE") != "1"
    or not PHOTOMETRY_PATH.exists()
    or not TELEMETRY_PATH.exists(),
    reason="Set RUN_PIPELINE_SMOKE=1 and provide sample photometry data to run.",
)
def test_photometry_pipeline_smoke(local_tmpdir: Path) -> None:
    output_path = local_tmpdir / "photometry"
    results = _run_pipeline(
        output_path=output_path, log_callback=lambda _msg: None, generate_report=True
    )

    assert results is not None
    assert "summary" in results
    assert "signal_binned" in results
    assert "peaks_binned" in results
    assert results["analysis_folder"].exists()
    assert results["report"] is not None
    assert results["report_paths"]["html"].is_file()
    assert results["report_paths"]["trace"].is_file()
    assert results["report_error"] is None


if __name__ == "__main__":
    if not PHOTOMETRY_PATH.exists() or not TELEMETRY_PATH.exists():
        raise SystemExit(f"Sample photometry dataset not available under {DATA_ROOT}")

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    manual_output_path = Path("test_outputs") / f"photometry_run_{timestamp}"
    _run_pipeline(output_path=manual_output_path, log_callback=print)
