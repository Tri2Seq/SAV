import json

from evaluation.summarize_s3l_stages import main


def _write_result(path, value):
    metrics = {
        "abs_rel": value, "sq_rel": value, "rmse": value, "rmse_log": value,
        "depth_mae_mm": value, "epe_px": value, "bad2": value,
        "delta1": 1.0 - value, "delta2": 1.0 - value, "delta3": 1.0 - value,
    }
    path.write_text(json.dumps({
        "macro_equal_clip": metrics,
        "pooled_valid_pixel": metrics,
        "per_clip": {"d8k0": {**metrics, "valid_pixels": 1, "frames": 1}},
    }))


def test_stage_summary_keeps_macro_and_pooled_separate(tmp_path, monkeypatch):
    inputs = [tmp_path / f"stage{stage}.json" for stage in (1, 2, 3)]
    for path, value in zip(inputs, (0.3, 0.2, 0.1)):
        _write_result(path, value)
    output, table = tmp_path / "summary.json", tmp_path / "table.tex"
    monkeypatch.setattr("sys.argv", [
        "summarize", "--stage1", str(inputs[0]), "--stage2", str(inputs[1]),
        "--stage3", str(inputs[2]), "--output", str(output), "--latex-output", str(table),
    ])
    main()
    result = json.loads(output.read_text())
    comparison = result["comparisons_relative_percent"]["Stage 1 stereo -> Stage 2 stereo-video"]
    assert comparison["macro_equal_clip"]["rmse"] > 33.3
    assert comparison["positive_clips_depth_mae"] == 1
    assert "Stage 3 mono-video" in table.read_text()
