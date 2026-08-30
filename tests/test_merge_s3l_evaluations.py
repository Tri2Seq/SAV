import json

from evaluation.merge_s3l_evaluations import main


def _shard(path, clip, error):
    count = 2
    stats = {
        "count": count,
        "frames": 1,
        "abs_rel_sum": error,
        "depth_abs_error_sum": error,
        "sq_rel_sum": error,
        "squared_error_sum": error * error,
        "squared_log_error_sum": error * error,
        "delta1_count": 1,
        "delta2_count": 1,
        "delta3_count": 2,
        "disparity_count": count,
        "disparity_abs_error_sum": error,
        "disparity_bad2_count": 0,
    }
    from evaluation.evaluate_s3l_reproduction import DepthMetricAccumulator
    row = DepthMetricAccumulator(**stats).finalize()
    path.write_text(json.dumps({
        "protocol": {"checkpoint_epoch": 50, "model_stage": 3, "output_branch": "monocular_temporal_distilled"},
        "per_clip": {clip: row},
        "sufficient_statistics": {clip: stats},
    }))


def test_merge_disjoint_shards(tmp_path, monkeypatch):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    output = tmp_path / "merged.json"
    _shard(first, "d8k0", 2.0)
    _shard(second, "d9k0", 4.0)
    monkeypatch.setattr("sys.argv", ["merge", str(first), str(second), "--output", str(output)])
    main()
    result = json.loads(output.read_text())
    assert result["protocol"]["clips"] == 2
    assert result["protocol"]["frames"] == 2
    assert result["macro_equal_clip"]["depth_mae_mm"] == 1.5
    assert result["pooled_valid_pixel"]["depth_mae_mm"] == 1.5
