"""Per-point wall time and peak memory log."""
import json

import numpy as np

from openea_benchmark.point_timing import LOG_NAME, timed_point


def test_timed_point_writes_one_line_with_its_own_peak(tmp_path):
    with timed_point(tmp_path, stage="x", request_id="r1") as t:
        a = np.ones((4000, 4000))        # 128 MB
        t["status"] = "COMPLETED"
        del a
    with timed_point(tmp_path, stage="x", request_id="r2") as t:
        t["status"] = "COMPLETED"
    lines = [json.loads(l) for l in (tmp_path / LOG_NAME).read_text().splitlines()]
    assert [l["request_id"] for l in lines] == ["r1", "r2"]
    assert lines[0]["status"] == "COMPLETED" and lines[0]["wall_seconds"] >= 0
    if lines[0]["peak_rss_mb"] is not None and lines[1]["peak_rss_mb"] is not None:
        assert lines[0]["peak_rss_mb"] > lines[1]["peak_rss_mb"] + 50     # the reset made the peak per point


def test_no_log_dir_writes_nothing(tmp_path):
    with timed_point(None, stage="x"):
        pass
    assert not (tmp_path / LOG_NAME).exists()
