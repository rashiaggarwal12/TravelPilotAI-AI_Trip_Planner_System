from eval.gate import check

SUMMARIES = {"monitoring": {"weather": {"recall": 0.91, "dupes": 0}}, "stored": {"rate": 68.4}}


def test_gate_passes_within_bounds():
    assert check(SUMMARIES, {"monitoring": {"weather.recall": {"min": 0.88}, "weather.dupes": {"max": 0}}}) == []


def test_gate_reports_each_regression_and_missing_metric():
    failures = check(SUMMARIES, {
        "monitoring": {"weather.recall": {"min": 0.95}, "weather.gone": {"min": 1}},
        "stored": {"rate": {"min": 68.4, "max": 68.0}},
    })
    assert len(failures) == 3
    assert any("below the minimum 0.95" in f for f in failures)
    assert any("missing" in f for f in failures)
    assert any("above the maximum 68.0" in f for f in failures)
