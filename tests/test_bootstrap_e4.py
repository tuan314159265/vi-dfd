import pytest

from bench.bootstrap_e4 import paired_bootstrap_fp32_vs_int8
from dfd.metrics import component_error_rates, word_accuracy


def test_paired_bootstrap_zero_difference_when_identical():
    gts = ["tiếng", "việt", "đẹp", "quá", "học", "sâu"]
    preds = ["tiêng", "việt", "đẹp", "qua", "học", "sầu"]
    res = paired_bootstrap_fp32_vs_int8(preds, preds, gts, resamples=200, seed=42)
    assert res["word_acc"]["delta"] == 0.0
    assert res["word_acc"]["delta_ci95"] == [0.0, 0.0]
    for comp in ("base_er", "modifier_er", "tone_er"):
        assert res[comp]["abs_delta"] == 0.0
        assert res[comp]["abs_delta_ci95"] == [0.0, 0.0]


def test_paired_bootstrap_point_estimates_match_shared_metrics():
    gts = ["tiếng", "việt", "người", "nước", "nam", "đồng"]
    fp32 = ["tiếng", "viẹt", "ngươi", "nước", "nam", "đông"]
    int8 = ["tiêng", "viẹt", "ngươi", "nưóc", "nam", "đông"]

    res = paired_bootstrap_fp32_vs_int8(fp32, int8, gts, resamples=300, seed=42)
    er32 = component_error_rates(fp32, gts)
    er8 = component_error_rates(int8, gts)

    assert res["word_acc"]["fp32"] == pytest.approx(word_accuracy(fp32, gts))
    assert res["word_acc"]["int8"] == pytest.approx(word_accuracy(int8, gts))
    for comp in ("base_er", "modifier_er", "tone_er"):
        assert res[comp]["fp32"] == pytest.approx(er32[comp])
        assert res[comp]["int8"] == pytest.approx(er8[comp])
        if er32[comp] > 0:
            expected_rel = (er8[comp] - er32[comp]) / er32[comp]
            assert res[comp]["rel_change"] == pytest.approx(expected_rel)
            lo, hi = res[comp]["rel_change_ci95"]
            assert lo <= hi


def test_paired_bootstrap_deterministic_with_seed():
    gts = ["tiếng", "việt", "đẹp", "quá", "học", "sâu"]
    fp32 = ["tiêng", "viẹt", "bẹp", "quá", "học", "sâu"]
    int8 = ["tiêng", "viẹt", "bẹp", "qua", "học", "sầu"]
    r1 = paired_bootstrap_fp32_vs_int8(fp32, int8, gts, resamples=250, seed=42)
    r2 = paired_bootstrap_fp32_vs_int8(fp32, int8, gts, resamples=250, seed=42)
    assert r1 == r2
    for comp in ("base_er", "modifier_er", "tone_er"):
        assert r1[comp]["rel_change"] is not None
        assert r1[comp]["rel_change_ci95"] is not None
