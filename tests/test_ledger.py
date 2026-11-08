"""Tests for lumis-ledger. Run: python -m pytest -q"""
import math
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import lumis_ledger as ll


def test_estimate_matches_sdk_figures_at_64():
    e = ll.lumis_estimate(64, 1e9)
    assert e["mzis"] == 4032
    assert e["macs"] == 4096
    assert math.isclose(e["p_static"], 7.000, abs_tol=1e-3)      # 6.8 + 4032*(0.2/4032)
    assert math.isclose(e["p_digital"], 18.8416, abs_tol=1e-3)   # 4096*4.6e-12*1e9
    assert math.isclose(e["breakeven"], 3.7149e8, rel_tol=1e-3)


def test_estimate_small_mesh_loses():
    e = ll.lumis_estimate(8, 1e9)
    assert e["mzis"] == 56   # 8*7, matches lumis-nano two-mesh count
    assert math.isclose(e["p_static"], 6.8028, abs_tol=1e-3)
    assert e["breakeven"] > e["rate_hz"]  # a tiny mesh does not win at 1e9


def test_estimate_constants_match_lumis_nano():
    # the whole point: these must equal the SDK's honest ledger constants
    assert ll.P_DRIVE_LASER == 6.8
    assert math.isclose(ll.HOLD_PER_MZI, 0.2 / 4032)
    assert ll.E_MAC_DIGITAL == 4.6e-12


def test_sample_returns_expected_keys():
    s = ll.sample(interval=0.1)
    for k in ("cpu_busy", "consumers", "mem_used_gb", "mem_total_gb", "watts"):
        assert k in s
    assert 0.0 <= s["cpu_busy"] <= 100.0 * (s["ncpu"] + 1)
    assert s["mem_total_gb"] > 0


def test_power_reading_is_float_or_none():
    w = ll.read_rapl_power(interval=0.05)
    assert w is None or (isinstance(w, float) and w >= 0)
