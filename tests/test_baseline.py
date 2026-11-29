"""Tests for the GPU baseline. They run without a GPU: a fake meter and a fake
clock stand in for NVML, and the PyTorch tests run on the CPU when PyTorch is
installed. Run: python -m pytest -q"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import lumis_baseline as lb
import lumis_ledger as ll


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


class FakeMeter(lb.Meter):
    """A board drawing `watts` whenever the fake clock moves."""
    method = "nvml_energy_counter"
    measures_energy = True

    def __init__(self, clock, watts=300.0, counter=True):
        self.clock, self.watts, self.counter = clock, watts, counter
        if not counter:
            self.method = "nvml_power_sampling"

    def energy_j(self):
        return self.clock() * self.watts if self.counter else None

    def power_w(self):
        return self.watts

    def info(self):
        return {"gpu": "Fake GPU"}


def fake_workload(clock, seconds_per_step, ops=1000, latency_sensitive=False, name="fake"):
    return lb.Workload(name, "fake", ops, lambda: clock.advance(seconds_per_step), 1, "n/a", latency_sensitive)


# -------------------------------------------------------------------- counting
def test_matmul_ops_are_two_per_multiply_accumulate():
    assert lb.ops_matmul(64, 64, 1) == 8192
    assert lb.ops_matmul(8192, 8192, 8192) == 2 * 8192 ** 3


def test_transformer_ops_match_the_usual_bert_base_figure():
    # BERT-base, sequence 128, batch 1: about 11.2 billion multiply-accumulates (22.3 GFLOPs) in matmuls
    ops = lb.ops_transformer(12, 768, 3072, 1, 128)
    assert ops == 2 * 12 * (128 * (4 * 768 ** 2 + 2 * 768 * 3072) + 2 * 128 * 128 * 768)
    assert 22.0e9 < ops < 22.6e9
    assert lb.ops_transformer(12, 768, 3072, 32, 128) == 32 * ops


def test_integration_and_percentiles():
    assert lb.integrate([(0, 100), (1, 100), (3, 200)]) == pytest.approx(100 + 300)
    assert lb.integrate([(0, 5)]) is None
    xs = list(range(1, 101))
    assert lb.percentile(xs, 50) == 50 and lb.percentile(xs, 99) == 99 and lb.percentile([], 50) is None


# ------------------------------------------------------------------- measuring
def test_energy_comes_from_the_counter_and_gives_joules_per_op():
    clk = FakeClock()
    m = FakeMeter(clk, watts=300.0)
    w = fake_workload(clk, 1e-3, ops=1000)
    r = lb.run_workload(w, m, None, "cpu", min_seconds=2.0, warmup=3, clock=clk)
    assert r["energy_method"] == "nvml_energy_counter"
    assert r["seconds"] >= 2.0
    assert r["joules"] == pytest.approx(300.0 * r["seconds"], rel=1e-9)
    res = lb.summarise(w, r, idle_w=60.0)
    # 300 W for 1 ms is 0.3 J per step of 1,000 ops: 3e-4 J, or 3e8 pJ, per op
    assert res["pj_per_op_gross"] == pytest.approx(300 * 1e-3 / 1000 * 1e12, rel=1e-6)
    assert res["pj_per_op_net"] == pytest.approx(240 * 1e-3 / 1000 * 1e12, rel=1e-6)


def test_no_energy_is_ever_invented():
    clk = FakeClock()
    w = fake_workload(clk, 1e-3)
    r = lb.run_workload(w, lb.Meter(), None, "cpu", min_seconds=0.5, warmup=1, clock=clk)
    assert r["joules"] is None and r["energy_method"] == "none"
    assert "pj_per_op_gross" not in lb.summarise(w, r, None)
    assert lb.measure_idle(lb.Meter(), 1.0) is None


def test_idle_power_from_the_counter():
    clk = FakeClock()
    m = FakeMeter(clk, watts=72.0)
    assert lb.measure_idle(m, 5.0, sleep=clk.advance, clock=clk) == pytest.approx(72.0)


def test_latency_is_recorded_for_batch_one_work():
    clk = FakeClock()
    w = fake_workload(clk, 20e-6, latency_sensitive=True, name="mvm64-b1")
    r = lb.run_workload(w, FakeMeter(clk), None, "cpu", min_seconds=0.1, latency_samples=50, warmup=1, clock=clk)
    assert r["latency_us"]["samples"] == 50
    assert r["latency_us"]["p50"] == pytest.approx(20.0) and r["latency_us"]["p99"] == pytest.approx(20.0)


# --------------------------------------------------------------------- records
def _record(device, meter):
    clk = meter.clock if hasattr(meter, "clock") else FakeClock()
    w = fake_workload(clk, 1e-3, ops=8192, name="mvm64-b1")
    r = lb.run_workload(w, meter, None, "cpu", min_seconds=0.2, warmup=1, clock=clk)
    return lb.make_record(workloads=[w], runs=[r], idle_w=60.0, host={"gpu": "Fake GPU"}, meter=meter, device=device,
                          precision="fp16", provider="lambda", tool_version="test", quick=False)


def test_a_record_is_marked_measured_only_on_a_gpu_with_energy():
    clk = FakeClock()
    assert _record("cuda:0", FakeMeter(clk))["measured"] is True
    assert _record("cpu", FakeMeter(clk))["measured"] is False
    dry = _record("cpu", lb.Meter())
    assert dry["measured"] is False and dry["status"].startswith("dry run")
    rec = _record("cuda:0", FakeMeter(FakeClock()))
    assert rec["schema"] == lb.SCHEMA and rec["provider"] == "lambda"
    assert "not included" in rec["energy_scope"] and "multiply-accumulate" in rec["ops_rule"]
    json.dumps(rec)                       # serialisable as written


def test_default_projection_is_the_public_rev1_estimate():
    p = lb.load_projection(None)
    e = ll.lumis_estimate(64, 1e9)
    assert p["pj_per_op"] == pytest.approx(e["p_static"] / (2 * 4096 * 1e9) * 1e12)
    assert p["pj_per_op"] == pytest.approx(0.8545, rel=1e-3)
    assert "unfabricated" in p["status"]


def test_comparison_ratio_and_a_local_projection_file(tmp_path):
    rec = _record("cuda:0", FakeMeter(FakeClock(), watts=300.0))
    proj = {"label": "test", "pj_per_op": 2.0, "status": "design target"}
    rows = lb.compare(rec, proj)
    g = rec["workloads"][0]["results"]["pj_per_op_gross"]
    assert rows[0]["ratio_gpu_over_photonic"] == pytest.approx(g / 2.0)
    f = tmp_path / "proj.json"
    f.write_text(json.dumps(proj))
    assert lb.load_projection(str(f))["pj_per_op"] == 2.0
    f.write_text(json.dumps({"label": "x"}))
    with pytest.raises(ValueError):
        lb.load_projection(str(f))


def test_compare_command_runs_from_the_main_cli(tmp_path, capsys):
    f = tmp_path / "rec.json"
    f.write_text(json.dumps(_record("cuda:0", FakeMeter(FakeClock()))))
    assert ll.main(["baseline", "compare", str(f)]) == 0
    out = capsys.readouterr().out
    assert "mvm64-b1" in out and "Photonic" in out
    dry = tmp_path / "dry.json"
    dry.write_text(json.dumps(_record("cpu", lb.Meter())))
    assert ll.main(["baseline", "compare", str(dry)]) == 0
    assert "dry run" in capsys.readouterr().out


def test_existing_commands_still_work(capsys):
    assert ll.main(["estimate", "--size", "64"]) == 0
    assert "BREAKEVEN" in capsys.readouterr().out


# ------------------------------------------------- NVML reader, with a fake library
class _FakeNvml:
    """Enough of pynvml to drive NvmlMeter without a GPU."""
    NVML_CLOCK_SM = 1
    NVML_TEMPERATURE_GPU = 0

    class NVMLError(Exception):
        pass

    def __init__(self, counter=True):
        self.counter, self.mj, self.closed = counter, 1_000_000, False

    def nvmlInit(self): pass
    def nvmlShutdown(self): self.closed = True
    def nvmlDeviceGetHandleByIndex(self, i): return f"h{i}"

    def nvmlDeviceGetTotalEnergyConsumption(self, h):
        if not self.counter:
            raise self.NVMLError("not supported")
        return self.mj

    def nvmlDeviceGetPowerUsage(self, h): return 412_500          # mW
    def nvmlDeviceGetName(self, h): return b"NVIDIA H100 80GB HBM3"
    def nvmlSystemGetDriverVersion(self): return "550.90.07"
    def nvmlDeviceGetEnforcedPowerLimit(self, h): return 700_000  # mW
    def nvmlDeviceGetMaxClockInfo(self, h, c): return 1980
    def nvmlDeviceGetTemperature(self, h, s): return 41

    def nvmlDeviceGetMemoryInfo(self, h):
        class M: total = 85_520_000_000
        return M()


def test_nvml_meter_reads_counter_power_and_device_details(monkeypatch):
    fake = _FakeNvml()
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    m = lb.NvmlMeter(0)
    assert m.method == "nvml_energy_counter" and m.measures_energy
    assert m.energy_j() == 1000.0                     # 1,000,000 mJ
    assert m.power_w() == 412.5
    info = m.info()
    assert info["gpu"] == "NVIDIA H100 80GB HBM3" and info["power_limit_w"] == 700.0
    assert info["driver"] == "550.90.07" and info["memory_total_gb"] == pytest.approx(85.52)
    m.close()
    assert fake.closed


def test_nvml_meter_falls_back_to_sampling_without_a_counter(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", _FakeNvml(counter=False))
    m = lb.NvmlMeter(0)
    assert m.method == "nvml_power_sampling" and m.energy_j() is None and m.power_w() == 412.5


def test_power_sampling_is_used_when_there_is_no_counter():
    import time as _t
    m = FakeMeter(_t.perf_counter, watts=250.0, counter=False)
    w = lb.Workload("sleep", "sleep", 1000, lambda: _t.sleep(0.01), 1, "n/a")
    r = lb.run_workload(w, m, None, "cpu", min_seconds=0.4, warmup=1)
    assert r["energy_method"] == "nvml_power_sampling"
    assert r["joules"] == pytest.approx(250.0 * r["seconds"], rel=0.35)   # sampled every 50 ms, so only roughly
