"""Baseline workloads with real PyTorch, on the CPU. Skipped where PyTorch is
not installed; the GPU path itself is checked on the first cloud run."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import lumis_baseline as lb
import lumis_ledger as ll

torch = pytest.importorskip("torch", reason="PyTorch not installed")


def test_workloads_build_and_run_on_the_cpu_as_a_dry_run(tmp_path):
    wl = lb.build_workloads(torch, "cpu", torch.float32, quick=True)
    names = [w.name for w in wl]
    assert names == ["mvm64-b1", "mvm64-b4096", "gemm-large", "encoder-b1", "encoder-b32"]   # no CUDA graph on a CPU
    gemm = next(w for w in wl if w.name == "gemm-large")
    assert gemm.ops_per_step == lb.ops_matmul(2048, 2048, 2048)
    runs = [lb.run_workload(w, lb.Meter(), torch, "cpu", min_seconds=0.05, latency_samples=5, warmup=1) for w in wl]
    rec = lb.make_record(workloads=wl, runs=runs, idle_w=None, host={}, meter=lb.Meter(), device="cpu",
                         precision="fp32", provider=None, tool_version="test", quick=True)
    assert rec["measured"] is False and all(w["results"]["ops_per_s"] > 0 for w in rec["workloads"])


def test_cli_refuses_a_cpu_run_unless_it_is_called_a_dry_run(tmp_path):
    out = tmp_path / "b.json"
    if not torch.cuda.is_available():
        assert ll.main(["baseline", "run", "--out", str(out)]) == 2 and not out.exists()
    assert ll.main(["baseline", "run", "--cpu", "--quick", "--workload", "mvm64-b1", "--seconds", "0.1",
                    "--idle-seconds", "0", "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["measured"] is False and rec["workloads"][0]["name"] == "mvm64-b1"
