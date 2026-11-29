#!/usr/bin/env python3
"""lumis-ledger baseline: measure what a real GPU spends per operation.

The LUMIS estimator compares a photonic design target with a textbook digital
figure. This module replaces the textbook figure with a measurement: it runs a
fixed set of workloads on an NVIDIA GPU, reads the board's own energy counter
through NVML, and writes a record of joules, operations and latency that anyone
can reproduce on the same hardware.

    lumis-ledger baseline run --provider lambda --out h100.json
    lumis-ledger baseline compare h100.json

What is measured, and what is not:

* Energy is the GPU board's energy counter (NVML, Volta and later), read before
  and after each workload. Where the counter is missing, power is sampled every
  50 ms and integrated; the record says which method was used.
* Host CPU, memory, fans and power-supply losses are NOT included. The figure
  is GPU board energy, not wall energy.
* Operations are counted as 2 per multiply-accumulate. For the transformer
  workload only the matrix multiplications are counted; softmax, layer norm and
  activations are not.
* Idle power is measured separately and reported, so the gross figure (what the
  board drew) and the net figure (above idle) can both be quoted.

Without an NVIDIA GPU the same workloads can run on the CPU as a dry run that
times them but records no energy. A dry run is marked "measured": false and is
never presented as a measurement.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import platform
import statistics
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

SCHEMA = "lumis-baseline/1"
OPS_RULE = "2 operations per multiply-accumulate; matrix multiplications only"

# ----------------------------------------------------------------------- meters
class Meter:
    """Reads energy and power for one device. Subclasses return None where a
    reading is not available, and never invent one."""

    method = "none"
    measures_energy = False

    def energy_j(self) -> Optional[float]:
        return None

    def power_w(self) -> Optional[float]:
        return None

    def info(self) -> Dict:
        return {}

    def close(self) -> None:
        pass


class NvmlMeter(Meter):
    """NVIDIA board energy through NVML (pip install nvidia-ml-py)."""

    def __init__(self, index: int = 0):
        import pynvml  # provided by nvidia-ml-py
        self.nv = pynvml
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.index = index
        try:
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
            self.method = "nvml_energy_counter"
        except pynvml.NVMLError:
            self.method = "nvml_power_sampling"
        self.measures_energy = True

    def energy_j(self) -> Optional[float]:
        if self.method != "nvml_energy_counter":
            return None
        return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1e3   # mJ to J

    def power_w(self) -> Optional[float]:
        try:
            return self.nv.nvmlDeviceGetPowerUsage(self.h) / 1e3            # mW to W
        except self.nv.NVMLError:
            return None

    def info(self) -> Dict:
        nv, h = self.nv, self.h

        def safe(fn):
            try:
                v = fn()
                return v.decode() if isinstance(v, bytes) else v
            except Exception:  # noqa: BLE001  a missing field is left out, not guessed
                return None

        mem = safe(lambda: nv.nvmlDeviceGetMemoryInfo(h))
        limit = safe(lambda: nv.nvmlDeviceGetEnforcedPowerLimit(h))
        return {
            "gpu": safe(lambda: nv.nvmlDeviceGetName(h)),
            "index": self.index,
            "driver": safe(nv.nvmlSystemGetDriverVersion),
            "power_limit_w": limit / 1e3 if limit is not None else None,
            "sm_clock_max_mhz": safe(lambda: nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_SM)),
            "memory_total_gb": mem.total / 1e9 if mem is not None else None,
            "temperature_c": safe(lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)),
        }

    def close(self) -> None:
        try:
            self.nv.nvmlShutdown()
        except Exception:
            pass


class PowerSampler:
    """Integrates sampled power when no energy counter exists."""

    def __init__(self, meter: Meter, period_s: float = 0.05, clock: Callable[[], float] = time.perf_counter):
        self.meter, self.period, self.clock = meter, period_s, clock
        self.samples: List[tuple] = []
        self._stop = threading.Event()
        self._t: Optional[threading.Thread] = None

    def _run(self) -> None:
        while not self._stop.is_set():
            p = self.meter.power_w()
            if p is not None:
                self.samples.append((self.clock(), p))
            self._stop.wait(self.period)

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._t:
            self._t.join()

    def joules(self) -> Optional[float]:
        return integrate(self.samples)

    def mean_w(self) -> Optional[float]:
        return statistics.fmean(p for _, p in self.samples) if self.samples else None


def integrate(samples: List[tuple]) -> Optional[float]:
    """Trapezoidal energy in joules from (seconds, watts) samples."""
    if len(samples) < 2:
        return None
    return sum((t1 - t0) * (p0 + p1) / 2 for (t0, p0), (t1, p1) in zip(samples, samples[1:]))


def percentile(xs: List[float], q: float) -> Optional[float]:
    """Nearest-rank percentile, q in 0..100."""
    if not xs:
        return None
    s = sorted(xs)
    k = max(0, min(len(s) - 1, math.ceil(q / 100 * len(s)) - 1))
    return s[k]


# --------------------------------------------------------------------- op counts
def ops_matmul(m: int, k: int, n: int) -> int:
    """(m x k) @ (k x n): m*k*n multiply-accumulates, 2 operations each."""
    return 2 * m * k * n


def ops_transformer(layers: int, d: int, ff: int, batch: int, seq: int) -> int:
    """Matrix multiplications in an encoder stack, per forward pass.
    Per layer and token: Q, K, V and output projections (4 d^2), the two
    feed-forward layers (2 d ff), and attention scores and weighted sum
    (2 seq d). Softmax, layer norm and activations are not counted."""
    tokens = batch * seq
    macs_per_layer = tokens * (4 * d * d + 2 * d * ff) + batch * 2 * seq * seq * d
    return 2 * layers * macs_per_layer


# -------------------------------------------------------------------- workloads
@dataclass
class Workload:
    name: str
    description: str
    ops_per_step: int
    step: Callable[[], None]
    batch: int
    shape: str
    latency_sensitive: bool = False
    notes: List[str] = field(default_factory=list)


def build_workloads(torch, device: str, dtype, names: Optional[List[str]] = None, quick: bool = False) -> List[Workload]:
    """The standard suite. Every input is random and generated on the device:
    nothing is downloaded and no customer data is involved."""
    gen = torch.Generator(device=device).manual_seed(0)
    rnd = lambda *s: torch.randn(*s, generator=gen, device=device, dtype=dtype)
    cuda = device.startswith("cuda")
    out: List[Workload] = []
    want = (lambda n: names is None or n in names)

    # The operation a 64-mode photonic mesh performs natively: one 64 x 64
    # matrix-vector product, one at a time.
    if want("mvm64-b1"):
        W, x = rnd(64, 64), rnd(64)
        out.append(Workload("mvm64-b1", "One 64 x 64 matrix-vector product per call, batch 1", ops_matmul(64, 64, 1),
                            lambda: torch.mv(W, x), 1, "64x64 @ 64", latency_sensitive=True,
                            notes=["Each call is a separate kernel launch. This is how a stream of single samples runs without batching."]))

    # The same, with launch overhead removed by replaying a captured CUDA graph:
    # the fairest batch-1 figure a GPU can give.
    if want("mvm64-b1-graph") and cuda and hasattr(torch.cuda, "CUDAGraph"):
        W, x, y = rnd(64, 64), rnd(64), rnd(64)
        reps = 256 if quick else 1024
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                torch.mv(W, x, out=y)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(reps):
                torch.mv(W, x, out=y)
        out.append(Workload("mvm64-b1-graph", f"64 x 64 matrix-vector products, batch 1, {reps} per replayed CUDA graph",
                            reps * ops_matmul(64, 64, 1), g.replay, 1, "64x64 @ 64", latency_sensitive=False,
                            notes=["Kernel launch overhead removed with a CUDA graph. Latency is per graph, not per product."]))

    if want("mvm64-b4096"):
        W, X = rnd(64, 64), rnd(4096, 64)
        out.append(Workload("mvm64-b4096", "4,096 matrix-vector products against one 64 x 64 matrix, batched",
                            ops_matmul(4096, 64, 64), lambda: X @ W, 4096, "4096x64 @ 64x64"))

    n = 2048 if quick else 8192
    if want("gemm-large"):
        A, B = rnd(n, n), rnd(n, n)
        out.append(Workload("gemm-large", f"One {n} x {n} by {n} x {n} matrix multiply", ops_matmul(n, n, n),
                            lambda: A @ B, n, f"{n}x{n} @ {n}x{n}",
                            notes=["Close to the GPU's best case: large, dense, batched work."]))

    for b in (1, 32):
        nm = f"encoder-b{b}"
        if not want(nm):
            continue
        layers = 2 if quick else 12
        model = torch.nn.TransformerEncoder(
            torch.nn.TransformerEncoderLayer(d_model=768, nhead=12, dim_feedforward=3072, batch_first=True, dropout=0.0),
            num_layers=layers, enable_nested_tensor=False).to(device=device, dtype=dtype).eval()
        inp = rnd(b, 128, 768)

        def fwd(model=model, inp=inp):
            with torch.inference_mode():
                model(inp)
        out.append(Workload(nm, f"{layers}-layer transformer encoder, width 768, sequence 128, batch {b}",
                            ops_transformer(layers, 768, 3072, b, 128), fwd, b, f"{layers}x(768, ff 3072), seq 128",
                            latency_sensitive=(b == 1),
                            notes=["Random weights and inputs. Only matrix multiplications are counted as operations."]))
    return out


# -------------------------------------------------------------------- measuring
def _sync(torch, device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def measure_idle(meter: Meter, seconds: float, sleep=time.sleep, clock=time.perf_counter) -> Optional[float]:
    """Mean board power with nothing running, in watts."""
    if not meter.measures_energy:
        return None
    e0, t0 = meter.energy_j(), clock()
    with PowerSampler(meter) as ps:
        sleep(seconds)
    e1, t1 = meter.energy_j(), clock()
    if e0 is not None and e1 is not None and t1 > t0:
        return (e1 - e0) / (t1 - t0)
    j = ps.joules()
    span = (ps.samples[-1][0] - ps.samples[0][0]) if len(ps.samples) > 1 else 0
    return j / span if j and span else None


def run_workload(w: Workload, meter: Meter, torch, device: str, min_seconds: float = 10.0,
                 latency_samples: int = 1000, warmup: int = 20, clock=time.perf_counter) -> Dict:
    """Run one workload long enough for the energy counter to resolve it."""
    for _ in range(warmup):
        w.step()
    _sync(torch, device)

    # how many steps per sync, so the loop is not dominated by synchronising
    t = clock(); w.step(); _sync(torch, device); one = max(clock() - t, 1e-7)
    chunk = max(1, min(100000, int(0.05 / one)))

    iters = 0
    e0 = meter.energy_j()
    with PowerSampler(meter) as ps:
        t0 = clock()
        while True:
            for _ in range(chunk):
                w.step()
            _sync(torch, device)
            iters += chunk
            if clock() - t0 >= min_seconds:
                break
        t1 = clock()
    e1 = meter.energy_j()
    seconds = t1 - t0

    if e0 is not None and e1 is not None:
        joules, method = e1 - e0, meter.method
    elif meter.measures_energy and ps.joules() is not None:
        joules, method = ps.joules(), "nvml_power_sampling"
    else:
        joules, method = None, "none"

    lat = measure_latency(w, torch, device, latency_samples, clock) if w.latency_sensitive or w.name.endswith("graph") else None
    return {"iterations": iters, "seconds": seconds, "joules": joules, "energy_method": method,
            "mean_w": (joules / seconds) if joules is not None and seconds > 0 else ps.mean_w(),
            "latency_us": lat}


def measure_latency(w: Workload, torch, device: str, n: int, clock=time.perf_counter) -> Dict:
    """Per-call latency. On a GPU each call is timed with CUDA events."""
    xs: List[float] = []
    if device.startswith("cuda"):
        for _ in range(n):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); w.step(); b.record(); b.synchronize()
            xs.append(a.elapsed_time(b) * 1e3)          # ms to us
    else:
        for _ in range(n):
            t = clock(); w.step(); xs.append((clock() - t) * 1e6)
    return {"samples": len(xs), "p50": percentile(xs, 50), "p99": percentile(xs, 99), "max": max(xs) if xs else None}


def summarise(w: Workload, r: Dict, idle_w: Optional[float]) -> Dict:
    ops = w.ops_per_step * r["iterations"]
    res = {"ops": ops, "ops_per_s": ops / r["seconds"] if r["seconds"] > 0 else None}
    if r["joules"] is not None and ops:
        res["pj_per_op_gross"] = r["joules"] / ops * 1e12
        if idle_w is not None:
            net = r["joules"] - idle_w * r["seconds"]
            res["pj_per_op_net"] = max(net, 0.0) / ops * 1e12
    return res


def make_record(*, workloads: List[Workload], runs: List[Dict], idle_w: Optional[float], host: Dict, meter: Meter,
                device: str, precision: str, provider: Optional[str], tool_version: str, quick: bool) -> Dict:
    measured = meter.measures_energy and device.startswith("cuda") and all(r["joules"] is not None for r in runs)
    items = []
    for w, r in zip(workloads, runs):
        items.append({"name": w.name, "description": w.description, "batch": w.batch, "shape": w.shape,
                      "precision": precision, "ops_per_step": w.ops_per_step, "iterations": r["iterations"],
                      "seconds": round(r["seconds"], 4), "energy": {"method": r["energy_method"], "joules": r["joules"],
                                                                     "mean_w": r["mean_w"]},
                      "latency_us": r["latency_us"], "results": summarise(w, r, idle_w), "notes": w.notes})
    return {
        "schema": SCHEMA, "measured": bool(measured),
        "status": "measured on real hardware" if measured else "dry run: timings only, no energy measured",
        "when_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": f"lumis-ledger {tool_version}", "provider": provider, "quick": quick,
        "host": {**host, "device": device, "python": platform.python_version(), "machine": platform.machine()},
        "energy_scope": "GPU board only. Host CPU, memory, fans and power-supply losses are not included.",
        "ops_rule": OPS_RULE, "idle_w": idle_w, "workloads": items,
    }


# --------------------------------------------------------------------- comparing
def load_projection(path: Optional[str]) -> Dict:
    """The photonic figure to compare against. By default the public LUMIS Rev 1
    estimator at its 1e9 matvec/s design rate. A local file can supply another
    projection (for example one that is not public); it is never written back."""
    if path:
        with open(path) as fh:
            p = json.load(fh)
        for k in ("label", "pj_per_op", "status"):
            if k not in p:
                raise ValueError(f"projection file needs '{k}'")
        return p
    import lumis_ledger as ll
    e = ll.lumis_estimate(64, 1e9)
    return {"label": "LUMIS Rev 1, 64-mode node at 1e9 matvec/s", "status": "design target for an unfabricated chip",
            "pj_per_op": e["p_static"] / (2 * e["macs"] * e["rate_hz"]) * 1e12,
            "basis": "lumis-ledger estimate: 6.8 W drivers and laser plus electro-optic hold, flat with rate. Converters, "
                     "control electronics and multi-pass tiling for larger layers are not in this figure."}


def compare(record: Dict, projection: Dict) -> List[Dict]:
    rows = []
    for w in record["workloads"]:
        g = w["results"].get("pj_per_op_gross")
        rows.append({"workload": w["name"], "gpu_pj_per_op": g, "gpu_pj_per_op_net": w["results"].get("pj_per_op_net"),
                     "photonic_pj_per_op": projection["pj_per_op"],
                     "ratio_gpu_over_photonic": (g / projection["pj_per_op"]) if g else None,
                     "p99_us": (w.get("latency_us") or {}).get("p99")})
    return rows


def _latency(us: Optional[float]) -> str:
    if us is None:
        return "n/a"
    return f"{us / 1e3:,.1f} ms" if us >= 1000 else f"{us:,.1f} us"


def render_compare(console, record: Dict, projection: Dict, rows: List[Dict]) -> None:
    from rich.table import Table
    from rich import box
    h = record["host"]
    title = f"{h.get('gpu') or h['device']}  ·  {record['status']}  ·  {record['when_utc']}"
    t = Table(box=box.ROUNDED, border_style="#394150", title=title, title_justify="left")
    t.add_column("Workload", justify="left", no_wrap=True, min_width=14)
    for c in ("GPU pJ/op (board)", "GPU pJ/op above idle", "Photonic pJ/op", "GPU / photonic", "p99 latency"):
        t.add_column(c, justify="right")
    f = lambda v, d=2: "n/a" if v is None else (f"{v:,.{d}f}" if v < 1e4 else f"{v:,.0f}")
    for r in rows:
        ratio = r["ratio_gpu_over_photonic"]
        rs = "n/a" if ratio is None else (f"[#d98a5b]{ratio:,.2f}x[/]" if ratio < 1 else f"{ratio:,.1f}x")
        t.add_row(r["workload"], f(r["gpu_pj_per_op"]), f(r["gpu_pj_per_op_net"]), f(projection["pj_per_op"]),
                  rs, _latency(r["p99_us"]))
    console.print(t)
    console.print(f"[dim]GPU: {record['energy_scope']} {record['ops_rule']}.[/]")
    console.print(f"[dim]Photonic: {projection['label']}, {projection['status']}. {projection.get('basis', '')}[/]")
    console.print("[dim]A ratio below 1 (orange) means the measured GPU already beats the photonic projection on that workload.[/]")
    if not record["measured"]:
        console.print("[bold #d98a5b]This record is a dry run. It holds no energy measurement and must not be quoted as one.[/]")


# ---------------------------------------------------------------------------- CLI
def _host_info(torch, meter: Meter, device: str) -> Dict:
    info = dict(meter.info())
    info["torch"] = getattr(torch, "__version__", None)
    if device.startswith("cuda"):
        info["cuda"] = getattr(torch.version, "cuda", None)
        info.setdefault("gpu", torch.cuda.get_device_name(0))
    else:
        info["cpu"] = platform.processor() or platform.machine()
    return info


def cmd_run(a, console, tool_version: str) -> int:
    try:
        import torch
    except ImportError:
        console.print("[bold]PyTorch is needed for the workloads.[/] On Lambda it is already installed. "
                      "Elsewhere: pip install torch")
        return 2
    cuda = torch.cuda.is_available() and not a.cpu
    if not cuda and not a.dry_run:
        console.print("[bold]No NVIDIA GPU found.[/] Run with --dry-run to time the workloads on the CPU. "
                      "A dry run measures no energy.")
        return 2
    device = "cuda:0" if cuda else "cpu"
    meter: Meter = Meter()
    if cuda:
        try:
            meter = NvmlMeter(0)
        except Exception as e:  # noqa: BLE001
            console.print(f"[bold]Could not open NVML[/] ({e}). Install it with: pip install nvidia-ml-py")
            return 2
    precision = a.precision if cuda else "fp32"
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]
    names = a.workload or None
    seconds = 2.0 if a.quick else a.seconds
    try:
        wl = build_workloads(torch, device, dtype, names, quick=a.quick)
        if not wl:
            console.print("No workloads selected."); return 2
        console.print(f"[dim]Device {device} · {precision} · {len(wl)} workloads · about {len(wl) * (seconds + 3) + a.idle_seconds:.0f} s[/]")
        _sync(torch, device)
        idle = measure_idle(meter, a.idle_seconds)
        runs = []
        for w in wl:
            console.print(f"  {w.name} ...", end="")
            r = run_workload(w, meter, torch, device, min_seconds=seconds, latency_samples=200 if a.quick else 1000)
            runs.append(r)
            res = summarise(w, r, idle)
            pj = res.get("pj_per_op_gross")
            console.print(f" {res['ops_per_s']:.3e} ops/s" + (f", {pj:,.2f} pJ/op" if pj is not None else ""))
        rec = make_record(workloads=wl, runs=runs, idle_w=idle, host=_host_info(torch, meter, device), meter=meter,
                          device=device, precision=precision, provider=a.provider, tool_version=tool_version, quick=a.quick)
    finally:
        meter.close()
    with open(a.out, "w") as fh:
        json.dump(rec, fh, indent=2)
    console.print(f"[bold]Wrote {a.out}[/]  ({rec['status']})")
    render_compare(console, rec, load_projection(None), compare(rec, load_projection(None)))
    return 0


def cmd_compare(a, console) -> int:
    with open(a.record) as fh:
        rec = json.load(fh)
    if rec.get("schema") != SCHEMA:
        console.print(f"Not a {SCHEMA} record."); return 2
    proj = load_projection(a.projection)
    render_compare(console, rec, proj, compare(rec, proj))
    return 0


def main(argv=None, tool_version: str = "dev") -> int:
    from rich.console import Console
    ap = argparse.ArgumentParser(prog="lumis-ledger baseline",
                                 description="Measure GPU energy per operation and compare it with a photonic projection.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the workloads and write a record")
    r.add_argument("--out", default="baseline.json")
    r.add_argument("--provider", help="where it ran, for the record, e.g. lambda")
    r.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")
    r.add_argument("--workload", action="append", help="run only this workload (repeatable)")
    r.add_argument("--seconds", type=float, default=10.0, help="minimum seconds per workload (default 10)")
    r.add_argument("--idle-seconds", type=float, default=5.0)
    r.add_argument("--quick", action="store_true", help="short check run (about a minute)")
    r.add_argument("--dry-run", action="store_true", help="allow a CPU run with no energy measurement")
    r.add_argument("--cpu", action="store_true", help="use the CPU even if a GPU is present (implies a dry run)")
    c = sub.add_parser("compare", help="compare a record with a photonic projection")
    c.add_argument("record")
    c.add_argument("--projection", help="JSON file with label, pj_per_op and status (kept local)")
    a = ap.parse_args(argv)
    if getattr(a, "cpu", False):
        a.dry_run = True
    console = Console()
    return cmd_run(a, console, tool_version) if a.cmd == "run" else cmd_compare(a, console)


if __name__ == "__main__":
    raise SystemExit(main())
