#!/usr/bin/env python3
"""lumis-ledger: an honest, read-only power ledger for your machine.

A small cross-platform terminal tool from Axiom Photonics. It shows where your
machine's compute is going, and it is honest about what it cannot measure: on
most platforms software cannot read true wall power, so it says so rather than
inventing a number. Where the OS does expose energy (Linux RAPL), it reports the
measured figure.

It also carries the one thing a normal system monitor does not: a LUMIS
estimator. Give it a layer size and it prints what that linear layer would cost
on a LUMIS Rev 1 photonic node, as a labelled pre-silicon design target, beside
a rough digital figure. Those numbers are reproducible for free with the open core:
pip install lumis-nano.

This tool is READ ONLY. It changes nothing on your system and needs no elevated
privileges. MIT licensed. https://github.com/Pr3ndy-ctrl/lumis-ledger
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import psutil

__version__ = "0.2.0"
REPRO_URL = "pip install lumis-nano"

# --- LUMIS Rev 1 design-target constants (identical to the lumis-nano ledger) ---
# EO phase shifters hold a voltage, not a current, so static hold is tiny.
# Every figure here is a design target for a chip that is not yet fabricated.
P_DRIVE_LASER = 6.8            # W, modulator drivers + laser coupling floor per node
HOLD_PER_MZI = 0.2 / 4032     # W, EO static hold per MZI (<0.2 W total across the full node, 4032 MZIs at N=64)
E_MAC_DIGITAL = 4.6e-12       # J per fp32 multiply-accumulate (45 nm, Horowitz 2014)


# ----------------------------------------------------------------- power reading
def read_rapl_power(interval: float = 0.3):
    """Measured package power in watts via Linux RAPL, or None where unavailable.

    RAPL exposes a monotonically increasing energy counter in microjoules; the
    power is the difference over a short interval. Absent on macOS, Windows,
    most VMs and this value is simply not reported there."""
    paths = sorted(glob.glob("/sys/class/powercap/intel-rapl:*/energy_uj"))
    paths = [p for p in paths if "intel-rapl:" in p and p.count(":") == 1]
    if not paths:
        return None
    try:
        def total_uj():
            return sum(int(open(p).read()) for p in paths)
        a = total_uj()
        time.sleep(interval)
        b = total_uj()
        if b < a:  # counter wrapped
            return None
        return (b - a) / 1e6 / interval
    except (OSError, ValueError, PermissionError):
        return None


def sample(interval: float = 0.6) -> dict:
    """One telemetry snapshot. The interval is the window CPU load is measured
    over, so the first call blocks for `interval` seconds to get a real number."""
    # prime per-process cpu counters, then measure over the window
    procs = list(psutil.process_iter(["name"]))
    for p in procs:
        try:
            p.cpu_percent(None)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    cpu_busy = psutil.cpu_percent(interval)  # blocks `interval`, returns 0..100

    consumers = []
    ncpu = psutil.cpu_count() or 1
    for p in procs:
        try:
            pct = p.cpu_percent(None) / ncpu  # normalise to whole-machine share
            name = p.info.get("name") or "?"
            if pct > 0:
                consumers.append((pct, name))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    consumers.sort(reverse=True)

    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    try:
        load = os.getloadavg()[0]
    except (OSError, AttributeError):
        load = None
    try:
        batt = psutil.sensors_battery()
    except (AttributeError, NotImplementedError):
        batt = None

    watts = read_rapl_power()
    return {
        "cpu_busy": cpu_busy,
        "ncpu": ncpu,
        "consumers": consumers,
        "mem_used_gb": (vm.total - vm.available) / 1e9,
        "mem_total_gb": vm.total / 1e9,
        "swap_gb": sw.used / 1e9,
        "load": load,
        "battery": batt,
        "watts": watts,
    }


# ----------------------------------------------------------------- LUMIS estimate
def lumis_estimate(n: int, rate_hz: float = 1e9) -> dict:
    """What an n-mode linear layer costs on a LUMIS Rev 1 node (design targets)."""
    macs = n * n
    mzis = n * (n - 1)                                  # full layer: two unitary meshes (U + Vt)
    p_static = P_DRIVE_LASER + mzis * HOLD_PER_MZI      # flat vs rate
    p_digital = macs * E_MAC_DIGITAL * rate_hz          # scales with rate
    breakeven = p_static / (macs * E_MAC_DIGITAL)       # matvec/s where they cross
    return {
        "n": n, "macs": macs, "mzis": mzis, "rate_hz": rate_hz,
        "p_static": p_static, "p_digital": p_digital, "breakeven": breakeven,
    }


# ----------------------------------------------------------------------- rendering
def _bar(frac: float, width: int = 28) -> str:
    frac = max(0.0, min(1.0, frac))
    fill = int(round(frac * width))
    return "[#6aa9ff]" + "█" * fill + "[/]" + "[#394150]" + "─" * (width - fill) + "[/]"


def render(console, s: dict) -> None:
    from rich.panel import Panel
    from rich.table import Table
    from rich import box

    # --- power ledger ---
    if s["watts"] is not None:
        total = f"[bold #6aa9ff]{s['watts']:.1f}[/] W   [dim](measured, RAPL)[/]"
        floor = "[dim]not exposed by the OS[/]"
    else:
        total = "[bold]—[/]  W   [#d98a5b]not directly measurable in software here[/]"
        floor = "[dim]platform idle draw, not exposed by the OS[/]"
    busy = s["cpu_busy"] / 100.0
    pwr = Table.grid(padding=(0, 1))
    pwr.add_column(justify="left")
    pwr.add_row("[dim]AXIOM LEDGER[/]      [dim]P = floor + compute[/]")
    pwr.add_row("[bold]Power ledger[/]")
    pwr.add_row("")
    pwr.add_row(f"TOTAL        {total}")
    pwr.add_row(f"COMPUTE      {_bar(busy)}  [bold]{s['cpu_busy']:.0f}%[/] [dim]CPU load[/]")
    pwr.add_row(f"FLOOR        {floor}")
    console.print(Panel(pwr, box=box.ROUNDED, border_style="#394150", padding=(1, 2)))

    # --- system row ---
    sysg = Table.grid(expand=True)
    sysg.add_column(ratio=1)
    sysg.add_column(ratio=1)
    b = s["battery"]
    if b is not None:
        plug = "AC" if b.power_plugged else "battery"
        batt_s = f"[bold]{b.percent:.0f}%[/]  [dim]{plug}[/]"
    else:
        batt_s = "[dim]no battery (desktop or server)[/]"
    mem_s = f"[bold]{s['mem_used_gb']:.1f} / {s['mem_total_gb']:.1f} GB[/]"
    load_s = f"swap {s['swap_gb']:.2f} GB" + (f"  ·  load {s['load']:.1f}" if s["load"] is not None else "")
    left = Table.grid(); left.add_column()
    left.add_row("[dim]BATTERY[/]"); left.add_row(batt_s)
    right = Table.grid(); right.add_column()
    right.add_row("[dim]MEMORY[/]"); right.add_row(mem_s); right.add_row(f"[dim]{load_s}[/]")
    sysg.add_row(
        Panel(left, box=box.ROUNDED, border_style="#394150", padding=(0, 2)),
        Panel(right, box=box.ROUNDED, border_style="#394150", padding=(0, 2)),
    )
    console.print(sysg)

    # --- top consumers ---
    tc = Table(box=box.ROUNDED, border_style="#394150", expand=True,
               title="[dim]TOP CONSUMERS[/]", title_justify="left", show_header=False)
    tc.add_column(justify="right", width=7)
    tc.add_column()
    for pct, name in s["consumers"][:8]:
        colour = "#d9a441" if pct >= 20 else "white"
        tc.add_row(f"[{colour}]{pct:.1f}%[/]", name)
    if not s["consumers"][:8]:
        tc.add_row("", "[dim]no active processes sampled[/]")
    console.print(tc)

    console.print(
        f"[dim]read only, nothing on your system was changed.  "
        f"compare against a photonic node:[/] [bold]lumis-ledger estimate --size 64[/]  "
        f"[dim]·  {REPRO_URL}[/]"
    )


def render_estimate(console, e: dict) -> None:
    from rich.panel import Panel
    from rich.table import Table
    from rich import box
    verdict = "photonic wins" if e["rate_hz"] > e["breakeven"] else "digital still cheaper"
    g = Table.grid(padding=(0, 1))
    g.add_column()
    g.add_row("[dim]AXIOM LEDGER · LUMIS Rev 1 design targets[/]")
    g.add_row(f"[bold]A {e['n']}x{e['n']} linear layer on a photonic node[/]")
    g.add_row("")
    g.add_row(f"MZIs in the mesh      [bold]{e['mzis']}[/]   [dim](N(N-1), U + Vt meshes)[/]")
    g.add_row(f"DIGITAL  @ {e['rate_hz']:.0e}/s  [bold]{e['p_digital']:.3f} W[/]   [dim]{e['macs']} MACs x 4.6 pJ x rate, scales with rate[/]")
    g.add_row(f"PHOTONIC floor        [bold]{e['p_static']:.3f} W[/]   [dim]6.8 W drivers+laser + EO hold, flat vs rate[/]")
    g.add_row(f"BREAKEVEN             [bold]{e['breakeven']:.2e} matvec/s[/]   [dim]at {e['rate_hz']:.0e}/s: {verdict}[/]")
    g.add_row("")
    g.add_row("[dim]The arithmetic is free on a photonic mesh; light does the multiply.[/]")
    g.add_row("[dim]The node is not: it draws a fixed floor whatever the rate. All figures[/]")
    g.add_row(f"[dim]are Rev 1 design targets for an unfabricated chip. Reproduce them: {REPRO_URL}[/]")
    console.print(Panel(g, box=box.ROUNDED, border_style="#394150", padding=(1, 2)))


# ---------------------------------------------------------------------------- main
def main(argv=None) -> int:
    import sys
    from rich.console import Console
    args = sys.argv[1:] if argv is None else list(argv)
    if args[:1] == ["baseline"]:
        import lumis_baseline
        return lumis_baseline.main(args[1:], tool_version=__version__)
    ap = argparse.ArgumentParser(
        prog="lumis-ledger",
        description="An honest, read-only power ledger for your machine, from Axiom Photonics.")
    sub = ap.add_subparsers(dest="cmd")
    ap.add_argument("--watch", action="store_true", help="refresh continuously until Ctrl-C")
    ap.add_argument("--interval", type=float, default=2.0, help="watch refresh seconds (default 2)")
    ap.add_argument("--version", action="version", version=f"lumis-ledger {__version__}")

    sub.add_parser("baseline", help="measure GPU energy per operation (see: lumis-ledger baseline --help)")
    est = sub.add_parser("estimate", help="what a linear layer costs on a LUMIS photonic node")
    est.add_argument("--size", type=int, default=64, help="mesh size N (2..?), default 64")
    est.add_argument("--rate", type=float, default=1e9, help="matrix-vector ops per second, default 1e9")

    a = ap.parse_args(args)
    console = Console()

    if a.cmd == "estimate":
        if a.size < 2:
            ap.error("--size must be at least 2")
        render_estimate(console, lumis_estimate(a.size, a.rate))
        return 0

    if a.watch:
        try:
            while True:
                console.clear()
                render(console, sample())
                time.sleep(max(0.5, a.interval))
        except KeyboardInterrupt:
            return 0
    else:
        render(console, sample())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
