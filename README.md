# lumis-ledger

An honest, read-only power ledger for your machine. A small cross-platform
terminal tool from [Axiom Photonics](https://axiomprocessor.com).

It shows where your compute is going, and it is honest about what it cannot
measure. On most platforms software cannot read true wall power, so it says so
instead of inventing a number. Where the OS does expose energy (Linux RAPL) it
reports the measured figure.

It also carries the one thing a normal system monitor does not: a **LUMIS
estimator**. Give it a layer size and it prints what that linear layer would
cost on a LUMIS Rev 1 photonic node, as a labelled pre-silicon design target,
beside a rough digital figure.

```
pip install lumis-ledger
```

## Use

```
lumis-ledger                      # one snapshot of this machine
lumis-ledger --watch              # refresh until Ctrl-C
lumis-ledger estimate --size 64   # what a 64x64 layer costs on a photonic node
lumis-ledger estimate --size 128 --rate 1e10
```

## What it measures, and what it does not

- **Compute load, memory, swap, load average, battery, top consumers**: read
  live from the OS through `psutil`. These are real.
- **Total power in watts**: reported only where the OS exposes it. On Linux with
  RAPL you get a measured figure. On macOS, Windows and most virtual machines
  the wall power is not available to software, so the tool shows `—` and says
  "not directly measurable" rather than guessing. That honesty is the point.
- **The platform idle floor**: not exposed by any consumer OS, so it is left
  blank rather than modelled.

## Read only

This tool changes nothing on your system, runs no privileged operations, and
installs no background service. It reads counters and prints them. That is all.

## The LUMIS estimator

`lumis-ledger estimate` applies the same energy model as the Axiom photonic
compiler. A photonic mesh does the matrix multiply by propagating light, so the
arithmetic is effectively free; what the node draws is a fixed floor (drivers,
laser and electro-optic hold) that does not grow with the compute rate. So the
comparison against a digital machine is not a flat "we win", it is a breakeven:

```
A 64x64 linear layer on a photonic node        (LUMIS Rev 1 design targets)
  MZIs in the mesh      4032
  DIGITAL  @ 1e9/s      18.842 W   (scales with the rate)
  PHOTONIC floor         7.000 W   (flat vs the rate)
  BREAKEVEN             3.72e8 matvec/s   -> above it the photonic node wins
```

Every hardware figure is a **design target for a chip that is not yet
fabricated**, and every one is reproducible for free with the open core:

```
pip install lumis-nano
```

`lumis-nano` is the free, open core and carries the same energy ledger these
numbers come from. The full compiler is the commercial SDK, `axiom-lumis` (analytic Clements decomposition, machine-precision
reconstruction, admission against the 8 W node envelope). This tool is just a
friendly window onto its energy model, on hardware you already own.

## Licence

MIT. Free to use, fork and ship.
