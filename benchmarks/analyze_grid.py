#!/usr/bin/env python
"""Render the pop x dim grid as a per-algorithm comparison table.

    python benchmarks/analyze_grid.py --grid reports/grid.json --out docs/grid.md

Each cell of the grid contributes one speedup, ``mealpy_seconds / clypto_seconds`` (>1 means
clypto is faster). The table is one row per algorithm and one column per (pop, dim) cell, plus
the across-cell summary columns, so a single glance answers "which algorithms improve, and does
the improvement depend on population size or dimension".

Cells that are missing (a class that failed in clypto, or one mealpy-lts could not run) render as
``--`` rather than being silently dropped: a blank column is a measurement gap, not a speedup of
1. Cells where only one side ran are reported separately at the bottom, because a table full of
``--`` would otherwise look like a table full of parity.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path


def cell_label(meta):
    return f"p{meta['pop']}·d{meta['dim']}"


def speedup(entry):
    if entry.get("error"):
        return None
    c, m = entry.get("clypto"), entry.get("mealpy")
    if not c or not m:
        return None
    return m / c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--top", type=int, default=0, help="only the N rows with the best median speedup (0 = all)")
    args = ap.parse_args()

    data = json.loads(Path(args.grid).read_text())
    cells = data["cells"]
    rows = data["rows"]
    # present cells in the grid's own order: pop asc, dim asc
    order = sorted(cells, key=lambda k: (cells[k]["pop"], cells[k]["dim"]))
    labels = [cell_label(cells[k]) for k in order]

    lines = []
    lines.append(f"# Speedup by algorithm and configuration\n")
    budget = next(iter(cells.values())).get("epoch")
    budget_note = f", budget `epoch×pop≈10000`" if budget else ""
    lines.append(f"**mealpy-lts seconds / clypto seconds** — `>1` means clypto is faster. "
                 f"{len(rows)} algorithms × {len(order)} cells{budget_note}, best of 3 runs, sphere.\n")

    table = []
    for name, per_cell in rows.items():
        sp = {k: speedup(per_cell.get(k, {})) for k in order}
        good = [v for v in sp.values() if v]
        table.append((name, sp, good))

    if args.top:
        table.sort(key=lambda r: -(statistics.median(r[2]) if r[2] else -1))
        table = table[: args.top]
    else:
        table.sort(key=lambda r: r[0])

    # header
    lines.append("| algorithm | " + " | ".join(labels) + " | median | min | max |")
    lines.append("|---" * (len(labels) + 4) + "|")
    for name, sp, good in table:
        cells_md = [f"x{sp[k]:.2f}" if sp.get(k) else "--" for k in order]
        if good:
            med, lo, hi = statistics.median(good), min(good), max(good)
            summary = [f"**x{med:.2f}**", f"x{lo:.2f}", f"x{hi:.2f}"]
        else:
            summary = ["--", "--", "--"]
        lines.append(f"| `{name}` | " + " | ".join(cells_md + summary) + " |")

    # coverage: cells where only one side produced a number
    gaps = {}
    for name, per_cell in rows.items():
        for k in order:
            e = per_cell.get(k, {})
            if e.get("error"):
                gaps.setdefault("clypto_error", []).append(f"{name}@{cell_label(cells[k])}")
            elif bool(e.get("clypto")) != bool(e.get("mealpy")):
                side = "mealpy missing" if e.get("clypto") else "clypto missing"
                gaps.setdefault(side, []).append(f"{name}@{cell_label(cells[k])}")
    lines.append("\n## Coverage gaps\n")
    if not gaps:
        lines.append("None — every algorithm produced a timing on both sides in every cell.")
    else:
        for reason, items in sorted(gaps.items()):
            lines.append(f"- **{reason}**: {len(items)} — " + ", ".join(f"`{i}`" for i in items[:12]) + (" …" if len(items) > 12 else ""))

    # per-cell rollup: does the speedup depend on pop / dim?
    lines.append("\n## Effect of population size and dimension\n")
    lines.append("| cell | median | mean | min | max | n |")
    lines.append("|---|---|---|---|---|---|")
    for k in order:
        # from the full `rows`, not the possibly truncated `table`
        vals = [speedup(rows[n].get(k, {})) for n in rows]
        vals = [v for v in vals if v]
        if not vals:
            lines.append(f"| {cell_label(cells[k])} | -- | -- | -- | -- | 0 |")
            continue
        lines.append(f"| {cell_label(cells[k])} | x{statistics.median(vals):.2f} | x{statistics.fmean(vals):.2f} | "
                     f"x{min(vals):.2f} | x{max(vals):.2f} | {len(vals)} |")

    # rollup by pop and by dim, which is what actually answers the question
    lines.append("\n### By population size\n")
    lines.append("| pop | median speedup | n |")
    lines.append("|---|---|---|")
    for pop in sorted({cells[k]["pop"] for k in order}):
        ks = [k for k in order if cells[k]["pop"] == pop]
        vals = [v for k in ks for v in (speedup(rows[n].get(k, {})) for n in rows) if v]
        if vals:
            lines.append(f"| {pop} | x{statistics.median(vals):.2f} | {len(vals)} |")
    lines.append("\n### By dimension\n")
    lines.append("| dim | median speedup | n |")
    lines.append("|---|---|---|")
    for dim in sorted({cells[k]["dim"] for k in order}):
        ks = [k for k in order if cells[k]["dim"] == dim]
        vals = [v for k in ks for v in (speedup(rows[n].get(k, {})) for n in rows) if v]
        if vals:
            lines.append(f"| {dim} | x{statistics.median(vals):.2f} | {len(vals)} |")

    out = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(out)
        print(f"wrote {args.out} ({len(table)} rows x {len(order)} cells)", file=sys.stderr)
    print(out)


if __name__ == "__main__":
    main()
