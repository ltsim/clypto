#!/usr/bin/env python
"""Sweep a pop x dim grid, timing every optimizer in clypto against mealpy-lts.

    python benchmarks/run_grid.py --mealpy-python /path/venv/bin/python --out grid.json

The grid is ``--pops`` x ``--dims``; each cell holds the evaluation budget fixed at
``--budget`` (``epoch = budget / pop_size``) so that a bigger population does not silently buy
more work -- with epochs fixed instead, pop=100 would do 4x the evaluations of pop=20 and the
cell-to-cell speedups would not be comparable. Only the ``sequential`` clypto mode is timed: the
``batch`` mode is clypto-internal and has no mealpy-lts counterpart, so it would not appear in a
clypto-vs-mealpy table (``bench_collection.py --modes`` keeps it available).

Every (cell, chunk) pair writes ``<out>.chunks/cell-<pop>-<dim>/chunk-<i>.json`` and is skipped
on re-run, so an interrupted sweep resumes instead of restarting -- the underlying scripts only
emit JSON on success. Cells are ordered cheapest-first (small dim, large pop) so that partial
output is already spread across the grid rather than filling one row.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parent


def all_names():
    code = "import json,sys;sys.path.insert(0,%r);import clypto as cy;print(json.dumps(sorted(cy.get_all_optimizers())))" % str(REPO)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=REPO)
    return json.loads(out.stdout.strip().splitlines()[-1])


def chunked(names, n):
    size = (len(names) + n - 1) // n
    return [names[i : i + size] for i in range(0, len(names), size)]


def run_cell_chunk(pop, dim, names, chunk_path, mealpy_python, repeats, budget, seed):
    epoch = budget // pop
    if epoch < 1:
        raise SystemExit(f"budget {budget} too small for pop {pop}")
    cmd = [
        sys.executable, str(BENCH / "bench_collection.py"),
        "--mealpy-python", mealpy_python,
        "--repeats", str(repeats),
        "--epoch", str(epoch),
        "--pop", str(pop),
        "--dim", str(dim),
        "--seed", str(seed),
        "--modes", "sequential",
        "--only", "^(?:%s)$" % "|".join(re.escape(n) for n in names),
        "--out", str(chunk_path),
    ]
    env = {"PYTHONPATH": str(REPO), **os.environ}
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    lines = (proc.stdout or "").strip().splitlines()
    tail = lines[-1] if lines else ""
    print(f"    [{dt:7.1f}s] rc={proc.returncode} {tail[:140]}", flush=True)
    if proc.returncode:
        print("    stderr:", (proc.stderr or "")[-700:], file=sys.stderr, flush=True)
    return proc.returncode == 0 and chunk_path.exists()


def merge(chunks_root, out_path):
    """rows[name][cell_key] = {"clypto": s, "mealpy": s} for every completed cell."""
    rows, cells = {}, {}
    for cell_dir in sorted(chunks_root.glob("cell-*")):
        m = re.match(r"cell-(\d+)-(\d+)$", cell_dir.name)
        if not m:
            continue
        pop, dim = int(m.group(1)), int(m.group(2))
        key = f"p{pop}_d{dim}"
        cells[key] = {"pop": pop, "dim": dim, "epoch": None, "files": 0}
        for f in sorted(cell_dir.glob("chunk-*.json")):
            data = json.loads(f.read_text())
            cells[key]["epoch"] = data.get("args", {}).get("epoch")
            cells[key]["files"] += 1
            for name, r in data.get("rows", {}).items():
                entry = rows.setdefault(name, {})
                if "error" in r:
                    entry[key] = {"error": r["error"]}
                else:
                    entry[key] = {
                        "clypto": r.get("sequential"),
                        "mealpy": r.get("mealpy"),
                        "batch": r.get("batch"),  # only present for cells reused from an older run
                    }
    out_path.write_text(json.dumps({"cells": cells, "rows": rows}, indent=1))
    return cells, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mealpy-python", required=True)
    ap.add_argument("--out", default="grid.json")
    ap.add_argument("--pops", default="20,50,100")
    ap.add_argument("--dims", default="10,30,100")
    ap.add_argument("--budget", type=int, default=10000, help="evaluations per run; epoch = budget // pop")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--only", default="", help="regex restricting the classes, for smoke tests")
    ap.add_argument("--only-merge", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    chunks_root = out.parent / (out.stem + ".chunks")
    chunks_root.mkdir(parents=True, exist_ok=True)

    pops = [int(x) for x in args.pops.split(",")]
    dims = [int(x) for x in args.dims.split(",")]
    # cheapest first: cost rises with dim and falls with pop at a fixed budget
    order = sorted(((p, d) for p in pops for d in dims), key=lambda pd: (pd[1] / 30.0) * (200.0 / (args.budget // pd[0])))

    if not args.only_merge:
        names = all_names()
        if args.only:
            names = [n for n in names if re.search(args.only, n)]
        groups = chunked(names, args.chunks)
        print(f"{len(names)} classes, {len(order)} cells, {len(groups)} chunks/cell, budget={args.budget}", flush=True)
        print("cell order (cheapest first): " + " ".join(f"p{p}x d{d}" for p, d in order), flush=True)

        for pop, dim in order:
            cell_dir = chunks_root / f"cell-{pop}-{dim}"
            cell_dir.mkdir(exist_ok=True)
            print(f"  cell pop={pop} dim={dim} epoch={args.budget // pop}", flush=True)
            for i, group in enumerate(groups, 1):
                chunk_path = cell_dir / f"chunk-{i:02d}.json"
                if chunk_path.exists():
                    continue
                print(f"    chunk {i}/{len(groups)} ({len(group)} classes)", flush=True)
                if not run_cell_chunk(pop, dim, group, chunk_path, args.mealpy_python, args.repeats, args.budget, args.seed):
                    print(f"    chunk {i} FAILED — re-run to retry", file=sys.stderr, flush=True)

    cells, rows = merge(chunks_root, out)
    timed = sum(1 for c in cells.values() if c["files"])
    print(f"\nmerged -> {out}: {len(rows)} classes x {len(cells)} cells ({timed} cells with data)")


if __name__ == "__main__":
    main()
